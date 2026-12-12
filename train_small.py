"""
train_small.py — SeedMind Micro-Core Training Pipeline with ABC
================================================================
Trains a small GPT-style language model with:
  • GPT-2 tokenizer
  • ~1 GB text corpus (OpenWebText via HuggingFace `datasets`)
  • Batch size: 64 × 512 tokens
  • AdamW optimizer with cosine LR schedule
  • ABC (AdaptiveBitCompression) applied to all FEE-generated weights
  • GPU memory tracking via torch.cuda.memory_summary()
  • Full loss curve + memory log written to training_log.jsonl

Requirements
------------
    pip install torch transformers datasets

Run
---
    python train_small.py                    # full run (few hundred steps)
    python train_small.py --steps 50         # quick smoke-test
    python train_small.py --dry-run          # CPU dry-run, tiny data
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from transformers import GPT2TokenizerFast

# ABC lives alongside this script (or on PYTHONPATH)
from abc_compress import AdaptiveBitCompression, FEEWithABC


# ============================================================
# 0.  Config
# ============================================================

@dataclass
class TrainConfig:
    # Model
    vocab_size:   int   = 50_257       # GPT-2 vocab
    n_layer:      int   = 6
    n_head:       int   = 8
    n_embd:       int   = 512
    block_size:   int   = 512          # context length (tokens per sample)
    dropout:      float = 0.1

    # Training
    # NOTE: batch_size=64 with block_size=512 against a 50,257-token
    # vocabulary creates a logits tensor of 64*512*50257*4 bytes ≈ 6.6 GB
    # JUST for one forward pass — this alone overflows an 8 GB GPU before
    # backward/optimizer state is even counted. We use GRADIENT ACCUMULATION:
    # run several small "micro-batches" forward+backward, summing gradients,
    # then step the optimizer once — giving the same effective batch_size
    # with a fraction of the peak memory.
    batch_size:        int = 64    # effective (logical) batch size
    micro_batch_size:  int = 8     # actual batch size per forward/backward pass
    lr:           float = 3e-4
    weight_decay: float = 0.1
    max_steps:    int   = 300
    warmup_steps: int   = 50
    grad_clip:    float = 1.0

    # Data
    # Default: 3 shards (~890 MB) of Bingsu/openwebtext_20p — a genuine
    # ~1 GB OpenWebText subset, matching the task's original "~1 GB
    # BooksCorpus/OpenWebText" requirement, WITHOUT downloading the full
    # 4.94 GB / 17-shard dataset (which is what caused earlier stalls on
    # unstable connections).
    #
    # data_files uses a brace/glob pattern to select specific shards by
    # number instead of "all files in this dataset" — this is the key
    # trick that lets us hit ~1GB precisely. Each shard is ~298 MB, so
    # 3 shards ≈ 894 MB ≈ "~1 GB" as specified in the task.
    #
    # Fallback (wikitext-2, ~13MB) is used automatically if this fails
    # after retries — see _load_with_retries below.
    dataset_name:   str = "Bingsu/openwebtext_20p"
    dataset_config: Optional[str] = None
    dataset_data_files: Optional[str] = "data/train-0000[0-2]-of-00017-*.parquet"
    dataset_split:  str = "train"
    num_workers:    int = 2
    seed:           int = 42
    use_streaming:  bool = True
    local_corpus_path: Optional[str] = None  # path to a local .txt file; bypasses HF entirely

    # ABC
    abc_use_ema:  bool  = True
    abc_momentum: float = 0.99

    # Logging
    log_every:    int   = 10
    log_file:     str   = "training_log.jsonl"
    memory_log_every: int = 50


# ============================================================
# 1.  Data pipeline
# ============================================================

class TokenDataset(IterableDataset):
    """
    Streams text from HuggingFace `datasets`, tokenises with GPT-2,
    and yields fixed-length (block_size) token chunks.

    Uses an IterableDataset so we never load the full corpus into RAM.
    On flaky connections, set cfg.use_streaming=False to download once
    and cache to disk (slower first run, but immune to mid-training drops).
    """

    def __init__(self, cfg: TrainConfig, tokenizer):
        super().__init__()
        self.cfg       = cfg
        self.tokenizer = tokenizer

    def _load_with_retries(self, name, config, split, load_kwargs, data_files=None, max_attempts=6):
        """
        Attempt load_dataset() up to `max_attempts` times with exponential
        backoff. Handles transient DNS failures (getaddrinfo), closed-client
        errors, and read timeouts — all of which are common on unstable
        connections and otherwise crash the whole run on the first hiccup.

        data_files: optional glob/brace pattern to select specific shard(s)
        instead of the whole dataset — used to pull a ~1GB subset out of a
        much larger multi-shard dataset without downloading everything.
        """
        from datasets import load_dataset

        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                kwargs = dict(split=split, **load_kwargs)
                if data_files is not None:
                    kwargs["data_files"] = data_files
                    # When loading only SOME shards via data_files, the
                    # library still validates against the FULL dataset's
                    # recorded metadata (all 17 shards) and raises
                    # NonMatchingSplitsSizesError because we deliberately
                    # downloaded less. Skip that check — we know we're
                    # only loading a subset on purpose.
                    kwargs["verification_mode"] = "no_checks"
                if config is not None:
                    return load_dataset(name, config, **kwargs)
                return load_dataset(name, **kwargs)
            except Exception as e:
                last_err = e
                wait = min(2 ** attempt, 30)  # 2,4,8,16,30,30...
                print(f"[WARN] load_dataset('{name}') attempt {attempt}/{max_attempts} "
                      f"failed: {type(e).__name__}: {e}")
                print(f"[WARN] Retrying in {wait}s …")
                time.sleep(wait)
        raise RuntimeError(
            f"Failed to load dataset '{name}' after {max_attempts} attempts. "
            f"Last error: {last_err}"
        )

    def __iter__(self):
        # Modern HF `datasets` (>=4.0) no longer supports dataset-script-based
        # repos (e.g. the original Skylion007/openwebtext) even with
        # trust_remote_code=True. We use a Parquet-based mirror instead, with
        # a guaranteed-safe fallback if that mirror is ever unavailable.
        #
        # NOTE on flaky connections: streaming=True opens a live HTTP
        # connection per shard. On unstable networks this causes repeated
        # 'read operation timed out' / 'disconnected from remote host' /
        # 'getaddrinfo failed' (DNS) errors. Each load attempt now retries
        # with exponential backoff instead of failing on the first hiccup,
        # and a hard fallback to a tiny always-available dataset prevents
        # a total crash if HF Hub is unreachable for an extended period.
        #
        # data_files limits us to a handful of shards (~1GB) instead of
        # the dataset's full size (~5GB for Bingsu/openwebtext_20p),
        # satisfying the task's "~1 GB corpus" requirement without the
        # fragility of a much larger multi-GB download.
        load_kwargs = dict(streaming=self.cfg.use_streaming)
        actual_dataset_used = self.cfg.dataset_name  # may change below on fallback

        try:
            ds = self._load_with_retries(
                self.cfg.dataset_name, self.cfg.dataset_config,
                self.cfg.dataset_split, load_kwargs,
                data_files=self.cfg.dataset_data_files,
            )
        except Exception as e:
            print(f"[WARN] Giving up on '{self.cfg.dataset_name}' after retries ({e}).")
            print("[WARN] Falling back to 'wikitext-2-raw-v1' (small, ~13 MB, always reliable).")
            actual_dataset_used = "Salesforce/wikitext (wikitext-2-raw-v1) [FALLBACK]"
            ds = self._load_with_retries(
                "Salesforce/wikitext", "wikitext-2-raw-v1", "train", load_kwargs
            )

        # Always write which dataset actually trained — visible even if a
        # warning message scrolled off-screen. Check this file after every run:
        #     type ACTUAL_DATASET_USED.txt
        try:
            with open("ACTUAL_DATASET_USED.txt", "w") as f:
                f.write(f"{actual_dataset_used}\n")
        except Exception:
            pass

        if self.cfg.use_streaming:
            ds = ds.shuffle(seed=self.cfg.seed, buffer_size=10_000)
        else:
            ds = ds.shuffle(seed=self.cfg.seed)

        buf = []
        ds_iter = iter(ds)
        while True:
            # Tolerate transient mid-stream errors (a shard dropping, a
            # read timeout) by retrying the iterator itself rather than
            # letting one bad record kill the whole training run.
            try:
                example = next(ds_iter)
            except StopIteration:
                break
            except Exception as e:
                print(f"[WARN] Stream read error ({type(e).__name__}: {e}). "
                      f"Skipping and continuing …")
                time.sleep(2)
                continue

            text = example.get("text", "") if isinstance(example, dict) else ""
            if not text.strip():
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            ids.append(self.tokenizer.eos_token_id)
            buf.extend(ids)

            while len(buf) >= self.cfg.block_size + 1:
                chunk = buf[: self.cfg.block_size + 1]
                buf   = buf[self.cfg.block_size + 1 :]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:],  dtype=torch.long)
                yield x, y


class TinyFakeDataset(IterableDataset):
    """CPU/dry-run fallback: generates random token sequences."""
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg

    def __iter__(self):
        rng = torch.Generator()
        rng.manual_seed(self.cfg.seed)
        while True:
            x = torch.randint(0, self.cfg.vocab_size, (self.cfg.block_size,), generator=rng)
            y = torch.randint(0, self.cfg.vocab_size, (self.cfg.block_size,), generator=rng)
            yield x, y


class LocalCorpusDataset(IterableDataset):
    """
    Reads a local plain-text file (e.g. corpus.txt) and yields fixed-length
    token chunks. Completely bypasses HuggingFace Hub — no internet needed.

    Loops the file repeatedly so training never runs out of data regardless
    of corpus size vs number of training steps.
    """
    def __init__(self, cfg: TrainConfig, tokenizer):
        self.cfg       = cfg
        self.tokenizer = tokenizer

    def __iter__(self):
        buf = []
        while True:                         # loop file for multi-epoch coverage
            with open(self.cfg.local_corpus_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ids = self.tokenizer.encode(line, add_special_tokens=False)
                    ids.append(self.tokenizer.eos_token_id)
                    buf.extend(ids)

                    while len(buf) >= self.cfg.block_size + 1:
                        chunk = buf[: self.cfg.block_size + 1]
                        buf   = buf[self.cfg.block_size + 1 :]
                        x = torch.tensor(chunk[:-1], dtype=torch.long)
                        y = torch.tensor(chunk[1:],  dtype=torch.long)
                        yield x, y


def build_dataloader(cfg: TrainConfig, tokenizer, dry_run: bool) -> DataLoader:
    if dry_run:
        ds = TinyFakeDataset(cfg)
    elif cfg.local_corpus_path and Path(cfg.local_corpus_path).exists():
        print(f"Using local corpus: {cfg.local_corpus_path}")
        ds = LocalCorpusDataset(cfg, tokenizer)
    else:
        ds = TokenDataset(cfg, tokenizer)
    return DataLoader(
        ds,
        batch_size=cfg.micro_batch_size,
        num_workers=0,  # 0 workers avoids Windows multiprocessing issues
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# 2.  Model: tiny GPT with ABC-wrapped FEE (embedding layer)
# ============================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head  = cfg.n_head
        self.n_embd  = cfg.n_embd
        self.c_attn  = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj  = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop    = nn.Dropout(cfg.dropout)
        self.head_dim = cfg.n_embd // cfg.n_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # reshape to (B, heads, T, head_dim)
        def split_heads(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        # scaled dot-product attention with causal mask
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.fc1  = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.fc2  = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = nn.LayerNorm(cfg.n_embd)
        self.mlp  = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class FEEEmbedding(nn.Module):
    """
    Flexible Embedding Engine (FEE): produces token + position embeddings.
    Treated as the 'virtual weight generator' for ABC integration.
    """
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size,  cfg.n_embd)
        self.drop    = nn.Dropout(cfg.dropout)

    def get_weight_tensors(self):
        """Expose embedding weight matrices for ABC compression."""
        return {
            "tok_emb": self.tok_emb.weight,
            "pos_emb": self.pos_emb.weight,
        }

    def forward(self, idx: torch.Tensor, abc: Optional[AdaptiveBitCompression] = None):
        B, T = idx.shape
        pos  = torch.arange(T, device=idx.device)

        tok_w = self.tok_emb.weight
        pos_w = self.pos_emb.weight

        # Apply ABC to weight matrices before lookup
        if abc is not None:
            tok_w = abc(tok_w)
            pos_w = abc(pos_w)

        tok_e = F.embedding(idx, tok_w)
        pos_e = F.embedding(pos,  pos_w)
        return self.drop(tok_e + pos_e)


class SmallGPT(nn.Module):
    """
    6-layer GPT with:
      • FEEEmbedding (token + pos embeddings) compressed by ABC
      • Standard transformer blocks
      • Tied LM head (shares tok_emb weight)
    """
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg  = cfg
        self.fee  = FEEEmbedding(cfg)
        self.abc  = AdaptiveBitCompression(use_ema=cfg.abc_use_ema, ema_momentum=cfg.abc_momentum)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f   = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.fee.tok_emb.weight

        # Init weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x    = self.fee(idx, abc=self.abc)           # FEE → ABC → embeddings
        for blk in self.blocks:
            x = blk(x)
        x    = self.ln_f(x)
        logits = self.lm_head(x)                     # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================
# 3.  Memory utilities
# ============================================================

def get_memory_mb() -> dict:
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}
    return {
        "allocated_mb": torch.cuda.memory_allocated() / 1e6,
        "reserved_mb":  torch.cuda.memory_reserved()  / 1e6,
        "peak_mb":      torch.cuda.max_memory_allocated() / 1e6,
    }


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def memory_summary_str() -> str:
    if not torch.cuda.is_available():
        return "(no CUDA device)"
    return torch.cuda.memory_summary(abbreviated=True)


# ============================================================
# 4.  Training loop
# ============================================================

def train(cfg: TrainConfig, dry_run: bool = False):
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")
    if device == "cpu":
        print("WARNING: No GPU detected. Training will be slow. Use --dry-run for testing.")

    # ── Tokenizer ────────────────────────────────────────────
    print("Loading GPT-2 tokenizer …")
    tokenizer = None
    for attempt in range(1, 6):
        try:
            tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
            break
        except Exception as e:
            wait = min(2 ** attempt, 30)
            print(f"[WARN] Tokenizer download attempt {attempt}/5 failed: {e}")
            print(f"[WARN] Retrying in {wait}s …")
            time.sleep(wait)
    if tokenizer is None:
        raise RuntimeError("Could not download GPT-2 tokenizer after 5 attempts. "
                            "Check your internet connection / DNS.")
    tokenizer.pad_token = tokenizer.eos_token

    # ── Data ─────────────────────────────────────────────────
    print("Building DataLoader …")
    loader = build_dataloader(cfg, tokenizer, dry_run)

    # ── Model ────────────────────────────────────────────────
    model = SmallGPT(cfg).to(device)
    print(f"Model params : {model.num_params():,}")

    # ── Optimizer + Scheduler ────────────────────────────────
    # Separate weight-decay params (no bias / LN)
    decay_params    = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = AdamW(
        [
            {"params": decay_params,    "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.max_steps, eta_min=cfg.lr / 10)

    # ── Logging ──────────────────────────────────────────────
    log_path = Path(cfg.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh   = log_path.open("w")

    def log_record(record: dict):
        log_fh.write(json.dumps(record) + "\n")
        log_fh.flush()

    # ── Training ─────────────────────────────────────────────
    model.train()
    reset_peak_memory()

    data_iter = iter(loader)
    step      = 0
    t0        = time.time()

    # Number of micro-batches to accumulate before each optimizer step,
    # so the EFFECTIVE batch size matches cfg.batch_size while each
    # individual forward/backward pass only uses cfg.micro_batch_size —
    # this is what keeps peak memory low enough to fit an 8 GB GPU.
    accum_steps = max(1, cfg.batch_size // cfg.micro_batch_size)
    print(f"Gradient accumulation: {cfg.micro_batch_size} micro-batch × "
          f"{accum_steps} steps = {cfg.micro_batch_size * accum_steps} effective batch")

    print(f"\n{'Step':>6}  {'Loss':>8}  {'LR':>10}  {'Peak MB':>10}  {'ms/step':>9}")
    print("-" * 55)

    while step < cfg.max_steps:
        t_step = time.time()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        # ── Accumulate gradients over several small micro-batches ──────
        for micro_step in range(accum_steps):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)

            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            _, loss = model(x, y)
            loss = loss / accum_steps      # average so accumulated grad matches a full batch
            loss.backward()
            accum_loss += loss.item()

        # ── Optimizer step (once per accum_steps micro-batches) ────────
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        # LR warmup (linear) then cosine
        if step < cfg.warmup_steps:
            lr_scale = (step + 1) / cfg.warmup_steps
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.lr * lr_scale
        else:
            scheduler.step()

        step_ms  = (time.time() - t_step) * 1000
        cur_loss = accum_loss              # already averaged across accum_steps
        cur_lr   = optimizer.param_groups[0]["lr"]
        mem      = get_memory_mb()

        # ── Console + log ────────────────────────────────────
        if step % cfg.log_every == 0 or step == cfg.max_steps - 1:
            print(
                f"{step:>6}  {cur_loss:>8.4f}  {cur_lr:>10.2e}"
                f"  {mem['peak_mb']:>8.1f}M  {step_ms:>8.1f}ms"
            )
            log_record({
                "step":       step,
                "loss":       cur_loss,
                "lr":         cur_lr,
                "step_ms":    round(step_ms, 2),
                **mem,
            })

        # ── Memory dump ──────────────────────────────────────
        if step % cfg.memory_log_every == 0 and step > 0:
            summary = memory_summary_str()
            log_record({"step": step, "cuda_memory_summary": summary})
            # Guard: warn if approaching 8 GB limit
            if mem["peak_mb"] > 7_500:
                print(f"  ⚠  Peak memory {mem['peak_mb']:.0f} MB is close to 8 GB limit!")

        # ── ABC stats (every 100 steps) ───────────────────────
        if step % 100 == 0:
            with torch.no_grad():
                stats = model.abc.compression_stats(model.fee.tok_emb.weight)
            log_record({"step": step, "abc_stats": stats})
            if step % cfg.log_every == 0:
                print(
                    f"         ABC → avg {stats['avg_bits']} bits  "
                    f"({stats['compression_ratio']}x vs FP32)"
                )

        step += 1

    # ── Final summary ────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\nDone. {step} steps in {elapsed:.1f}s  ({elapsed/step*1000:.1f} ms/step avg)")
    print(memory_summary_str())

    log_record({
        "event":       "training_complete",
        "total_steps": step,
        "elapsed_s":   round(elapsed, 2),
        "final_loss":  cur_loss,
        "peak_gpu_mb": get_memory_mb()["peak_mb"],
    })
    log_fh.close()

    # Save model
    ckpt_path = "seedmind_micro_abc.pt"
    torch.save({"model_state": model.state_dict(), "config": asdict(cfg)}, ckpt_path)
    print(f"Checkpoint saved → {ckpt_path}")


# ============================================================
# 5.  Entry point
# ============================================================

if __name__ == "__main__":
    # Make HuggingFace Hub downloads more tolerant of flaky/slow connections:
    # more retries, longer timeout, before any `datasets`/`transformers` import.
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")     # seconds per request
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

    parser = argparse.ArgumentParser(description="SeedMind Micro-Core ABC training")
    parser.add_argument("--steps",   type=int,  default=300,   help="Number of training steps")
    parser.add_argument("--batch",   type=int,  default=64,    help="Effective (logical) batch size")
    parser.add_argument("--micro-batch", type=int, default=8,
                         help="Actual batch size per forward/backward pass (default: 8). "
                              "Lower this if you hit CUDA out-of-memory errors. "
                              "Gradient accumulation keeps --batch as the effective size.")
    parser.add_argument("--seq",     type=int,  default=512,   help="Sequence length")
    parser.add_argument("--lr",      type=float,default=3e-4,  help="Peak learning rate")
    parser.add_argument("--dry-run", action="store_true",       help="CPU test with fake data")
    parser.add_argument("--no-streaming", action="store_true",
                         help="Download+cache dataset fully instead of streaming "
                              "(slower first run, much more reliable on flaky networks)")
    parser.add_argument("--dataset", type=str, default="Bingsu/openwebtext_20p",
                         help="HF dataset repo name (default: a ~1GB OpenWebText subset). "
                              "Pass 'Salesforce/wikitext' with --dataset-config wikitext-2-raw-v1 "
                              "for a tiny ~13MB fallback if your connection can't handle ~1GB.")
    parser.add_argument("--dataset-config", type=str, default="",
                         help="HF dataset config/subset name. Empty string '' (default) means "
                              "no sub-config, used for Bingsu/openwebtext_20p.")
    parser.add_argument("--dataset-data-files", type=str,
                         default="data/train-0000[0-2]-of-00017-*.parquet",
                         help="Glob/brace pattern selecting specific shard files instead of the "
                              "whole dataset — used to cap download size to ~1GB (3 of 17 shards, "
                              "~298MB each) instead of the full ~5GB dataset. Pass '' to disable "
                              "and load every shard.")
    parser.add_argument("--log",     type=str,  default="training_log.jsonl")
    parser.add_argument("--local-corpus", type=str, default=None,
                         help="Path to a local .txt file to use as training corpus. "
                              "Bypasses HuggingFace Hub entirely — no internet needed. "
                              "Generate one with: python generate_corpus.py")
    args = parser.parse_args()

    cfg = TrainConfig(
        max_steps      = args.steps,
        batch_size     = 2 if args.dry_run else args.batch,
        micro_batch_size = 2 if args.dry_run else args.micro_batch,
        block_size     = 64 if args.dry_run else args.seq,
        lr             = args.lr,
        log_file       = args.log,
        use_streaming  = not args.no_streaming,
        dataset_name        = args.dataset,
        dataset_config      = args.dataset_config if args.dataset_config else None,
        dataset_data_files  = args.dataset_data_files if args.dataset_data_files else None,
        local_corpus_path   = args.local_corpus,
        n_layer    = 2 if args.dry_run else 6,
        n_head     = 2 if args.dry_run else 8,
        n_embd     = 64 if args.dry_run else 512,
        vocab_size = 50_257,
        num_workers= 0,
    )

    # Write which dataset will be used BEFORE training starts, so the file
    # always exists even if training crashes mid-way.
    if not args.dry_run:
        source = (
            f"local file: {cfg.local_corpus_path}" if cfg.local_corpus_path
            else cfg.dataset_name
        )
        try:
            with open("ACTUAL_DATASET_USED.txt", "w") as f:
                f.write(f"{source}\n")
        except Exception:
            pass

    train(cfg, dry_run=args.dry_run)
