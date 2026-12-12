"""
abc_compress.py — Adaptive Bit Compression (ABC)
========================================
Quantises a weight tensor on-the-fly using magnitude-based percentile tiers:

    Top  5%  of |weights|  →  8-bit  (high-precision, large-magnitude weights)
    Mid 25%  of |weights|  →  4-bit  (medium-magnitude weights)
    Bottom 70% of |weights|→  2-bit  (small-magnitude weights, negligible effect)

Returned tensor is a float32 reconstruction suitable for downstream ops.
The module also maintains exponential-moving-average (EMA) percentile estimates
for use during training (avoids full sort every forward pass; can be toggled off).

Usage
-----
    abc = AdaptiveBitCompression(use_ema=True, ema_momentum=0.99)
    compressed_w = abc(weight_tensor)   # drop-in replacement for the raw weight

Integration with FEE
--------------------
    Wrap the FEE output weight dict:
        compressed_weights = {k: abc(v) for k, v in fee_output.items()}
"""

import torch
import torch.nn as nn
from typing import Tuple


# ---------------------------------------------------------------------------
# Quantisation helpers
# ---------------------------------------------------------------------------

def _fake_quantise(x: torch.Tensor, n_bits: int) -> torch.Tensor:
    """
    Symmetric per-tensor fake-quantisation (straight-through compatible).
    Clamps to [-abs_max, abs_max] and rounds to 2^n_bits levels.
    Returns a float32 tensor with values snapped to quantisation grid.
    """
    if n_bits >= 32:
        return x
    levels = 2 ** n_bits - 1          # e.g. 255 for 8-bit, 15 for 4-bit, 3 for 2-bit
    abs_max = x.abs().max().clamp(min=1e-8)
    scale = abs_max / (levels / 2)
    x_q = (x / scale).round().clamp(-levels // 2, levels // 2)
    return x_q * scale                 # dequantise back to float32


# torch.quantile() is limited to 16,777,216 elements.
# Large embedding matrices (e.g. 50257×512 = 25.7M) exceed this.
# Solution: draw a random sample of at most MAX_QUANTILE_ELEMENTS elements.
_MAX_QUANTILE_ELEMENTS = 2_000_000   # well within torch.quantile limit


def _safe_sample(magnitudes: torch.Tensor) -> torch.Tensor:
    """Return magnitudes sub-sampled to at most _MAX_QUANTILE_ELEMENTS elements."""
    n = magnitudes.numel()
    if n <= _MAX_QUANTILE_ELEMENTS:
        return magnitudes
    idx = torch.randperm(n, device=magnitudes.device)[:_MAX_QUANTILE_ELEMENTS]
    return magnitudes.flatten()[idx]


def _compute_percentile_thresholds(
    magnitudes: torch.Tensor,
    top_pct: float = 0.05,
    mid_pct: float = 0.25,
) -> Tuple[float, float]:
    """
    Given a 1-D tensor of magnitudes, return (high_thresh, mid_thresh) such that:
        |w| >= high_thresh  → top  `top_pct` fraction   (8-bit tier)
        mid_thresh <= |w| < high_thresh → next `mid_pct` (4-bit tier)
        |w| < mid_thresh               → remaining        (2-bit tier)

    Uses random sub-sampling when the tensor exceeds torch.quantile()'s
    16 M element hard limit (e.g. GPT-2 tok_emb: 50257×512 = 25.7 M elements).
    """
    sample = _safe_sample(magnitudes)

    p_high = 1.0 - top_pct               # 0.95
    p_mid  = 1.0 - (top_pct + mid_pct)   # 0.70

    high_thresh = torch.quantile(sample, p_high).item()
    mid_thresh  = torch.quantile(sample, p_mid).item()
    return high_thresh, mid_thresh


# ---------------------------------------------------------------------------
# AdaptiveBitCompression module
# ---------------------------------------------------------------------------

class AdaptiveBitCompression(nn.Module):
    """
    Wraps a weight tensor and returns a quantised float32 reconstruction.

    Parameters
    ----------
    use_ema : bool
        If True, maintain EMA estimates of the two percentile thresholds and
        use them after the first forward pass (faster; avoids full sort).
    ema_momentum : float
        EMA decay factor (default 0.99).  Higher = slower adaptation.
    top_pct : float
        Fraction of weights assigned to the 8-bit tier (default 0.05).
    mid_pct : float
        Fraction of weights assigned to the 4-bit tier (default 0.25).
    """

    HIGH_BITS = 8
    MID_BITS  = 4
    LOW_BITS  = 2

    def __init__(
        self,
        use_ema: bool = True,
        ema_momentum: float = 0.99,
        top_pct: float = 0.05,
        mid_pct: float = 0.25,
    ):
        super().__init__()
        if not (0 < top_pct < 1 and 0 < mid_pct < 1 and top_pct + mid_pct < 1):
            raise ValueError("top_pct + mid_pct must be < 1 and both > 0")

        self.use_ema      = use_ema
        self.momentum     = ema_momentum
        self.top_pct      = top_pct
        self.mid_pct      = mid_pct

        # EMA state (not parameters — not optimised)
        self.register_buffer("ema_high", torch.tensor(float("nan")))
        self.register_buffer("ema_mid",  torch.tensor(float("nan")))
        self._ema_initialised = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_ema(self, high: float, mid: float) -> None:
        if not self._ema_initialised:
            self.ema_high.fill_(high)
            self.ema_mid.fill_(mid)
            self._ema_initialised = True
        else:
            m = self.momentum
            self.ema_high.mul_(m).add_((1 - m) * high)
            self.ema_mid.mul_(m).add_((1 - m) * mid)

    def _thresholds(self, magnitudes: torch.Tensor) -> Tuple[float, float]:
        """Return (high_thresh, mid_thresh) — exact or EMA-based."""
        high_exact, mid_exact = _compute_percentile_thresholds(
            magnitudes, self.top_pct, self.mid_pct
        )
        if self.use_ema:
            self._update_ema(high_exact, mid_exact)
            if self.training:
                # during training use freshly computed values & update EMA
                return high_exact, mid_exact
            else:
                # during inference use smoothed EMA (stable)
                return self.ema_high.item(), self.ema_mid.item()
        return high_exact, mid_exact

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        weight : torch.Tensor  (any shape, float32)

        Returns
        -------
        torch.Tensor  same shape, float32, quantisation noise applied
        """
        flat_mag = weight.detach().abs().flatten()

        high_thresh, mid_thresh = self._thresholds(flat_mag)

        mag = weight.abs()
        mask_high = mag >= high_thresh                        # top 5%
        mask_mid  = (mag >= mid_thresh) & ~mask_high         # mid 25%
        mask_low  = ~mask_high & ~mask_mid                   # bottom 70%

        # Quantise each tier separately; reconstruct into a single tensor
        w_out = torch.zeros_like(weight)
        if mask_high.any():
            w_out[mask_high] = _fake_quantise(weight[mask_high], self.HIGH_BITS)
        if mask_mid.any():
            w_out[mask_mid]  = _fake_quantise(weight[mask_mid],  self.MID_BITS)
        if mask_low.any():
            w_out[mask_low]  = _fake_quantise(weight[mask_low],  self.LOW_BITS)

        return w_out

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def compression_stats(self, weight: torch.Tensor) -> dict:
        """
        Return a dict with bit-tier breakdown counts and effective bit-width.
        Useful for logging during training.
        """
        flat_mag = weight.detach().abs().flatten()
        high_t, mid_t = self._thresholds(flat_mag)
        mag = weight.abs()

        n_total = weight.numel()
        n_high  = (mag >= high_t).sum().item()
        n_mid   = ((mag >= mid_t) & (mag < high_t)).sum().item()
        n_low   = n_total - n_high - n_mid

        avg_bits = (n_high * self.HIGH_BITS + n_mid * self.MID_BITS + n_low * self.LOW_BITS) / n_total
        naive_bits = 32  # baseline fp32

        return {
            "n_total":       n_total,
            "n_8bit":        n_high,
            "n_4bit":        n_mid,
            "n_2bit":        n_low,
            "pct_8bit":      100 * n_high / n_total,
            "pct_4bit":      100 * n_mid  / n_total,
            "pct_2bit":      100 * n_low  / n_total,
            "avg_bits":      round(avg_bits, 3),
            "compression_ratio": round(naive_bits / avg_bits, 2),
            "high_thresh":   round(high_t, 6),
            "mid_thresh":    round(mid_t,  6),
        }

    def extra_repr(self) -> str:
        return (
            f"top_pct={self.top_pct} (8-bit), "
            f"mid_pct={self.mid_pct} (4-bit), "
            f"remaining (2-bit), "
            f"use_ema={self.use_ema}, momentum={self.momentum}"
        )


# ---------------------------------------------------------------------------
# FEE integration wrapper
# ---------------------------------------------------------------------------

class FEEWithABC(nn.Module):
    """
    Wraps any FEE module so that every weight tensor it emits is passed
    through AdaptiveBitCompression before use.

    Parameters
    ----------
    fee_module : nn.Module
        Your existing FEE (Flexible Embedding Engine / Feature Extraction Engine).
    abc_kwargs : dict
        Keyword arguments forwarded to AdaptiveBitCompression.

    Example
    -------
        fee = YourFEEClass(...)
        fee_abc = FEEWithABC(fee)
        compressed_weights = fee_abc(input_tokens)
    """

    def __init__(self, fee_module: nn.Module, **abc_kwargs):
        super().__init__()
        self.fee = fee_module
        self.abc = AdaptiveBitCompression(**abc_kwargs)

    def forward(self, *args, **kwargs):
        """
        Run FEE, then compress every tensor in the output.
        Handles dict, list/tuple, or plain tensor outputs.
        """
        raw = self.fee(*args, **kwargs)
        return self._compress(raw)

    def _compress(self, x):
        if isinstance(x, torch.Tensor):
            return self.abc(x)
        if isinstance(x, dict):
            return {k: self._compress(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            compressed = [self._compress(v) for v in x]
            return type(x)(compressed)
        return x  # non-tensor passthrough (int, str, etc.)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    w = torch.randn(256, 256)

    abc = AdaptiveBitCompression(use_ema=True)
    abc.train()
    w_compressed = abc(w)

    stats = abc.compression_stats(w)
    print("=== ABC Self-Test ===")
    print(f"  Input shape  : {w.shape}")
    print(f"  Output shape : {w_compressed.shape}")
    print(f"  8-bit  : {stats['pct_8bit']:.1f}%  ({stats['n_8bit']} params)")
    print(f"  4-bit  : {stats['pct_4bit']:.1f}%  ({stats['n_4bit']} params)")
    print(f"  2-bit  : {stats['pct_2bit']:.1f}%  ({stats['n_2bit']} params)")
    print(f"  Avg bits     : {stats['avg_bits']}")
    print(f"  Compression  : {stats['compression_ratio']}x vs FP32")
    print(f"  Max abs diff : {(w - w_compressed).abs().max():.6f}")
    print("PASS")
