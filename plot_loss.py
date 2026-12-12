"""
plot_loss.py — Loss Curve Plotter
====================================
Reads training_log.jsonl (produced by train_small.py) and generates a
single PNG: loss_curve.png — Loss vs Step, with Learning Rate on a
secondary axis.

Usage
-----
    pip install matplotlib

    python plot_loss.py
    python plot_loss.py --log training_log.jsonl --out loss_curve.png
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")  # no display needed, just save the PNG
import matplotlib.pyplot as plt


def load_records(log_path: str):
    steps, losses, lrs = [], [], []
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "loss" in rec and "step" in rec:
                steps.append(rec["step"])
                losses.append(rec["loss"])
                lrs.append(rec.get("lr", None))
    return steps, losses, lrs


def plot_loss_curve(steps, losses, lrs, out_path: str):
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(steps, losses, color="#2563eb", linewidth=2, label="Loss")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Loss", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_title("Training Loss Curve — SeedMind Micro-Core (ABC + GPT-2 tokenizer)")
    ax1.grid(True, alpha=0.3)

    if any(lr is not None for lr in lrs):
        ax2 = ax1.twinx()
        ax2.plot(steps, lrs, color="#f59e0b", linewidth=1.2,
                  linestyle="--", alpha=0.7, label="Learning Rate")
        ax2.set_ylabel("Learning Rate", color="#f59e0b")
        ax2.tick_params(axis="y", labelcolor="#f59e0b")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot loss curve from training_log.jsonl")
    parser.add_argument("--log", type=str, default="training_log.jsonl",
                         help="Path to training_log.jsonl (default: training_log.jsonl)")
    parser.add_argument("--out", type=str, default="loss_curve.png",
                         help="Output PNG path (default: loss_curve.png)")
    args = parser.parse_args()

    steps, losses, lrs = load_records(args.log)

    if not losses:
        raise SystemExit(f"No loss records found in '{args.log}'. Did training actually run?")

    print(f"Steps logged   : {len(steps)} (first={steps[0]}, last={steps[-1]})")
    print(f"Loss start     : {losses[0]:.4f}")
    print(f"Loss end       : {losses[-1]:.4f}")
    print(f"Loss reduction : {losses[0]-losses[-1]:.4f} "
          f"({100*(1 - losses[-1]/losses[0]):.1f}%)")

    plot_loss_curve(steps, losses, lrs, args.out)
