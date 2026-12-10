"""Render performance figures from measured summaries; isolated markers are measured points."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--summary", default="reports/measured_summary.json")
    p.add_argument("--output", default="reports/performance")
    args = p.parse_args()
    data = json.loads(Path(args.summary).read_text())["performance"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
    local = {
        "reference": ("PyTorch FP32", "#666666", "-"),
        "torch-bf16": ("PyTorch BF16", "#76b900", "-"),
        "hybrid-bf16-eager": ("TRT mixed", "#c97b1b", "-"),
        "hybrid-bf16-graph": ("TRT mixed + graph", "#c97b1b", "--"),
        "hybrid-bf16-explicit-eager": ("TRT explicit export", "#009688", "-"),
        "hybrid-bf16-explicit-graph": ("TRT explicit + graph", "#009688", "--"),
        "hybrid-bf16-strict-eager": ("TRT strict BF16", "#1f77b4", "-"),
    }
    for axis, rate in zip(axes[:2], (8000, 16000)):
        for mode, (label, color, style) in local.items():
            rows = sorted((r for r in data if r["configuration"] == mode and
                           r["sample_rate"] == rate and r["batch_size"] == 1), key=lambda r: r["duration"])
            if rows:
                axis.plot([r["duration"] for r in rows], [r["rtfx"] for r in rows],
                          marker="o", label=label, color=color, linestyle=style)
        axis.set(title=f"Local · {rate // 1000} kHz · batch 1", xlabel="Input duration (s)", ylabel="RTFx")
        axis.set_xticks([1, 5, 10])
    axes[0].legend(fontsize=8)
    labels = {
        "triton-torch-fp32": ("PyTorch FP32 · max B8", "#666666"),
        "triton-torch-bf16": ("PyTorch BF16 · max B8", "#76b900"),
        "triton-hybrid-bf16": ("TRT permissive · max B8", "#009688"),
        "triton-torch-bf16-batch1": ("PyTorch BF16 · B1", "#496f00"),
        "triton-hybrid-bf16-batch1": ("TRT permissive · B1", "#c97b1b"),
        "triton-hybrid-bf16-strict-batch1": ("TRT strict BF16 · B1", "#1f77b4"),
    }
    for mode, (label, color) in labels.items():
        rows = sorted((r for r in data if r["concurrency"] and
                       r["configuration"].rsplit("-c", 1)[0] == mode), key=lambda r: r["concurrency"])
        if rows:
            isolated = "batch1" in mode
            axes[2].plot([r["concurrency"] for r in rows], [r["rtfx"] for r in rows],
                         marker="D" if isolated else "o", label=label, color=color,
                         linestyle="None" if isolated else "-")
    axes[2].set(title="Triton HTTP · 16 kHz · 5 seconds", xlabel="Client concurrency", ylabel="RTFx")
    axes[2].set_xscale("log", base=2)
    axes[2].set_xticks([1, 4, 8, 16, 32], ["1", "4", "8", "16", "32"])
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", color="#dddddd", linewidth=0.7)
        axis.set_ylim(bottom=0)
    environment = Path(args.summary).parent / "environment.json"
    hardware = "GPU"
    if environment.exists():
        devices = json.loads(environment.read_text()).get("gpus", [])
        if devices:
            hardware = devices[0]["name"]
    figure.suptitle(f"RE-USE · {hardware} · matched inputs · median of 3 trials · higher RTFx is faster", fontsize=14)
    figure.savefig(args.output + ".png", dpi=200)
    figure.savefig(args.output + ".svg")


if __name__ == "__main__":
    main()
