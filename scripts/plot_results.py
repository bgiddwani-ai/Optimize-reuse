"""Render presentation-ready performance figures from measured summary files."""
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
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    colors = ["#666666", "#1f77b4", "#009688", "#76b900", "#c97b1b", "#9d5fa8", "#d04d52"]
    modes = sorted({r["configuration"] for r in data if r["sample_rate"] == 16000})
    for color, mode in zip(colors, modes):
        rows = sorted((r for r in data if r["configuration"] == mode and
                       r["sample_rate"] == 16000 and r["batch_size"] == 1), key=lambda r: r["duration"])
        axes[0].plot([r["duration"] for r in rows], [r["rtfx"] for r in rows],
                     marker="o", label=mode, color=color)
    axes[0].set(title="Local enhancement · 16 kHz · batch 1", xlabel="Input duration (s)", ylabel="RTFx (higher is faster)")
    axes[0].legend(fontsize=8)
    server = sorted({r["configuration"].rsplit("-c", 1)[0] for r in data if r["concurrency"]})
    for color, mode in zip(colors, server):
        rows = sorted((r for r in data if r["configuration"].rsplit("-c", 1)[0] == mode
                       and r["concurrency"]), key=lambda r: r["concurrency"])
        axes[1].plot([r["concurrency"] for r in rows], [r["rtfx"] for r in rows],
                     marker="o", label=mode, color=color)
    axes[1].set(title="Triton HTTP · queue-inclusive throughput", xlabel="Client concurrency", ylabel="RTFx (higher is faster)")
    if server:
        axes[1].set_xscale("log", base=2)
        axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", color="#dddddd", linewidth=0.7)
        axis.set_ylim(bottom=0)
    environment = Path(args.summary).parent / "environment.json"
    hardware = "GPU"
    if environment.exists():
        devices = json.loads(environment.read_text()).get("gpus", [])
        if devices:
            hardware = devices[0]["name"]
    figure.suptitle(f"RE-USE · {hardware} · matched inputs · median of recorded trials", fontsize=14)
    figure.savefig(args.output + ".png", dpi=200)
    figure.savefig(args.output + ".svg")


if __name__ == "__main__":
    main()
