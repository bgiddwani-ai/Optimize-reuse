"""Plot measured offline batch curves; all values come from offline_report output."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--report", default="reports/offline-l40s/summary.json")
    p.add_argument("--output", default="reports/offline-l40s")
    args = p.parse_args()
    rows = json.loads(Path(args.report).read_text())["rows"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    variants = [("Eager BF16", "none", "#555555", "o"),
                ("Core graph", "core", "#1976b9", "s"),
                ("Audio graph", "audio", "#679b00", "^"),
                ("Tuned eager BF16", "none-tuned", "#c18000", "D"),
                ("Tuned audio graph", "audio-tuned", "#8a3ba5", "v"),
                ("Tuned audio + fused join", "audio-fused-tuned", "#bf4280", "P")]
    for seconds, ax in zip((1, 5, 10), axes):
        current = [r for r in rows if r["seconds"] == seconds and r["quality_passed"] and r["complete_trials"]]
        for label, mode, color, marker in variants:
            points = sorted([r for r in current if r["configuration"].startswith(f"torch-bf16-{mode}-b")],
                            key=lambda r: r["batch_size"])
            if not points:
                continue
            ax.plot([r["batch_size"] for r in points], [r["median_rtfx"] for r in points],
                    marker=marker, color=color, label=label, linewidth=1.7, markersize=5)
        reference = next(r for r in current if r["configuration"] == "reference")
        ax.axhline(reference["median_rtfx"], color="#333333", linestyle="--", linewidth=1,
                   label="FP32 batch-one reference")
        trt = [r for r in current if r["backend"] == "hybrid"]
        if trt:
            best = max(trt, key=lambda r: r["median_rtfx"])
            ax.scatter([best["batch_size"]], [best["median_rtfx"]], color="#d34e45", marker="*", s=120,
                       label="Best TensorRT control", zorder=6)
        if seconds == 10:
            ax.annotate("B32 graphs: out of memory", xy=(32, 21), xytext=(7, 15),
                        fontsize=9, color="#a83730", arrowprops={"arrowstyle": "->", "color": "#a83730"})
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
        ax.set_ylim(12, max(52, max(r["median_rtfx"] for r in rows) * 1.08))
        ax.set_title(f"16 kHz · {seconds} second{'s' if seconds != 1 else ''}", fontweight="bold")
        ax.set_xlabel("Actual batch size")
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("RTFx · higher is faster")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .065), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("RE-USE offline throughput on NVIDIA L40S", fontsize=16, fontweight="bold", y=.98)
    fig.text(.5, .015, "Median of three trials · preloaded audio · complete GPU pipeline and transfers · capture and file IO excluded",
             ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(top=.81, bottom=.29, wspace=.14)
    fig.savefig(out / "performance.png", dpi=180, facecolor="white")
    fig.savefig(out / "performance.svg", facecolor="white")
    svg = out / "performance.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    variable_file = Path(args.report).parent / "variable_jobs.json"
    if variable_file.exists():
        jobs = {r["configuration"]: r for r in json.loads(variable_file.read_text())}
        order = [("reference", "FP32 eager", "#777777"),
                 ("bf16-eager", "BF16 eager", "#679b00"),
                 ("bf16-fused-eager", "BF16 fused eager", "#bf4280"),
                 ("bf16-fused-audio", "BF16 fused audio graph", "#1976b9")]
        fig, ax = plt.subplots(figsize=(9, 4))
        values = [jobs[name]["job_rtfx"] for name, _, _ in order]
        bars = ax.barh([label for _, label, _ in order], values, color=[color for _, _, color in order], height=.6)
        ax.invert_yaxis()
        for bar, value in zip(bars, values):
            ax.text(value + .25, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontweight="bold")
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_xlabel("Job RTFx · higher is faster")
        ax.set_title("24 distinct lengths, 1–10 seconds · NVIDIA L40S", fontweight="bold", pad=15)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        fig.text(.5, .025, "In-process job after Python imports; includes setup, IO, capture and WAV export. One job per mode.",
                 ha="center", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, .07, 1, 1))
        fig.savefig(out / "variable_jobs.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
