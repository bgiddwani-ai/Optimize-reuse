"""Summarize measured offline trials and select only paired-quality-passing cases."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", default="artifacts/offline-l40s")
    parser.add_argument("--output", default="reports/offline-l40s")
    args = parser.parse_args()
    root, out = Path(args.results), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, configurations = [], []
    reference_path = root / "reference/summary.json"
    if not reference_path.exists():
        parser.error("Missing eager FP32 reference summary")
    expected_cases = {(r["sample_rate"], r["samples"]) for r in json.loads(reference_path.read_text())["results"]}
    for path in sorted(root.glob("*/summary.json")):
        name = path.parent.name
        summary = json.loads(path.read_text())
        quality_path = root / (name + "-quality.json")
        quality = json.loads(quality_path.read_text()) if quality_path.exists() else None
        config = summary["configuration"]
        eligible = name == "reference" or (quality is not None and quality.get("passed") is True)
        expected_trials = set(range(config["trials"]))
        groups = {}
        for result in summary["results"]:
            key = (result["sample_rate"], result["samples"], result["batch_size"])
            groups.setdefault(key, []).append(result)
        for (rate, samples, batch), trials in groups.items():
            complete = {t["trial"] for t in trials} == expected_trials and len(trials) == len(expected_trials)
            rows.append({"configuration": name, "backend": config["backend"],
                         "precision": config["precision"], "graph": config["graph"],
                         "sample_rate": rate, "samples": samples, "seconds": samples / rate,
                         "batch_size": batch, "trials": len(trials),
                         "quality_passed": eligible, "complete_trials": complete,
                         "median_rtfx": median(t["rtfx"] for t in trials),
                         "minimum_rtfx": min(t["rtfx"] for t in trials),
                         "maximum_rtfx": max(t["rtfx"] for t in trials),
                         "peak_allocated_mib": max(t["peak_allocated_bytes"] for t in trials) / 2**20,
                         "peak_reserved_mib": max(t["peak_reserved_bytes"] for t in trials) / 2**20})
        configurations.append({"name": name, "quality_passed": eligible,
                               "complete_requested_cases": {(r[0], r[1]) for r in groups} == expected_cases,
                               "missing_cases": [{"sample_rate": rate, "samples": samples}
                                                 for rate, samples in sorted(expected_cases - {(r[0], r[1]) for r in groups})],
                               "quality_clips": len(quality["rows"]) if quality else 0,
                               "quality_means": quality.get("means") if quality else None,
                               "configuration": config,
                               "graph_captures": summary["graph_captures"],
                               "capture_seconds": summary.get("audio_graph_capture_seconds"),
                               "measured_clips": sum(r["utterances"] for r in summary["results"]),
                               "measured_batches": sum(r["requests"] for r in summary["results"])})
    lookup = {(r["configuration"], r["sample_rate"], r["samples"]): r for r in rows}
    for row in rows:
        key = row["sample_rate"], row["samples"]
        fp32 = lookup.get(("reference", *key))
        eager = lookup.get(("torch-bf16-none-b1", *key))
        row["speedup_vs_fp32_b1"] = row["median_rtfx"] / fp32["median_rtfx"] if fp32 else None
        row["speedup_vs_bf16_eager_b1"] = row["median_rtfx"] / eager["median_rtfx"] if eager else None
        eager_candidates = [r for r in rows if (r["sample_rate"], r["samples"]) == key
                            and r["precision"] == "bf16" and r["graph"] == "none"
                            and r["quality_passed"] and r["complete_trials"]]
        row["speedup_vs_best_bf16_eager"] = row["median_rtfx"] / max(r["median_rtfx"] for r in eager_candidates) if eager_candidates else None
    winners = []
    for key in sorted({(r["sample_rate"], r["samples"]) for r in rows}):
        candidates = [r for r in rows if (r["sample_rate"], r["samples"]) == key
                      and r["quality_passed"] and r["complete_trials"] and r["precision"] == "bf16"]
        if candidates:
            winners.append(max(candidates, key=lambda r: r["median_rtfx"]))
    report = {"selection": "Highest measured median RTFx among complete, paired-quality-passing BF16 cases",
              "timing_scope": "Preloaded pinned H2D + complete enhancement + pinned D2H; queued on one stream with final synchronization",
              "excluded": "file IO, setup, warmup, capture, validation, export",
              "rows": rows, "configurations": configurations, "winners": winners}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if rows:
        with (out / "performance.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    table = ["| Seconds | Configuration | Actual batch | Median RTFx | vs best eager BF16 | vs FP32 B1 |",
             "|---:|---|---:|---:|---:|---:|"]
    for row in winners:
        table.append(f"| {row['seconds']:g} | {row['configuration']} | {row['batch_size']} | "
                     f"{row['median_rtfx']:.3f} | {row['speedup_vs_best_bf16_eager']:.3f}x | "
                     f"{row['speedup_vs_fp32_b1']:.3f}x |")
    (out / "WINNERS.md").write_text("# Measured offline winners\n\n" + "\n".join(table) + "\n")
    print(json.dumps({"configurations": len(configurations), "winners": winners}, indent=2))


if __name__ == "__main__":
    main()
