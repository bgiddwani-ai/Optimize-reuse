"""Summarize measured JSON files only; never substitute planned or estimated values."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def serving_batches(summary):
    """Subtract cumulative server counters; warmup precedes stats_before."""
    def counters(key):
        stats = summary.get(key, {}).get("model_stats", [])
        if not stats:
            return {}
        return {int(r["batch_size"]): int(r["compute_infer"]["count"])
                for r in stats[0].get("batch_stats", [])}
    before, after = counters("stats_before"), counters("stats_after")
    return {str(b): count - before.get(b, 0) for b, count in after.items()
            if count > before.get(b, 0)}


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--results", default="artifacts/results")
    p.add_argument("--output", default="reports")
    args = p.parse_args()
    root, out = Path(args.results), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows, batch_histograms = [], {}
    for path in sorted(root.glob("*/summary.json")):
        data = json.loads(path.read_text())
        histogram = serving_batches(data)
        if histogram:
            batch_histograms[path.parent.name] = histogram
        groups = defaultdict(list)
        for row in data["results"]:
            key = (row.get("sample_rate"), row.get("duration"), row.get("batch_size"),
                   row.get("concurrency"))
            groups[key].append(row)
        for key, trials in groups.items():
            rows.append({"configuration": path.parent.name,
                         **dict(zip(("sample_rate", "duration", "batch_size", "concurrency"), key)),
                         "trials": len(trials), "utterances_or_requests": trials[0].get("utterances", trials[0]["requests"]),
                         **{k: median(t[k] for t in trials) for k in ("rtfx", "p50_ms", "p95_ms", "p99_ms")}})
    baseline = {(r["sample_rate"], r["duration"], r["batch_size"]): r["rtfx"]
                for r in rows if r["configuration"] == "reference"}
    serving_baseline = {r["concurrency"]: r["rtfx"] for r in rows
                        if r["configuration"].startswith("triton-torch-fp32-c")}
    for row in rows:
        ref = baseline.get((row["sample_rate"], row["duration"], row["batch_size"]))
        row["speedup_vs_local_fp32"] = row["rtfx"] / ref if ref else None
        server_ref = serving_baseline.get(row["concurrency"])
        row["speedup_vs_triton_fp32_same_concurrency"] = row["rtfx"] / server_ref if server_ref else None
        histogram = batch_histograms.get(row["configuration"], {})
        executions = sum(histogram.values())
        row["observed_mean_batch"] = (sum(int(b) * n for b, n in histogram.items()) /
                                      executions if executions else None)
    if rows:
        with (out / "performance.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    quality = []
    for path in sorted(root.glob("quality*.json")):
        obj = json.loads(path.read_text())
        quality.append({"configuration": path.stem, "passed": obj["passed"],
                        "clips": len(obj["rows"]), "clean_reference_count": obj["clean_reference_count"],
                        "minimum_output_snr_db": min(r["output_snr_db"] for r in obj["rows"]),
                        "failed_clips": sum(not r["passed"] for r in obj["rows"]), **obj["means"]})
    (out / "measured_summary.json").write_text(json.dumps({"performance": rows, "quality": quality,
        "triton_execution_batch_histograms": batch_histograms}, indent=2) + "\n")
    lines = ["# Measured results", "", "Hardware and runtime: see `environment.json`. Values below are medians across the recorded trials.",
             "Local RTFx includes transfers and audio transforms; Triton RTFx includes HTTP and queueing. These scopes are reported separately.",
             "", "| Configuration | Rate | Seconds | Batch | Concurrency | RTFx | p50 ms | p99 ms | Local FP32 speedup | Same-C Triton FP32 speedup | Observed mean batch |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        speedup = f"{r['speedup_vs_local_fp32']:.3f}x" if r["speedup_vs_local_fp32"] else ""
        server_speedup = f"{r['speedup_vs_triton_fp32_same_concurrency']:.3f}x" if r["speedup_vs_triton_fp32_same_concurrency"] else ""
        batch = f"{r['observed_mean_batch']:.2f}" if r["observed_mean_batch"] else ""
        lines.append(f"| {r['configuration']} | {r['sample_rate'] or ''} | {r['duration'] or ''} | {r['batch_size'] or ''} | {r['concurrency'] or ''} | {r['rtfx']:.3f} | {r['p50_ms']:.3f} | {r['p99_ms']:.3f} | {speedup} | {server_speedup} | {batch} |")
    lines += ["", "Quality deltas are candidate minus eager FP32. Gates are provisional engineering thresholds.", "",
              "| Candidate | Clips | Failed clips | Min output SNR dB | Mean STOI delta | Mean PESQ delta |",
              "|---|---:|---:|---:|---:|---:|"]
    for q in quality:
        lines.append(f"| {q['configuration']} | {q['clips']} | {q['failed_clips']} | {q['minimum_output_snr_db']:.3f} | {q.get('delta_stoi', float('nan')):.6f} | {q.get('delta_pesq', float('nan')):.6f} |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(len(rows), "performance rows;", len(quality), "quality comparisons")


if __name__ == "__main__":
    main()
