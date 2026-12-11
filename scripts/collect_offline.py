"""Publish portable measurement metadata and a report; large waveforms stay in artifacts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", default="reports/offline-l40s")
    p.add_argument("--archive", default="artifacts/l40s-offline-artifacts.tar.gz")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    source_hashes = Path("artifacts/source-sha256.json")
    if not source_hashes.exists():
        files = [f for base in ("reuse_accel", "scripts", "triton", "tests")
                 for f in Path(base).rglob("*") if f.is_file() and f.suffix in (".py", ".sh", ".pbtxt")]
        files += [Path("Dockerfile"), Path("pyproject.toml")]
        source_hashes.write_text(json.dumps({str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                                           for f in sorted(files)}, indent=2) + "\n")
    for directory, label in (("offline-l40s", "offline"), ("serving-l40s", "serving"), ("variable-l40s", "variable")):
        source = Path("artifacts") / directory
        files = list(source.glob("*.json")) + list(source.glob("*.log"))
        files += list(source.glob("*/summary.json")) + list(source.glob("*/requests.jsonl"))
        for file in files:
            target = out / "raw" / label / file.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
    for source, label, pattern in ((Path("artifacts/logs"), "logs", "*"),
                                   (Path("artifacts/engines/bf16-offline"), "engines", "*.json"),
                                   (Path("artifacts/profiles"), "profiles", "*/*.txt")):
        for file in source.glob(pattern):
            if file.is_file() and file.suffix in (".log", ".csv", ".exit", ".json", ".txt"):
                target = out / "raw" / label / file.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
    for source, name in (("artifacts/environment.json", "environment.json"),
                         ("artifacts/source-sha256.json", "measured_source_sha256.json")):
        shutil.copyfile(source, out / name)
    for source in (Path("data/eval"), Path("data/variable16k")):
        for name in ("manifest.jsonl", "provenance.json"):
            target = out / "raw/manifests" / source.name / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
    report = json.loads((out / "summary.json").read_text())
    acceptance = json.loads((out / "acceptance.json").read_text())
    assert acceptance["passed"]
    reference = {r["id"]: r for r in map(json.loads, Path("artifacts/offline-l40s/reference/requests.jsonl").read_text().splitlines())}
    selected, selected_quality = [], []
    table = ["| Clip | Fastest tested BF16 configuration | Batch | RTFx | vs best eager BF16 | vs FP32 B1 |",
             "|---:|---|---:|---:|---:|---:|"]
    configs = {c["name"]: c for c in report["configurations"]}
    for winner in report["winners"]:
        name = winner["configuration"]
        cfg = configs[name]["configuration"]
        q = json.loads(Path(f"artifacts/offline-l40s/{name}-quality.json").read_text())
        selected_quality += [r for r in q["rows"] if reference[r["id"]]["samples"] == winner["samples"]]
        selected.append({"sample_rate": winner["sample_rate"], "samples": winner["samples"],
                         "batch_size": winner["batch_size"], "backend": winner["backend"],
                         "precision": "bf16", "graph": winner["graph"],
                         "cudnn_benchmark": cfg.get("cudnn_benchmark", False),
                         "fused_bidirectional": cfg.get("fused_bidirectional", False),
                         "median_rtfx": winner["median_rtfx"]})
        table.append(f"| {winner['seconds']:g} s | {name} | {winner['batch_size']} | {winner['median_rtfx']:.3f} | "
                     f"{winner['speedup_vs_best_bf16_eager']:.3f}x | {winner['speedup_vs_fp32_b1']:.3f}x |")
    policy = {"scope": "Exact measured shapes only; descriptive selection, not an automatic runtime policy",
              "variable_length_recommendation": {"backend": "torch", "precision": "bf16", "graph": "none",
                                                 "batch_size": 1, "warmup": 0, "trials": 1,
                                                 "cudnn_benchmark": False, "fused_bidirectional": False},
              "fixed_shapes": selected,
              "selection_note": "Selection uses observed medians; assess setup costs and small differences before deployment",
              "selected_quality": {"clips": len(selected_quality),
                                   "mean_delta_pesq": mean(r["delta_pesq"] for r in selected_quality),
                                   "mean_delta_stoi": mean(r["delta_stoi"] for r in selected_quality),
                                   "mean_delta_si_sdr_db": mean(r["delta_si_sdr_db"] for r in selected_quality),
                                   "minimum_output_snr_db": min(r["output_snr_db"] for r in selected_quality),
                                   "worst_delta_pesq": min(r["delta_pesq"] for r in selected_quality),
                                   "worst_delta_stoi": min(r["delta_stoi"] for r in selected_quality)}}
    (out / "selection.json").write_text(json.dumps(policy, indent=2) + "\n")
    variable = []
    for file in sorted(Path("artifacts/variable-l40s").glob("*/summary.json")):
        s = json.loads(file.read_text())
        seconds = sum(r["audio_seconds"] for r in s["results"])
        wall = s["job_seconds_including_setup_and_export"]
        variable.append({"configuration": file.parent.name, "audio_seconds": seconds,
                         "job_seconds_after_imports": wall, "job_rtfx": seconds / wall,
                         "graph_captures": s["graph_captures"]})
    (out / "variable_jobs.json").write_text(json.dumps(variable, indent=2) + "\n")
    variable_table = ["| Job | Seconds | RTFx | Graph captures |", "|---|---:|---:|---:|"]
    for r in variable:
        variable_table.append(f"| {r['configuration']} | {r['job_seconds_after_imports']:.3f} | {r['job_rtfx']:.3f} | {r['graph_captures']} |")
    serving = []
    for file in sorted(Path("artifacts/serving-l40s").glob("*/summary.json")):
        s = json.loads(file.read_text())
        serving.append({"configuration": file.parent.name,
                        "median_rtfx": median(r["rtfx"] for r in s["results"]),
                        "median_p50_ms": median(r["p50_ms"] for r in s["results"]),
                        "median_p99_ms": median(r["p99_ms"] for r in s["results"])})
    (out / "serving.json").write_text(json.dumps(serving, indent=2) + "\n")
    serving_table = ["| Configuration | RTFx | p50 ms | p99 ms |", "|---|---:|---:|---:|"]
    for r in serving:
        serving_table.append(f"| {r['configuration']} | {r['median_rtfx']:.3f} | {r['median_p50_ms']:.2f} | {r['median_p99_ms']:.2f} |")
    (out / "SERVING.md").write_text("# L40S Triton HTTP controls\n\nEach point uses batch-one dispatch, 64 requests per trial and three trials. `d1`/`d5` identify seconds; `c1`/`c32` identify concurrency. Latency includes HTTP serialization, queueing, inference and response. All 16 points pass paired quality checks.\n\n" + "\n".join(serving_table) + "\n")
    kernel = {}
    for trace in Path("artifacts/profiles").glob("*/trace.json"):
        times = Counter()
        for event in json.loads(trace.read_text())["traceEvents"]:
            if event.get("cat") == "kernel" and event.get("dur", 0) > 0:
                times[event["name"]] += event["dur"]
        total = sum(times.values())
        if total:
            kernel[trace.parent.name] = {"total_kernel_ms": total / 1000,
                "selective_scan_percent": sum(v for k, v in times.items() if "selective_scan_fwd" in k) / total * 100,
                "causal_conv1d_percent": sum(v for k, v in times.items() if "causal_conv1d_fwd" in k) / total * 100,
                "top_kernels": [{"name": k, "milliseconds": v / 1000, "percent": v / total * 100}
                                for k, v in times.most_common(20)]}
    (out / "kernel_breakdown.json").write_text(json.dumps(kernel, indent=2) + "\n")
    archive = Path(args.archive)
    if archive.exists():
        sha = hashlib.sha256()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(chunk)
        (out / "artifact_archive.json").write_text(json.dumps({
            "file": str(archive), "bytes": archive.stat().st_size, "sha256": sha.hexdigest(),
            "contains": "raw waveforms, engine plans/ONNX, complete profiles, inputs/provenance, reports and logs; no model weights"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
