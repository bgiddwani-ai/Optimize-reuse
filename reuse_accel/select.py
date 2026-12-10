"""Select the fastest completed eager TensorRT candidate that passed paired gates."""
import argparse
import json
from pathlib import Path
from statistics import median


def aggregate(summary):
    results = summary["results"]
    trials = sorted({row["trial"] for row in results})
    return median(sum(r["audio_seconds"] for r in results if r["trial"] == trial) /
                  sum(r["elapsed_seconds"] for r in results if r["trial"] == trial)
                  for trial in trials)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--include-strict", action="store_true")
    args = parser.parse_args()
    root = Path(args.artifacts)
    candidates = []
    for variant in (("bf16", "bf16-explicit", "bf16-strict") if args.include_strict
                    else ("bf16", "bf16-explicit")):
        quality_path = root / f"results/quality-{variant}-eager.json"
        summary_path = root / f"results/hybrid-{variant}-eager/summary.json"
        if not quality_path.exists() or not summary_path.exists():
            continue
        quality = json.loads(quality_path.read_text())
        if quality["passed"] and quality["clean_reference_count"] == len(quality["rows"]):
            candidates.append((aggregate(json.loads(summary_path.read_text())), variant))
    if not candidates:
        raise RuntimeError("No completed TensorRT candidate passed all paired clean-reference gates")
    score, variant = max(candidates)
    result = {"engine_variant": variant, "aggregate_local_rtfx": score,
              "selection": "maximum aggregate eager local RTFx among all-quality-pass TensorRT candidates",
              "cuda_graph": False, "candidates": candidates,
              "build": json.loads((root / f"engines/{variant}/build.json").read_text())}
    selected_quality = json.loads((root / f"results/quality-{variant}-eager.json").read_text())
    result["qualification"] = {"passed": selected_quality["passed"],
        "paired_clips": len(selected_quality["rows"]),
        "quality_report": f"results/quality-{variant}-eager.json",
        "benchmark_report": f"results/hybrid-{variant}-eager/summary.json"}
    native = root / "results/torch-bf16/summary.json"
    if native.exists():
        result["eager_bf16_aggregate_rtfx"] = aggregate(json.loads(native.read_text()))
        result["faster_than_eager_bf16"] = score > result["eager_bf16_aggregate_rtfx"]
    (root / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "selected-variant.txt").write_text(variant + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
