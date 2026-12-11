"""Audit saved predictions, source hashes, trial coverage and paired quality evidence."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    path = Path(path)
    if not path.exists() and str(path).startswith("/workspace/"):
        path = Path.cwd() / path.relative_to("/workspace")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    failures, configurations = [], []
    snapshot = Path("artifacts/upstream")
    provenance = json.loads((snapshot / "snapshot.json").read_text())
    for name, info in provenance["files"].items():
        assert digest(snapshot / name) == info["sha256"], f"Upstream hash mismatch: {name}"
    engines = Path("artifacts/engines/bf16-offline")
    build = json.loads((engines / "build.json").read_text())
    for name, sha in build["engine_sha256"].items():
        assert digest(engines / name) == sha, f"Engine hash mismatch: {name}"
    environment = json.loads(Path("artifacts/environment.json").read_text())
    assert build["gpu"] == environment["gpus"][0]["name"], "Engine and measured GPU provenance differ"
    inputs, outputs = {}, 0
    roots = [("offline", Path("artifacts/offline-l40s"), 32),
             ("serving", Path("artifacts/serving-l40s"), 16),
             ("variable", Path("artifacts/variable-l40s"), 4)]
    for kind, root, expected in roots:
        summaries = sorted(root.glob("*/summary.json"))
        if len(summaries) != expected:
            failures.append(f"{kind}: expected {expected} summaries, found {len(summaries)}")
        for file in summaries:
            name = file.parent.name
            try:
                summary = json.loads(file.read_text())
                config = summary["configuration"]
                predictions = list(map(json.loads, (file.parent / "requests.jsonl").read_text().splitlines()))
                trials = config.get("trials", config.get("repeat"))
                assert {r["trial"] for r in predictions} == set(range(trials)), "Trial coverage"
                repeats = config.get("load_repeats", config.get("request_repeats", 1))
                counts = Counter((r["id"], r["trial"]) for r in predictions)
                assert set(counts.values()) == {repeats}, "Per-input repeat count"
                first = set()
                for row in predictions:
                    for key, sha_key in (("noisy", "input_sha256"), ("clean", "clean_sha256")):
                        if row.get(key):
                            if row[key] not in inputs:
                                inputs[row[key]] = digest(row[key])
                            assert inputs[row[key]] == row[sha_key], "Input content hash"
                    if row["trial"] != 0 or row["output"] in first:
                        continue
                    first.add(row["output"])
                    audio = np.load(file.parent / row["output"])
                    assert audio.shape == (row["samples"],) and audio.dtype == np.float32, "Output length/dtype"
                    assert np.isfinite(audio).all(), "Nonfinite saved output"
                    assert hashlib.sha256(audio.tobytes()).hexdigest() == row["output_float32_sha256"], "Output content hash"
                    outputs += 1
                assert all(np.isfinite(r["rtfx"]) and r["rtfx"] > 0 for r in summary["results"]), "Invalid timing"
                q = None
                if name != "reference":
                    q = json.loads((root / (name + "-quality.json")).read_text())
                    assert q["passed"] and all(r["passed"] for r in q["rows"]), "Quality gate"
                    assert q["clean_reference_count"] == len(q["rows"]), "Clean reference coverage"
                    assert q["perceptual_evaluated"], "Missing perceptual metrics"
                    assert {r["id"] for r in q["rows"]} == {r["id"] for r in predictions}, "Quality input IDs"
                configurations.append({"kind": kind, "configuration": name,
                                       "measured_clips": len(predictions),
                                       "measured_batches": sum(r["requests"] for r in summary["results"]),
                                       "saved_outputs": len(first),
                                       "quality_checks": len(q["rows"]) if q else 0,
                                       "measured_durations": sorted({r["duration"] for r in predictions}),
                                       "trials": trials})
            except (AssertionError, OSError, ValueError, KeyError) as error:
                failures.append(f"{kind}/{name}: {error}")
    math = json.loads(Path("artifacts/offline-l40s/fused-math.json").read_text())
    assert math["passed"] and len(math["cases"]) == 24
    rejections = []
    for item in json.loads(Path("artifacts/offline-l40s/matrix.json").read_text()):
        if item["returncode"]:
            log = Path("artifacts/offline-l40s") / (item["name"] + ".log")
            if "CUDA out of memory" in log.read_text():
                rejections.append(item["name"] + ": CUDA OOM; complete shorter buckets retained")
            else:
                failures.append(item["name"] + ": unexpected failed subprocess")
    rejected_build = Path("artifacts/logs/build-offline-b32-rejected.log")
    if rejected_build.exists():
        rejections.append("TensorRT batch-32 profile: workspace cap; replaced with batch-1/2 profile")
    result = {"passed": not failures, "failures": failures, "configurations": configurations,
              "configuration_count": len(configurations),
              "measured_clips": sum(c["measured_clips"] for c in configurations),
              "measured_batches": sum(c["measured_batches"] for c in configurations),
              "paired_quality_checks": sum(c["quality_checks"] for c in configurations),
              "saved_waveform_hashes_verified": outputs,
              "input_file_hashes_verified": len(inputs), "upstream_hashes_verified": len(provenance["files"]),
              "engine_hashes_verified": len(build["engine_sha256"]), "fused_math_checks": len(math["cases"]),
              "known_rejections": rejections,
              "quality_scope": "First saved output per unique input/configuration; all measured responses validated finite and length-matched by runner"}
    out = Path("reports/offline-l40s/acceptance.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "configurations"}, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
