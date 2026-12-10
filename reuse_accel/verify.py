"""Fail unless the standard local matrix and requested Triton qualification are complete."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", default="artifacts/results")
    parser.add_argument("--output", default="reports/acceptance.json")
    parser.add_argument("--include-serial", action="store_true")
    parser.add_argument("--include-strict", action="store_true")
    args = parser.parse_args()
    root = Path(args.results)
    failures, completed = [], []
    local = ["reference", "torch-bf16"] + [f"hybrid-{v}-{g}"
        for v in ("bf16", "bf16-explicit") for g in ("eager", "graph")]
    serving = [f"triton-{mode}-c{c}" for mode in
        ("torch-fp32", "torch-bf16", "hybrid-bf16") for c in (1, 4, 8, 16, 32)]
    if args.include_serial:
        serving += [f"triton-{backend}-bf16-batch1-c32" for backend in ("torch", "hybrid")]
    if args.include_strict:
        local += ["hybrid-bf16-strict-eager"]
        serving += [f"triton-hybrid-bf16-strict-batch1-c{c}" for c in (1, 32)]
    reference = {}
    ref_path = root / "reference/requests.jsonl"
    if ref_path.exists():
        reference = {r["id"]: r["input_sha256"] for r in
            map(json.loads, ref_path.read_text().splitlines())}
    for name in local + serving:
        try:
            summary = json.loads((root / name / "summary.json").read_text())
            predictions = list(map(json.loads, (root / name / "requests.jsonl").read_text().splitlines()))
            is_server = name in serving
            expected_clips = 8 if is_server else 72
            expected_requests = 192 if is_server else 216
            expected_summary_rows = 3 if is_server else 27
            assert len(summary["results"]) == expected_summary_rows, "summary trial/case count"
            assert len(predictions) == expected_requests, "prediction count"
            assert set(r["trial"] for r in predictions) == {0, 1, 2}, "trial IDs"
            assert len({r["id"] for r in predictions}) == expected_clips, "unique input count"
            counts = Counter((r["id"], r["trial"]) for r in predictions)
            assert len(counts) == expected_clips * 3, "input/trial coverage"
            assert set(counts.values()) == {8 if is_server else 1}, "per-input repeat count"
            assert all(reference[r["id"]] == r["input_sha256"] for r in predictions), "input hash mismatch"
            hashes = defaultdict(set)
            for r in predictions:
                assert len(r["output_float32_sha256"]) == 64, "missing output hash"
                hashes[r["id"]].add(r["output_float32_sha256"])
            if not is_server:
                cases = Counter((r["sample_rate"], r["duration"], r["trial"])
                                for r in summary["results"])
                expected = {(sr, d, t) for sr in (8000, 16000, 48000)
                            for d in (1, 5, 10) for t in range(3)}
                assert set(cases) == expected and set(cases.values()) == {1}, "rate/duration matrix"
            else:
                assert all(r["requests"] == 64 for r in summary["results"]), "requests per trial"
                assert summary["stats_after"]["model_stats"], "missing server counters"
            quality_name = ("quality-" + name if is_server else
                "quality-torch-bf16" if name == "torch-bf16" else
                "quality-" + name.removeprefix("hybrid-"))
            if name != "reference":
                q = json.loads((root / (quality_name + ".json")).read_text())
                assert q["passed"] and all(r["passed"] for r in q["rows"]), "quality gate failed"
                assert len(q["rows"]) == expected_clips, "quality clip count"
                assert q["clean_reference_count"] == expected_clips, "missing clean reference"
                assert q["perceptual_evaluated"], "perceptual metrics missing"
            completed.append({"configuration": name, "measured_requests": len(predictions),
                              "quality_clips": expected_clips if name != "reference" else 0,
                              "inputs_with_multiple_output_hashes": sum(len(v) > 1 for v in hashes.values())})
        except (OSError, ValueError, KeyError, AssertionError) as error:
            failures.append({"configuration": name, "reason": str(error)})
    result = {"passed": not failures, "expected_configurations": len(local + serving),
              "completed": completed, "failures": failures,
              "quality_scope": "First saved output per unique input/configuration; all load responses checked finite and length-matched at runtime"}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    parity = {}
    for variant in ("bf16", "bf16-explicit"):
        hashes = []
        for mode in ("eager", "graph"):
            path = root / f"hybrid-{variant}-{mode}/requests.jsonl"
            hashes.append({r["id"]: r["output_float32_sha256"] for r in
                map(json.loads, path.read_text().splitlines()) if r["trial"] == 0} if path.exists() else {})
        if all(hashes):
            eager, graph = hashes
            parity[variant] = {"input_count": len(eager), "matching_ids": eager.keys() == graph.keys(),
                              "bitwise_equal_outputs": sum(v == graph.get(k) for k, v in eager.items())}
    (output.parent / "graph_parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "completed": len(completed), "failures": failures}, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
