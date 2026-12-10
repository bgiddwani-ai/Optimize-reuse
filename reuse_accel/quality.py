"""Paired candidate-minus-FP32 waveform and optional clean-reference quality deltas."""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np

from .dataset import read_audio


def waveform_delta(reference, candidate):
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape or reference.size == 0:
        raise ValueError("Waveform lengths differ or are empty")
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        raise ValueError("Nonfinite waveform")
    error = candidate - reference
    power = float(np.sum(reference ** 2))
    error_power = float(np.sum(error ** 2))
    epsilon = 1e-20
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "relative_rmse": float(np.sqrt(error_power / max(power, epsilon))),
            "max_abs_error": float(np.max(np.abs(error))),
            "output_snr_db": float(10 * np.log10(max(power, epsilon) / max(error_power, epsilon)))}


def si_sdr(clean, estimate):
    clean = np.asarray(clean, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    clean, estimate = clean - clean.mean(), estimate - estimate.mean()
    epsilon = 1e-20
    target = np.dot(clean, estimate) / max(np.dot(clean, clean), epsilon) * clean
    return float(10 * np.log10(max(np.sum(target ** 2), epsilon) /
                              max(np.sum((estimate - target) ** 2), epsilon)))


def perceptual(clean, estimate, rate):
    from scipy.signal import resample_poly
    from pystoi import stoi
    from pesq import pesq
    # Consistent 16 kHz evaluation across all input rates.
    common = gcd(rate, 16000)
    clean = resample_poly(clean, 16000 // common, rate // common)
    estimate = resample_poly(estimate, 16000 // common, rate // common)
    return {"stoi": float(stoi(clean, estimate, 16000, extended=False)),
            "pesq": float(pesq(16000, clean, estimate, "wb"))}


def load_predictions(path):
    root = Path(path)
    rows = [json.loads(s) for s in (root / "requests.jsonl").read_text().splitlines()]
    predictions = {}
    for row in rows:
        if row["trial"] != 0:
            continue
        # Repeated load requests have the same unique first-pass output artifact.
        if "request_index" in row and row["id"] in predictions:
            continue
        if row["id"] in predictions:
            raise ValueError(f"Duplicate prediction {row['id']}")
        predictions[row["id"]] = (row, root / row["output"])
    if not predictions:
        raise ValueError("No trial-zero predictions")
    return predictions


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--perceptual", action="store_true")
    p.add_argument("--min-output-snr-db", type=float, default=20)
    p.add_argument("--max-stoi-drop", type=float, default=0.01)
    p.add_argument("--max-pesq-drop", type=float, default=0.05)
    args = p.parse_args()
    reference, candidate = load_predictions(args.reference), load_predictions(args.candidate)
    if set(reference) != set(candidate):
        raise ValueError("Reference/candidate prediction IDs differ")
    rows = []
    for identifier in reference:
        (r, rp), (c, cp) = reference[identifier], candidate[identifier]
        if (r["input_sha256"], r["sample_rate"], r.get("clean_sha256")) != (
                c["input_sha256"], c["sample_rate"], c.get("clean_sha256")):
            raise ValueError(f"Unmatched input or clean reference: {identifier}")
        if r["backend"] != "torch" or r["precision"] != "fp32" or r.get("cuda_graph"):
            raise ValueError("Reference must be eager PyTorch FP32")
        ref, cand = np.load(rp), np.load(cp)
        row = {"id": identifier, **waveform_delta(ref, cand)}
        row["passed"] = row["output_snr_db"] >= args.min_output_snr_db
        if r.get("clean"):
            clean, rate = read_audio(r["clean"])
            if len(clean) != len(ref):
                raise ValueError("Clean reference and predictions differ in length")
            noisy, _ = read_audio(r["noisy"])
            row.update({"noisy_si_sdr_db": si_sdr(clean, noisy),
                        "reference_si_sdr_db": si_sdr(clean, ref),
                        "candidate_si_sdr_db": si_sdr(clean, cand)})
            row["delta_si_sdr_db"] = row["candidate_si_sdr_db"] - row["reference_si_sdr_db"]
            if args.perceptual:
                try:
                    ref_quality, cand_quality = perceptual(clean, ref, rate), perceptual(clean, cand, rate)
                    for key in ref_quality:
                        row["reference_" + key] = ref_quality[key]
                        row["candidate_" + key] = cand_quality[key]
                        row["delta_" + key] = cand_quality[key] - ref_quality[key]
                    row["passed"] &= row["delta_stoi"] >= -args.max_stoi_drop
                    row["passed"] &= row["delta_pesq"] >= -args.max_pesq_drop
                except Exception as error:
                    row["metric_error"] = str(error)
                    row["passed"] = False
        rows.append(row)
    numeric = {k for row in rows for k, value in row.items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)}
    result = {"direction": "candidate minus eager FP32; positive quality delta is better",
              "gates": vars(args), "passed": all(r["passed"] for r in rows),
              "clean_reference_count": sum("delta_si_sdr_db" in r for r in rows),
              "perceptual_evaluated": args.perceptual,
              "means": {k: float(np.mean([r[k] for r in rows if k in r])) for k in sorted(numeric)},
              "rows": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
