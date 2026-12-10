"""Serial matched local benchmark with wall time and CUDA core time reported separately."""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .dataset import output_name, read_audio, read_manifest
from .runtime import Enhancer


def timed(enhancer, audio, rate):
    before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    x = torch.from_numpy(audio).to("cuda")
    with torch.inference_mode():
        mag, phase = enhancer.transform.encode(x, rate)
        before.record()
        mag, phase = enhancer.run_core(mag, phase)
        after.record()
        y = enhancer.transform.decode(mag, phase, rate, x.shape[-1]).cpu().numpy()
    elapsed = time.perf_counter() - start
    if y.shape != audio.shape or not np.isfinite(y).all():
        raise RuntimeError("Invalid model output")
    return y, elapsed, before.elapsed_time(after) / 1000


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--snapshot", default="artifacts/upstream")
    p.add_argument("--backend", choices=["torch", "hybrid"], default="torch")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--engines")
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if min(args.batch_size, args.trials, args.warmup) < 1:
        p.error("batch-size, trials, and warmup must be positive")
    rows = read_manifest(args.manifest)
    enhancer = Enhancer(args.snapshot, args.backend, args.precision, args.engines, args.cuda_graph)
    out = Path(args.output)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["sample_rate"], row["samples"])].append(row)
    records, summaries = [], []
    for (rate, samples), group in sorted(groups.items()):
        batches = [group[i:i + args.batch_size] for i in range(0, len(group), args.batch_size)]
        for trial in range(args.trials):
            elapsed, total_audio, model_seconds, latencies = 0, 0, 0, []
            last_batch = None
            for batch in batches:
                audio = np.stack([read_audio(r["noisy"])[0] for r in batch])
                # Warm each exact batch shape. No time padding or repeated clips to fill a batch.
                if len(batch) != last_batch:
                    for _ in range(args.warmup):
                        timed(enhancer, audio, rate)
                    last_batch = len(batch)
                captures = enhancer.graph_captures
                y, seconds, core_seconds = timed(enhancer, audio, rate)
                if enhancer.graph_captures != captures:
                    raise RuntimeError("Unexpected graph capture during steady-state timing")
                elapsed += seconds
                model_seconds += core_seconds
                total_audio += sum(r["duration"] for r in batch)
                latencies.append(seconds * 1000)
                for index, row in enumerate(batch):
                    output = "audio/" + output_name(row["id"])
                    if trial == 0:
                        np.save(out / output, y[index])
                    records.append({**row, "trial": trial, "batch_size": len(batch),
                                    "latency_ms": seconds * 1000,
                                    "core_ms": core_seconds * 1000, "output": output,
                                    "output_float32_sha256": hashlib.sha256(y[index].tobytes()).hexdigest(),
                                    "backend": args.backend, "precision": args.precision,
                                    "cuda_graph": args.cuda_graph})
            summaries.append({"trial": trial, "sample_rate": rate,
                              "samples": samples, "duration": samples / rate,
                              "batch_size": args.batch_size, "requests": len(batches),
                              "utterances": len(group), "audio_seconds": total_audio,
                              "elapsed_seconds": elapsed, "rtfx": total_audio / elapsed,
                              "core_rtfx": total_audio / model_seconds,
                              **{f"p{q}_ms": float(np.percentile(latencies, q)) for q in (50, 95, 99)}})
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "summary.json").write_text(json.dumps({
        "configuration": vars(args), "results": summaries,
        "timing_scope": "steady-state H2D + STFT + model + artifact suppression + iSTFT + D2H; file IO excluded",
        "warmup_scope": "each exact shape before timing; graph capture excluded",
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "graph_captures": enhancer.graph_captures,
    }, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
