"""Preloaded offline inference: exact-length batches, pinned transfers, CUDA graphs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .dataset import output_name, read_audio, read_manifest
from .offline_graph import AudioGraph
from .runtime import Enhancer


def group_batches(rows, batch_size, load_repeats=1):
    """Repeat only when explicitly requested for load testing; keep actual tails."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["sample_rate"], row["samples"])].append(row)
    for shape, group in sorted(groups.items()):
        load = group * load_repeats
        yield shape, [load[i:i + batch_size] for i in range(0, len(load), batch_size)]


def save_progress(out, args, records, summaries, runner, job_start):
    """Retain completed buckets if a later shape exceeds device memory."""
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = {"configuration": vars(args), "results": summaries,
               "timing_scope": "preloaded pinned H2D + complete enhancement + pinned D2H, queued on one stream; final sync included",
               "excluded": "model load, file IO, pinning, warmup, graph capture, output validation and export",
               "job_seconds_including_setup_and_export": time.perf_counter() - job_start,
               "graph_captures": runner.graph_captures,
               "audio_graph_capture_seconds": getattr(runner, "capture_seconds", None),
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--snapshot", default="artifacts/upstream")
    p.add_argument("--backend", choices=["torch", "hybrid"], default="torch")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--engines")
    p.add_argument("--cudnn-benchmark", action="store_true",
                   help="Autotune convolution algorithms during warmup; evaluate quality before selection")
    p.add_argument("--fused-bidirectional", action="store_true",
                   help="Fuse bidirectional residual/reversal/concat with a Triton CUDA kernel")
    p.add_argument("--graph", choices=["none", "core", "audio"], default="audio")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--load-repeats", type=int, default=1,
                   help="Explicit benchmark-only repetition; never fills or labels a partial batch as full")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--seconds", type=float, nargs="+")
    p.add_argument("--export-wav", action="store_true")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if min(args.batch_size, args.load_repeats, args.trials) < 1 or args.warmup < 0:
        p.error("Batch size, repeats and trials must be positive; warmup must be nonnegative")
    if args.warmup == 0 and args.graph != "none":
        p.error("Use --graph none for a job without warmup; graph benchmarks require capture before timing")
    job_start = time.perf_counter()
    rows = [r for r in read_manifest(args.manifest) if r["sample_rate"] == args.sample_rate
            and (not args.seconds or any(abs(r["duration"] - d) < 1e-8 for d in args.seconds))]
    if not rows:
        p.error("No clips match the requested rate and durations")
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        p.error("Output directory is not empty; preserve existing evidence by choosing a fresh path")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    enhancer = Enhancer(args.snapshot, args.backend, args.precision, args.engines,
                        cuda_graph=args.graph == "core")
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    if args.fused_bidirectional:
        from .fused import enable_fused_bidirectional
        enable_fused_bidirectional(enhancer.model)
    runner = AudioGraph(enhancer) if args.graph == "audio" else enhancer
    records, summaries = [], []
    for (rate, samples), batches in group_batches(rows, args.batch_size, args.load_repeats):
        # All file IO, stacking and pinning happen before steady-state timing.
        prepared = []
        for batch in batches:
            x = torch.from_numpy(np.stack([read_audio(r["noisy"])[0] for r in batch])).pin_memory()
            y = torch.empty_like(x, pin_memory=True)
            prepared.append((batch, x, y))
        shapes = {tuple(x.shape) for _, x, _ in prepared}
        # One active graph avoids retaining unbounded per-length memory. Process
        # full batches and tails as separate buckets to exclude capture reliably.
        for shape in sorted(shapes):
            current = [(b, x, y) for b, x, y in prepared if tuple(x.shape) == shape]
            gpu_input = torch.empty(shape, device="cuda", dtype=torch.float32)
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.inference_mode():
                for _ in range(args.warmup):
                    gpu_input.copy_(current[0][1], non_blocking=True)
                    runner(gpu_input, rate)
                torch.cuda.synchronize()
                captures = runner.graph_captures
                for trial in range(args.trials):
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    before.record()
                    for _, x, y in current:
                        gpu_input.copy_(x, non_blocking=True)
                        y.copy_(runner(gpu_input, rate), non_blocking=True)
                    after.record()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if runner.graph_captures != captures:
                        raise RuntimeError("Graph capture occurred inside steady-state measurement")
                    audio_seconds = sum(len(b) * samples / rate for b, _, _ in current)
                    summaries.append({"trial": trial, "sample_rate": rate, "samples": samples,
                                      "duration": samples / rate, "batch_size": shape[0],
                                      "requested_batch_size": args.batch_size,
                                      "requests": len(current), "utterances": sum(len(b) for b, _, _ in current),
                                      "unique_utterances": len({r["id"] for b, _, _ in current for r in b}),
                                      "audio_seconds": audio_seconds, "elapsed_seconds": elapsed,
                                      "rtfx": audio_seconds / elapsed,
                                      "stream_ms": before.elapsed_time(after),
                                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
                    seen = set()
                    for request_index, (batch, _, output) in enumerate(current):
                        values = output.numpy()
                        if values.shape != shape or not np.isfinite(values).all():
                            raise RuntimeError("Invalid model output")
                        for index, row in enumerate(batch):
                            target = f"audio/b{shape[0]}-" + output_name(row["id"])
                            if trial == 0 and row["id"] not in seen:
                                np.save(out / target, values[index])
                                if args.export_wav:
                                    import soundfile as sf
                                    sf.write(out / target.replace(".npy", ".wav"), values[index], rate, subtype="FLOAT")
                            seen.add(row["id"])
                            records.append({**row, "trial": trial, "request_index": request_index,
                                            "batch_size": shape[0], "output": target,
                                            "output_float32_sha256": hashlib.sha256(values[index].tobytes()).hexdigest(),
                                            "backend": args.backend, "precision": args.precision,
                                            "cuda_graph": args.graph != "none", "graph_scope": args.graph})
            save_progress(out, args, records, summaries, runner, job_start)
    summary = save_progress(out, args, records, summaries, runner, job_start)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
