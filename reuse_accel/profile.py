"""Profile a warmed exact-shape path; profiler timings are diagnostic only."""
import argparse
from pathlib import Path

import torch

from .offline_graph import AudioGraph
from .runtime import Enhancer


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--snapshot", default="artifacts/upstream")
    p.add_argument("--backend", choices=["torch", "hybrid"], default="torch")
    p.add_argument("--engines")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--graph", choices=["none", "core", "audio"], default="none")
    p.add_argument("--seconds", type=float, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--fused-bidirectional", action="store_true")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    enhancer = Enhancer(args.snapshot, args.backend, args.precision, args.engines,
                        cuda_graph=args.graph == "core")
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    if args.fused_bidirectional:
        from .fused import enable_fused_bidirectional
        enable_fused_bidirectional(enhancer.model)
    runner = AudioGraph(enhancer) if args.graph == "audio" else enhancer
    audio = torch.randn(args.batch_size, round(16000 * args.seconds), device="cuda") * 0.05
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for _ in range(3):
            runner(audio, 16000)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True, profile_memory=True) as profiler:
            for _ in range(3):
                runner(audio, 16000)
                profiler.step()
            torch.cuda.synchronize()
    profiler.export_chrome_trace(str(out / "trace.json"))
    for sort in ("self_cuda_time_total", "self_cpu_time_total"):
        (out / (sort + ".txt")).write_text(profiler.key_averages().table(sort_by=sort, row_limit=50))


if __name__ == "__main__":
    main()
