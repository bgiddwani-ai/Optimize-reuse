"""HTTP Triton benchmark: queue-inclusive latency, bounded concurrency, saved waveforms."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import numpy as np
import tritonclient.http as http

from .dataset import output_name, read_audio, read_manifest


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--url", default="localhost:8000")
    p.add_argument("--manifest", required=True)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--request-repeats", type=int, default=1,
                   help="Repeat the manifest within each trial to sustain the requested concurrency")
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], required=True)
    p.add_argument("--backend", choices=["torch", "hybrid"], required=True)
    p.add_argument("--graph-scope", choices=["none", "core", "audio"], default="none",
                   help="Expected server graph mode; retain matching server initialization logs")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if min(args.concurrency, args.repeat, args.warmup, args.request_repeats) < 1:
        p.error("concurrency, repeat, and warmup must be positive")
    rows = read_manifest(args.manifest)
    work = rows * args.request_repeats
    # Read once outside timed requests; HTTP serialization and network remain timed.
    audio = {r["id"]: read_audio(r["noisy"])[0][None, :] for r in rows}
    out = Path(args.output)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    control = http.InferenceServerClient(args.url, concurrency=1)
    if not control.is_model_ready("reuse"):
        raise RuntimeError("Triton model is not ready")
    state = threading.local()

    def request(row):
        if not hasattr(state, "client"):
            state.client = http.InferenceServerClient(args.url, concurrency=1)
        x = audio[row["id"]]
        rate = np.array([[row["sample_rate"]]], dtype=np.int32)
        inputs = [http.InferInput("AUDIO", x.shape, "FP32"),
                  http.InferInput("SAMPLE_RATE", rate.shape, "INT32")]
        start = time.perf_counter()
        inputs[0].set_data_from_numpy(x)
        inputs[1].set_data_from_numpy(rate)
        result = state.client.infer("reuse", inputs).as_numpy("ENHANCED")
        seconds = time.perf_counter() - start
        if result.shape != x.shape or not np.isfinite(result).all():
            raise RuntimeError("Invalid Triton output")
        return seconds, result[0].copy()

    for i in range(args.warmup):
        request(rows[i % len(rows)])
    before = control.get_inference_statistics("reuse")
    records, summaries = [], []
    for trial in range(args.repeat):
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            start = time.perf_counter()
            results = list(executor.map(request, work))
            wall = time.perf_counter() - start
        # Disk output is outside timed wall interval.
        for request_index, (row, (seconds, output)) in enumerate(zip(work, results)):
            name = "audio/" + output_name(row["id"])
            if trial == 0 and request_index < len(rows):
                np.save(out / name, output)
            records.append({**row, "trial": trial, "latency_ms": seconds * 1000,
                            "request_index": request_index,
                            "output_float32_sha256": hashlib.sha256(output.tobytes()).hexdigest(),
                            "output": name, "backend": args.backend, "precision": args.precision,
                            "cuda_graph": args.graph_scope != "none", "graph_scope": args.graph_scope,
                            "concurrency": args.concurrency})
        latency = [s * 1000 for s, _ in results]
        total_audio = sum(r["duration"] for r in work)
        summaries.append({"trial": trial, "concurrency": args.concurrency, "requests": len(work),
                          "elapsed_seconds": wall, "audio_seconds": total_audio,
                          "rtfx": total_audio / wall,
                          **{f"p{q}_ms": float(np.percentile(latency, q)) for q in (50, 95, 99)}})
    after = control.get_inference_statistics("reuse")
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "summary.json").write_text(json.dumps({"configuration": vars(args), "results": summaries,
        "scope": "HTTP serialization, network, queue, model, and response; disk IO excluded",
        "stats_before": before, "stats_after": after}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
