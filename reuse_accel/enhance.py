"""Enhance one mono audio file locally or through Triton; save float32 WAV."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from .dataset import read_audio


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("input")
    p.add_argument("output", help="Output .wav path (float32, without PCM clipping)")
    p.add_argument("--url", help="Triton HTTP address, e.g. localhost:8000")
    p.add_argument("--snapshot", default="artifacts/upstream")
    p.add_argument("--engines")
    p.add_argument("--backend", choices=["torch", "hybrid"], default="hybrid")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    args = p.parse_args()
    audio, rate = read_audio(args.input)
    x = audio[None, :]
    if args.url:
        import tritonclient.http as http
        client = http.InferenceServerClient(args.url)
        sr = np.array([[rate]], dtype=np.int32)
        inputs = [http.InferInput("AUDIO", x.shape, "FP32"),
                  http.InferInput("SAMPLE_RATE", sr.shape, "INT32")]
        for tensor, value in zip(inputs, (x, sr)):
            tensor.set_data_from_numpy(value)
        enhanced = client.infer("reuse", inputs).as_numpy("ENHANCED")
    else:
        import torch
        from .runtime import Enhancer
        selected = Path("artifacts/selected-variant.txt")
        variant = selected.read_text().strip() if selected.exists() else args.precision
        engines = args.engines or str(Path("artifacts/engines") / variant)
        model = Enhancer(args.snapshot, args.backend, args.precision, engines)
        enhanced = model(torch.from_numpy(x).cuda(), rate).cpu().numpy()
    if enhanced.shape != x.shape or not np.isfinite(enhanced).all():
        raise RuntimeError("Nonfinite or length-mismatched enhanced audio")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, enhanced[0], rate, subtype="FLOAT")
    print(output, f"{rate} Hz, {len(audio)} samples")


if __name__ == "__main__":
    main()
