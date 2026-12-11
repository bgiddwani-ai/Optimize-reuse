"""Export dynamic encoder/decoder ONNX graphs and build TensorRT 10.9 candidates."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import MODEL_REVISION
from .model import configure, load_model
from .subgraphs import Encoder, Decoder, set_convolution_precision


def build_engine(onnx, plan, profiles, precision, workspace_gib, force_convolutions=False):
    import tensorrt as trt
    if not trt.__version__.startswith("10.9."):
        raise RuntimeError(f"Qualified builder API is TensorRT 10.9, found {trt.__version__}")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx).read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.FP16 if precision == "fp16" else trt.BuilderFlag.BF16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS if force_convolutions
                    else trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # InstanceNorm reduction accumulation stays FP32; convolution tactics may use half.
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        if layer.type == trt.LayerType.REDUCE:
            layer.precision = trt.float32
            for output in range(layer.num_outputs):
                layer.set_output_type(output, trt.float32)
        if force_convolutions and layer.type in (trt.LayerType.CONVOLUTION, trt.LayerType.DECONVOLUTION):
            dtype = trt.bfloat16 if precision == "bf16" else trt.float16
            layer.precision = dtype
            for output in range(layer.num_outputs):
                layer.set_output_type(output, dtype)
    for inputs in profiles:
        profile = builder.create_optimization_profile()
        for name, shapes in inputs.items():
            profile.set_shape(name, *shapes)
        config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed: {onnx}")
    Path(plan).write_bytes(bytes(serialized))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    inspector = engine.create_engine_inspector()
    Path(str(plan) + ".layers.json").write_text(
        inspector.get_engine_information(trt.LayerInformationFormat.JSON))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--snapshot", default="artifacts/upstream")
    p.add_argument("--output", required=True)
    p.add_argument("--precision", choices=["fp16", "bf16"], required=True)
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--max-seconds", type=int, default=10)
    p.add_argument("--workspace-gib", type=int, default=4)
    p.add_argument("--offline-16k", action="store_true",
                   help="Build a fixed-frequency 16 kHz profile for 1..max-seconds and batches up to max-batch")
    p.add_argument("--explicit-half", action="store_true",
                   help="Export explicit half convolution activations with FP32 norm statistics")
    p.add_argument("--force-convolutions", action="store_true",
                   help="Require half convolution tactics, failing rather than widening to FP32")
    args = p.parse_args()
    if args.max_batch < 1 or args.max_seconds < 1:
        p.error("max-batch and max-seconds must be positive")
    configure()
    model, _ = load_model(args.snapshot)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # All supported rates have roughly 200 STFT frames/sec, at most F=961.
    frames = args.max_seconds * 201 + 4
    encoder, decoder = Encoder(model).eval(), Decoder(model).eval()
    if args.explicit_half:
        dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
        set_convolution_precision(encoder, dtype)
        set_convolution_precision(decoder, dtype)
    mag = torch.rand(1, 321, 401, device="cuda")
    pha = torch.zeros_like(mag)
    with torch.inference_mode():
        encoded = encoder(mag, pha)
        torch.onnx.export(encoder, (mag, pha), str(out / "encoder.onnx"),
                          input_names=["magnitude", "phase"], output_names=["encoded"],
                          dynamic_axes={"magnitude": {0: "B", 1: "F", 2: "T"},
                                        "phase": {0: "B", 1: "F", 2: "T"},
                                        "encoded": {0: "B", 2: "T4", 3: "F2"}},
                          opset_version=17, dynamo=False)
        torch.onnx.export(decoder, (encoded,), str(out / "decoder.onnx"),
                          input_names=["encoded"], output_names=["magnitude", "real", "imag"],
                          dynamic_axes={"encoded": {0: "B", 2: "T4", 3: "F2"},
                                        **{n: {0: "B", 2: "Tout", 3: "Fout"}
                                           for n in ("magnitude", "real", "imag")}},
                          opset_version=17, dynamo=False)
    import onnx
    for name in ("encoder", "decoder"):
        onnx.checker.check_model(onnx.load(str(out / f"{name}.onnx")))
    encoder_shapes = [
        ((1, 161, 101), (1, 321, 401), (1, 961, frames)),
        ((1, 161, 101), (min(4, args.max_batch), 321, 1001), (args.max_batch, 321, 1004)),
    ]
    if args.offline_16k:
        from .audio import stft_parameters
        fft, hop, _ = stft_parameters(16000, model.cfg)
        f = fft // 2 + 1
        encoder_shapes = [((1, f, 16000 // hop + 1),
                           (min(4, args.max_batch), f, min(5, args.max_seconds) * 16000 // hop + 1),
                           (args.max_batch, f, args.max_seconds * 16000 // hop + 1))]
    # Conv stride-4 shape is floor((T+2-1)/4)+1; F stride-2 is floor((F-1)/2)+1.
    decoder_shapes = [tuple((s[0], 64, (s[2] + 1) // 4 + 1, (s[1] - 1) // 2 + 1)
                            for s in profile) for profile in encoder_shapes]
    build_engine(out / "encoder.onnx", out / "encoder.plan",
                 [{"magnitude": shapes, "phase": shapes} for shapes in encoder_shapes],
                 args.precision, args.workspace_gib, args.force_convolutions)
    build_engine(out / "decoder.onnx", out / "decoder.plan", [{"encoded": s} for s in decoder_shapes],
                 args.precision, args.workspace_gib, args.force_convolutions)
    import tensorrt as trt
    (out / "build.json").write_text(json.dumps({
        "model_revision": MODEL_REVISION, "precision_permission": args.precision,
        "activation_mode": "explicit_half" if args.explicit_half else "mixed_permission",
        "convolution_precision_required": args.force_convolutions,
        "offline_16k_profile": args.offline_16k,
        "scope": "TensorRT encoder/decoders; native Mamba CUDA; FP32 STFT/iSTFT",
        "tensorrt": trt.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "encoder_profiles": encoder_shapes, "decoder_profiles": decoder_shapes,
        "engine_sha256": {n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                          for n in ("encoder.plan", "decoder.plan")},
        "validation": "built; waveform parity and performance not yet evaluated",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
