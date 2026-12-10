"""Reference, autocast, hybrid TensorRT, and bounded single-shape CUDA graph paths."""
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from .audio import AudioTransform, stft_parameters
from .model import configure, load_model


class Enhancer:
    def __init__(self, snapshot, backend="torch", precision="fp32", engines=None, cuda_graph=False):
        configure()
        self.model, cfg = load_model(snapshot)
        self.transform = AudioTransform(cfg)
        self.backend, self.precision = backend, precision
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Device does not support BF16")
        self.use_graph = cuda_graph
        self.graph = self.graph_shape = self.graph_inputs = self.graph_output = None
        self.graph_captures = 0
        if backend == "hybrid":
            from .engine import Engine
            if engines is None or precision == "fp32":
                raise ValueError("Hybrid requires an engine directory and fp16/bf16 precision")
            metadata = json.loads((Path(engines) / "build.json").read_text())
            if metadata["precision_permission"] != precision:
                raise ValueError("Engine precision and requested Mamba autocast precision differ")
            self.encoder = Engine(Path(engines) / "encoder.plan")
            self.decoder = Engine(Path(engines) / "decoder.plan")
        elif backend != "torch":
            raise ValueError(backend)

    def amp(self):
        return (nullcontext() if self.precision == "fp32" else
                torch.autocast("cuda", dtype=self.dtype))

    def maximum_batch(self, sample_rate, samples):
        if self.backend == "torch":
            return 8
        fft, hop, _ = stft_parameters(sample_rate, self.transform.cfg)
        frequencies, frames = fft // 2 + 1, samples // hop + 1
        capacities = []
        for index in range(self.encoder.engine.num_optimization_profiles):
            minimum, _, maximum = self.encoder.engine.get_tensor_profile_shape("magnitude", index)
            if minimum[1] <= frequencies <= maximum[1] and minimum[2] <= frames <= maximum[2]:
                capacities.append(maximum[0])
        if not capacities:
            raise ValueError("Audio shape is outside the built TensorRT profiles")
        return max(capacities)

    def core(self, mag, phase):
        if self.backend == "torch":
            with self.amp():
                magnitude, phase, _ = self.model(mag, phase)
            return magnitude.float(), phase.float()
        x, = self.encoder(magnitude=mag.contiguous(), phase=phase.contiguous())
        with self.amp():
            x = x.to(self.dtype)
            for block in self.model.TSMamba:
                x = block(x)
        values = dict(zip(self.decoder.outputs, self.decoder(encoded=x.float().contiguous())))
        magnitude, real, imag = (values[n] for n in ("magnitude", "real", "imag"))
        f, t = mag.shape[1:]
        magnitude = magnitude[:, 0].transpose(1, 2)[:, :f, :t]
        phase = torch.atan2(imag[:, 0], real[:, 0]).transpose(1, 2)[:, :f, :t]
        return magnitude.float(), phase.float()

    def run_core(self, mag, phase):
        if not self.use_graph:
            return self.core(mag, phase)
        shape = tuple(mag.shape)
        if self.graph_shape != shape:
            # One cached shape limits graph VRAM. Exact shapes preserve InstanceNorm semantics.
            self.graph = self.graph_inputs = self.graph_output = None
            self.graph_shape = None
            self.graph_inputs = (mag.clone(), phase.clone())
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.core(*self.graph_inputs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.graph_output = self.core(*self.graph_inputs)
            self.graph_shape = shape
            self.graph_captures += 1
        for target, source in zip(self.graph_inputs, (mag, phase)):
            target.copy_(source)
        self.graph.replay()
        return self.graph_output

    @torch.inference_mode()
    def __call__(self, audio, sample_rate):
        mag, phase = self.transform.encode(audio, sample_rate)
        magnitude, phase = self.run_core(mag, phase)
        return self.transform.decode(magnitude, phase, sample_rate, audio.shape[-1])
