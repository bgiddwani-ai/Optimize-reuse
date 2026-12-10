"""Bounded, exact-shape, full audio CUDA graph execution for offline jobs."""
import time

import torch


class AudioGraph:
    """Own one active shape; returned CUDA output is overwritten on the next call.

    Group equal-length clips before calling. No temporal padding is performed:
    the model's InstanceNorm layers depend on the complete spatial extent.
    """

    def __init__(self, enhancer):
        if enhancer.use_graph:
            raise ValueError("Full audio capture cannot nest a core CUDA graph")
        self.enhancer = enhancer
        self.graph = self.input = self.output = self.key = None
        self.graph_captures = 0
        self.capture_seconds = 0.0

    def forward(self, audio, sample_rate):
        mag, phase = self.enhancer.transform.encode(audio, sample_rate)
        mag, phase = self.enhancer.core(mag, phase)
        return self.enhancer.transform.decode_capturable(mag, phase, sample_rate, audio.shape[-1])

    @torch.inference_mode()
    def __call__(self, audio, sample_rate):
        key = (tuple(audio.shape), sample_rate, audio.device, audio.dtype)
        if key != self.key:
            torch.cuda.synchronize()
            start = time.perf_counter()
            self.graph = self.input = self.output = self.key = None
            self.input = audio.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward(self.input, sample_rate)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.forward(self.input, sample_rate)
            self.key = key
            self.graph_captures += 1
            torch.cuda.synchronize()
            self.capture_seconds += time.perf_counter() - start
        self.input.copy_(audio)
        self.graph.replay()
        return self.output
