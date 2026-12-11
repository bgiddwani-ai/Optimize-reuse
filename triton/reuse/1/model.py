import os
from collections import defaultdict

import numpy as np
import torch
import triton_python_backend_utils as pb_utils

from reuse_accel.runtime import Enhancer
from reuse_accel.offline_graph import AudioGraph


class TritonPythonModel:
    def initialize(self, args):
        torch.cuda.set_device(int(args["model_instance_device_id"]))
        use_graph = os.getenv("REUSE_CUDA_GRAPH", "0") == "1"
        graph_scope = os.getenv("REUSE_GRAPH_SCOPE", "core")
        if graph_scope not in ("core", "audio"):
            raise ValueError("REUSE_GRAPH_SCOPE must be core or audio")
        self.enhancer = Enhancer(
            os.getenv("REUSE_SNAPSHOT", "/workspace/artifacts/upstream"),
            os.getenv("REUSE_BACKEND", "hybrid"),
            os.getenv("REUSE_PRECISION", "bf16"),
            os.getenv("REUSE_ENGINES", "/workspace/artifacts/engines/bf16-strict"),
            use_graph and graph_scope == "core")
        self.runner = AudioGraph(self.enhancer) if use_graph and graph_scope == "audio" else self.enhancer
        print(f"RE-USE graph enabled={use_graph} scope={graph_scope}", flush=True)

    def execute(self, requests):
        responses = [None] * len(requests)
        groups = defaultdict(list)
        for index, request in enumerate(requests):
            try:
                audio = pb_utils.get_input_tensor_by_name(request, "AUDIO").as_numpy()
                rates = pb_utils.get_input_tensor_by_name(request, "SAMPLE_RATE").as_numpy().reshape(-1)
                if audio.ndim != 2 or len(rates) != len(audio) or len(set(rates.tolist())) != 1:
                    raise ValueError("Each request needs mono [B,N] and a uniform sample rate")
                if not np.isfinite(audio).all():
                    raise ValueError("Nonfinite input audio")
                groups[(int(rates[0]), audio.shape[1])].append((index, audio))
            except Exception as error:
                responses[index] = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error)))
        for (rate, samples), group in groups.items():
            try:
                audio = np.concatenate([x for _, x in group], axis=0)
                with torch.inference_mode():
                    capacity = self.enhancer.maximum_batch(rate, samples)
                    enhanced = np.concatenate([
                        self.runner(torch.from_numpy(audio[i:i + capacity]).cuda(), rate).cpu().numpy()
                        for i in range(0, len(audio), capacity)], axis=0)
                if not np.isfinite(enhanced).all() or enhanced.shape != audio.shape:
                    raise ValueError("Invalid enhanced output")
                offset = 0
                for index, original in group:
                    result = enhanced[offset:offset + len(original)].copy()
                    offset += len(original)
                    responses[index] = pb_utils.InferenceResponse(
                        output_tensors=[pb_utils.Tensor("ENHANCED", result)])
            except Exception as error:
                for index, _ in group:
                    responses[index] = pb_utils.InferenceResponse(error=pb_utils.TritonError(str(error)))
        return responses
