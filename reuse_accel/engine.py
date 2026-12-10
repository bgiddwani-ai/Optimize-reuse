"""TensorRT 10 execution using PyTorch-owned GPU memory and current CUDA stream."""
from pathlib import Path
from math import prod

import torch


class Engine:
    def __init__(self, path):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize engine: {path}")
        self.context = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names if n not in self.inputs]
        self.signature = None
        self.profile = 0
        self.buffers = {}

    def dtype(self, name):
        return {self.trt.float32: torch.float32, self.trt.float16: torch.float16,
                self.trt.bfloat16: torch.bfloat16}[self.engine.get_tensor_dtype(name)]

    def __call__(self, **inputs):
        if set(inputs) != set(self.inputs):
            raise ValueError(f"Expected {self.inputs}, got {list(inputs)}")
        signature = tuple((name, tuple(inputs[name].shape)) for name in self.inputs)
        if signature != self.signature:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Set TensorRT shapes and allocate buffers before graph capture")
            compatible = []
            for profile_index in range(self.engine.num_optimization_profiles):
                volume = 0
                for name in self.inputs:
                    minimum, _, maximum = self.engine.get_tensor_profile_shape(name, profile_index)
                    shape = tuple(inputs[name].shape)
                    if not all(a <= b <= c for a, b, c in zip(minimum, shape, maximum)):
                        break
                    volume += prod(maximum)
                else:
                    compatible.append((volume, profile_index))
            if not compatible:
                raise ValueError(f"Input shapes outside all TensorRT profiles: {signature}")
            profile_index = min(compatible)[1]
            if profile_index != self.profile:
                if not self.context.set_optimization_profile_async(profile_index, torch.cuda.current_stream().cuda_stream):
                    raise RuntimeError("TensorRT profile switch failed")
                self.profile = profile_index
            for name in self.inputs:
                if not self.context.set_input_shape(name, tuple(inputs[name].shape)):
                    raise ValueError(f"Shape outside engine profile: {name} {inputs[name].shape}")
            self.buffers = {}
            for name in self.outputs:
                shape = tuple(self.context.get_tensor_shape(name))
                if min(shape) < 0:
                    raise RuntimeError(f"Unresolved TensorRT output: {name}: {shape}")
                self.buffers[name] = torch.empty(shape, dtype=self.dtype(name), device=inputs[self.inputs[0]].device)
            self.signature = signature
        prepared = {name: tensor.to(self.dtype(name)).contiguous() for name, tensor in inputs.items()}
        for name, tensor in {**prepared, **self.buffers}.items():
            if not tensor.is_cuda or not tensor.is_contiguous():
                raise ValueError(f"TensorRT binding must be contiguous CUDA: {name}")
            self.context.set_tensor_address(name, tensor.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return tuple(self.buffers[n] for n in self.outputs)
