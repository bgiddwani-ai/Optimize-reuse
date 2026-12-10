"""Export only dense convolutional subgraphs; Mamba remains a CUDA kernel path."""
import copy

import torch
from torch import nn
import torch.nn.functional as functional


class ExportableInstanceNorm(nn.Module):
    """Per-example spatial normalization, with explicit FP32 statistics.

    ONNX's InstanceNormalization exporter rejects some dynamic batch shapes.
    This equivalent expression avoids that restriction. Its delta must be tested.
    """
    def __init__(self, original):
        super().__init__()
        self.eps = original.eps
        self.weight = nn.Parameter(original.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(original.bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        mean = x.mean(dim=(2, 3), keepdim=True)
        variance = ((x - mean) ** 2).mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * torch.rsqrt(variance + self.eps)
        return (x * self.weight[None, :, None, None] + self.bias[None, :, None, None]).to(dtype)


def exportable(module):
    module = copy.deepcopy(module)
    for name, child in module.named_children():
        setattr(module, name, ExportableInstanceNorm(child) if isinstance(child, nn.InstanceNorm2d)
                else exportable(child))
    return module


def set_convolution_precision(module, dtype):
    """Use half activations while retaining FP32 normalization affine/statistics."""
    for child in module.modules():
        if isinstance(child, (nn.Conv2d, nn.PReLU)):
            child.to(dtype=dtype)
    return module


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = exportable(model.dense_encoder)

    def forward(self, magnitude, phase):
        x = torch.stack((magnitude.transpose(1, 2), phase.transpose(1, 2)), dim=1)
        x = functional.pad(x, (0, 2, 0, 2))
        return self.encoder(x.to(self.encoder.dense_conv_1[0].weight.dtype))


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.magnitude = exportable(model.mask_decoder)
        p = model.phase_decoder
        self.phase_dense = exportable(p.dense_block)
        self.up1 = exportable(p.up_conv1)
        self.up2 = exportable(p.up_conv2)
        self.real = exportable(p.phase_conv_r)
        self.imag = exportable(p.phase_conv_i)

    def forward(self, x):
        mag = self.magnitude(x)
        p = self.up1(self.phase_dense(x))
        p = self.up2(p.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        # Keep atan2 out of ONNX; preserve phase quadrants in torch.atan2.
        return mag, self.real(p), self.imag(p)
