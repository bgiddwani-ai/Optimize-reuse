"""Inference-only Triton fusion of bidirectional residuals, reversal and concat."""
from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _join(FW, BW, X, OUT, N: tl.constexpr, T: tl.constexpr, C: tl.constexpr,
          F0: tl.constexpr, F1: tl.constexpr, F2: tl.constexpr,
          B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr,
          X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr,
          BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    c = i % C
    t = i // C % T
    b = i // (C * T)
    x = tl.load(X + b * X0 + t * X1 + c * X2, mask, other=0).to(tl.float32)
    fw = tl.load(FW + b * F0 + t * F1 + c * F2, mask, other=0).to(tl.float32)
    bw = tl.load(BW + b * B0 + (T - 1 - t) * B1 + c * B2, mask, other=0).to(tl.float32)
    offset = (b * T + t) * (2 * C) + c
    tl.store(OUT + offset, fw + x, mask)
    tl.store(OUT + offset + C, bw + x, mask)


def bidirectional_join(forward, backward_reversed, residual):
    if forward.shape != residual.shape or backward_reversed.shape != residual.shape or residual.ndim != 3:
        raise ValueError("Bidirectional join requires three equal [batch, time, channels] tensors")
    if not all(t.is_cuda for t in (forward, backward_reversed, residual)):
        raise ValueError("Fused bidirectional join requires CUDA")
    dtype = torch.promote_types(forward.dtype, residual.dtype)
    b, t, c = residual.shape
    output = torch.empty((b, t, c * 2), dtype=dtype, device=residual.device)
    _join[(triton.cdiv(residual.numel(), 256),)](
        forward, backward_reversed, residual, output, residual.numel(), t, c,
        *forward.stride(), *backward_reversed.stride(), *residual.stride(), BLOCK=256)
    return output


def _forward(self, x):
    if torch.is_grad_enabled():
        raise RuntimeError("Fused bidirectional path is inference-only")
    reversed_x = torch.flip(x, dims=[1])
    forward = self.forward_blocks(x)
    backward = self.backward_blocks(reversed_x)
    joined = bidirectional_join(forward, backward, x)
    return self.norm(self.output_proj(joined))


def enable_fused_bidirectional(model):
    """Keep original Mamba scans and checkpoint tensors; replace only joins."""
    count = 0
    for tf_block in model.TSMamba:
        for block in (tf_block.time_mamba, tf_block.freq_mamba):
            block.forward = MethodType(_forward, block)
            count += 1
    return count
