"""CUDA math check for the inference-only bidirectional Triton join."""
import argparse
import json
from pathlib import Path

import torch

from reuse_accel.fused import bidirectional_join


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.manual_seed(20261211)
    cases = []
    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for shape in ((1, 51, 64), (3, 161, 64), (161, 51, 64), (251, 161, 64)):
                for strided in (False, True):
                    b, t, c = shape
                    def make():
                        x = torch.randn((b, c, t) if strided else shape, device="cuda", dtype=dtype)
                        return x.transpose(1, 2) if strided else x
                    fw, bw, x = make(), make(), make()
                    reference = torch.cat((fw + x, torch.flip(bw + torch.flip(x, [1]), [1])), dim=-1)
                    candidate = bidirectional_join(fw, bw, x)
                    torch.testing.assert_close(candidate, reference, atol=0, rtol=0)
                    cases.append({"dtype": str(dtype), "shape": shape,
                                  "strided": strided, "bitwise_equal": torch.equal(candidate, reference)})
    result = {"passed": all(r["bitwise_equal"] for r in cases), "cases": cases}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "cases": len(cases)}))


if __name__ == "__main__":
    main()
