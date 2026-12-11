"""Summarize actual engine inspector formats and tactic names, including FP32 widening."""
import argparse
from collections import Counter
import json
from pathlib import Path


p = argparse.ArgumentParser(__doc__)
p.add_argument("--engines", default="artifacts/engines/bf16-offline")
p.add_argument("--output", default="artifacts/engines/bf16-offline/precision.json")
args = p.parse_args()
root, result = Path(args.engines), {}
for path in sorted(root.rglob("*.layers.json")):
    layers = json.loads(path.read_text())["Layers"]
    formats = Counter(t["Format/Datatype"] for layer in layers for slot in ("Inputs", "Outputs")
                      for t in layer.get(slot, []) if "Format/Datatype" in t)
    conv = [layer for layer in layers if "Convolution" in layer["LayerType"] or
            layer["LayerType"] == "correlation"]
    bf16_conv = [layer for layer in conv if any("BFloat16" in t.get("Format/Datatype", "")
                 for slot in ("Inputs", "Outputs") for t in layer.get(slot, []))]
    result[str(path.relative_to(root))] = {
        "tensor_slot_formats": dict(formats),
        "recognized_convolution_tactics": len(conv),
        "recognized_convolution_tactics_with_bf16_slots": len(bf16_conv),
        "explicit_bf16_tactic_names": [{"layer": layer["Name"], "tactic": layer["TacticName"]}
            for layer in layers if "bf16" in layer.get("TacticName", "").lower()],
        "interpretation": "Actual inspector evidence; counts can include multiple profiles and fused layers. A BF16 flag/export does not require every convolution to remain BF16."}
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2) + "\n")
print(output)
