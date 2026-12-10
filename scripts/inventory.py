"""Write portable hardware/software evidence without hostnames or cloud metadata."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import torch
import mamba_ssm
import causal_conv1d

root = Path("artifacts")
root.mkdir(exist_ok=True)
result = {"torch": torch.__version__, "cuda": torch.version.cuda,
          "cpu_count": os.cpu_count(),
          "system_memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
          "gpus": [{"name": torch.cuda.get_device_name(i),
                    "capability": torch.cuda.get_device_capability(i),
                    "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                   for i in range(torch.cuda.device_count())],
          "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
result["gpu_state"] = subprocess.check_output([
    "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,power.limit",
    "--format=csv"], text=True)
(root / "environment.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "packages"}, indent=2))
