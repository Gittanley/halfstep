"""Report what hardware and accelerators the kernel session actually has."""
import os
import subprocess

import torch

print("torch", torch.__version__, "built for cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available(), "device count", torch.cuda.device_count())
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("device", torch.cuda.get_device_name(0), "sm", p.major, p.minor,
          "vram %.2f GB" % (p.total_memory / 2 ** 30))
print("kaggle env", sorted(k for k in os.environ if "KAGGLE" in k or "GPU" in k))
r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
print("nvidia-smi rc", r.returncode)
print((r.stdout or r.stderr)[:900])
