# FOR OWNER, LAUNCH THIS VERSION
"""Measure the INT8 tensor cores this session actually has.

The local card (TU116) has no tensor cores, so `mma.sync` can be compiled there but never run. This
session is the only place the rate can be measured. It compiles bench/tc_gemm.cu from the code dataset
and runs it: the probe verifies a small GEMM against a host reference and then reports T-MAC/s at the
four projections of the reference model.
"""
import glob
import subprocess


def find(name):
    hits = glob.glob("/kaggle/input/**/" + name, recursive=True)
    print("input hits for", name, hits)
    return hits[0] if hits else None


def sh(argv):
    print("$", " ".join(argv))
    r = subprocess.run(argv, capture_output=True, text=True, check=False)
    print("rc", r.returncode)
    print((r.stdout or "")[:4000])
    if r.returncode:
        print("--stderr--")
        print((r.stderr or "")[:4000])
    return r


src = find("tc_gemm.cu")
if src is None:
    raise SystemExit("tc_gemm.cu is not in the code dataset; upload it before launching")
sh(["nvidia-smi", "-L"])
r = sh(["nvcc", "-O3", "-std=c++17", "-arch=sm_75", "-o", "/kaggle/working/tc_gemm", src])
if r.returncode == 0:
    sh(["/kaggle/working/tc_gemm"])
