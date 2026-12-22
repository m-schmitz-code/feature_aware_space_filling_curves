"""Build the compiled C++ speedups from cpp/ into the Python package.

Usage (from the project root):

    poetry run python scripts/build_cpp.py [module ...]

Modules (source in cpp/, output in src/feature_aware_space_filling_curves/):
  feature_aware_linearization_cpp  FeatureAwareLinearization, use_cpp=True
  feature_aware_sfc_cpp            FeatureAwareSFC2D / 3D curve assembly, use_cpp=True

Notes:
  - Requires pybind11 (``pip install pybind11``) and a C++17 compiler.
  - -ffp-contract=off keeps the floating point arithmetic bit-compatible with
    the NumPy reference path (no FMA contraction), so the compiled path
    reproduces the Python results exactly. Do not add -ffast-math or
    -march=native without re-validating parity (test_feature_aware_linearization_cpp_parity.py).
"""

import os
import subprocess
import sys
import sysconfig

import pybind11


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPP_DIR = os.path.join(ROOT, "cpp")
PKG_DIR = os.path.join(ROOT, "src", "feature_aware_space_filling_curves")
MODULES = ["feature_aware_linearization_cpp", "feature_aware_sfc_cpp"]


def build(module):
    src = os.path.join(CPP_DIR, module + ".cpp")
    out = os.path.join(PKG_DIR, module + sysconfig.get_config_var("EXT_SUFFIX"))
    cmd = [
        os.environ.get("CXX", "c++"),
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        "-ffp-contract=off",
        f"-I{pybind11.get_include()}",
        f"-I{sysconfig.get_paths()['include']}",
        src,
        "-o",
        out,
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    print(f"built {out}")


def main():
    names = sys.argv[1:] or MODULES
    for name in names:
        if name not in MODULES:
            raise SystemExit(f"unknown module {name!r}; choose from {MODULES}")
        build(name)


if __name__ == "__main__":
    sys.exit(main())
