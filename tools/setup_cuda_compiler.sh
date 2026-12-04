#!/bin/sh
# Installs NVIDIA's CUDA runtime compiler (NVRTC), without root, so that the GPU kernels in
# kernels/*.cu can be compiled to the PTX text that is kept in the repository.
#
# Usage: tools/setup_cuda_compiler.sh [toolkits dir]        (default: ../toolkits)
#
# You need this only to CHANGE a GPU kernel. Building and running the library needs
# no CUDA toolkit: the compiled kernels (PTX, a text format the driver compiles for the GPU it finds)
# are in the repository, and at run time the library loads the NVIDIA driver's own library (libcuda).
#
# What it downloads, from NVIDIA's redistributable archives, into `<toolkits dir>/cuda-12.0/`
# (about 30 MB, 80 MB unpacked):
#
#   cuda_nvrtc 12.0.140   libnvrtc: compiles CUDA C kernel code to PTX, as a library
#
# Why this compiler (DECISION):
#
# - CUDA 12.0, not the newest. A driver accepts PTX from compilers up to its own CUDA version and
#   refuses newer: PTX from CUDA 13.3 failed on a machine with a CUDA 13.2 driver ("compiled with an
#   unsupported toolchain"). PTX from CUDA 12.0 loads on every driver from 525.60 (December 2022) on,
#   and the driver compiles it for any GPU it supports, the newest included. The kernels use nothing
#   that a newer compiler would add, and their results are fixed by `--fmad=false`, not by the
#   compiler.
# - NVRTC, not nvcc. nvcc reads the system's C library headers even for kernel-only code, and those of
#   a current Linux are too new for CUDA 12.0's nvcc (hundreds of errors with gcc 14). NVRTC compiles
#   device code alone and reads no system header.
#
# The archive is checked against the sha256 NVIDIA publishes in redistrib_12.0.1.json (recorded below
# on 2026-11-11). It is under the NVIDIA CUDA Toolkit licence (the archive carries it as LICENSE);
# nothing from it is copied into this repository or into a binary built with this library.
#
# Needs curl, tar with xz support, and sha256sum.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/../../toolkits}
mkdir -p "$DIR/cuda-12.0"
DIR=$(cd "$DIR" && pwd)
OUT=$DIR/cuda-12.0
BASE=https://developer.download.nvidia.com/compute/cuda/redist
PATH_IN_REDIST=cuda_nvrtc/linux-x86_64/cuda_nvrtc-linux-x86_64-12.0.140-archive.tar.xz
WANT=90199c8586a1ee88363358c25e028b1ae301457c5f3e36120a4135b8d941a5d8

if [ -f "$OUT/lib/libnvrtc.so.12" ]; then
    echo "have   $OUT/lib/libnvrtc.so.12"
    exit 0
fi
file=$OUT/$(basename "$PATH_IN_REDIST")
echo "fetch  $PATH_IN_REDIST"
curl --fail --location --silent --show-error -C - -o "$file.part" "$BASE/$PATH_IN_REDIST"
got=$(sha256sum "$file.part" | cut -d' ' -f1)
if [ "$got" != "$WANT" ]; then
    echo "sha256 mismatch for $PATH_IN_REDIST: got $got, want $WANT" >&2
    rm -f "$file.part"
    exit 1
fi
# The archive holds one top directory; its contents go straight into $OUT.
tar -xJf "$file.part" -C "$OUT" --strip-components=1
rm -f "$file.part"
echo "the CUDA runtime compiler is in $OUT ($(du -sh "$OUT" | cut -f1))"
