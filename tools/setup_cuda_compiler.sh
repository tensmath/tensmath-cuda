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
# What it downloads, from NVIDIA's redistributable archives (each about 30 MB, 80 MB unpacked):
#
#   cuda_nvrtc 12.0.140   into <toolkits dir>/cuda-12.0/: every kernel file but fp4.cu
#   cuda_nvrtc 12.8.93    into <toolkits dir>/cuda-12.8/: fp4.cu, the 4-bit tensor-core kernels of compute
#                         capability 12.x (sm_120a), which CUDA 12.8 is the first to know
#
# Why these compilers (DECISION):
#
# - CUDA 12.0, not the newest. A driver accepts PTX from compilers up to its own CUDA version and
#   refuses newer: PTX from CUDA 13.3 failed on a machine with a CUDA 13.2 driver ("compiled with an
#   unsupported toolchain"). PTX from CUDA 12.0 loads on every driver from 525.60 (December 2022) on,
#   and the driver compiles it for any GPU it supports, the newest included. The kernels use nothing
#   that a newer compiler would add, and their results are fixed by `--fmad=false`, not by the
#   compiler.
# - CUDA 12.8 for fp4.cu only: its PTX loads on drivers from 570 on, which every driver for those GPUs is (RTX 50
#   series support began with 570), and on other GPUs that file is never loaded.
# - NVRTC, not nvcc. nvcc reads the system's C library headers even for kernel-only code, and those of
#   a current Linux are too new for CUDA 12.0's nvcc (hundreds of errors with gcc 14). NVRTC compiles
#   device code alone and reads no system header.
#
# Each archive is checked against the sha256 NVIDIA publishes in its redistrib_<version>.json (12.0.1, recorded on
# 2026-11-11; 12.8.1, on 2026-12-12). They are under the NVIDIA CUDA Toolkit licence (each archive carries it as
# LICENSE); nothing from them is copied into this repository or into a binary built with this library.
#
# Needs curl, tar with xz support, and sha256sum.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/../../toolkits}
mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd)
BASE=https://developer.download.nvidia.com/compute/cuda/redist

# install <directory> <library> <path in the redistributable tree> <sha256>
install() {
    out=$DIR/$1
    if [ -f "$out/lib/$2" ]; then
        echo "have   $out/lib/$2"
        return 0
    fi
    mkdir -p "$out"
    file=$out/$(basename "$3")
    echo "fetch  $3"
    curl --fail --location --silent --show-error -C - -o "$file.part" "$BASE/$3"
    got=$(sha256sum "$file.part" | cut -d' ' -f1)
    if [ "$got" != "$4" ]; then
        echo "sha256 mismatch for $3: got $got, want $4" >&2
        rm -f "$file.part"
        exit 1
    fi
    # The archive holds one top directory; its contents go straight into the directory.
    tar -xJf "$file.part" -C "$out" --strip-components=1
    rm -f "$file.part"
    echo "the CUDA runtime compiler is in $out ($(du -sh "$out" | cut -f1))"
}

install cuda-12.0 libnvrtc.so.12 cuda_nvrtc/linux-x86_64/cuda_nvrtc-linux-x86_64-12.0.140-archive.tar.xz \
    90199c8586a1ee88363358c25e028b1ae301457c5f3e36120a4135b8d941a5d8
install cuda-12.8 libnvrtc.so.12 cuda_nvrtc/linux-x86_64/cuda_nvrtc-linux-x86_64-12.8.93-archive.tar.xz \
    992f5e4d95cb499f41e442245efa877dbd60c711451afe680a26700d61eb3843
