#!/bin/sh
# Compiles the GPU kernels (kernels/*.cu) to PTX, the text form the library loads at run time.
#
# Usage: tools/build_cuda_kernels.sh [toolkits dir]        (default: ../toolkits)
#
# Run it after changing a .cu file, and commit the .ptx with the source. It needs NVIDIA's runtime
# compiler, which tools/setup_cuda_compiler.sh installs without root (and says why CUDA 12.0), and
# python3. Nothing else needs it: building and running the library uses the .ptx files as they are in the
# repository.
#
# The first line of each .ptx records the sha256 of the source it was made from (and of the headers). A unit
# test compares that with the .cu file, on every machine, so a source change without a rebuild fails
# `make check`.
#
# Options that decide results, and must not change:
#
#   --fmad=false                  never merge a multiply and an add into one fused operation: the
#                                 kernels must give the bits of the CPU code, which rounds each
#                                 operation unless it calls fma itself
#   --gpu-architecture=compute_75 PTX for Turing (RTX 20 series) and later; the driver compiles it for
#                                 whichever GPU it finds
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/../../toolkits}
NVRTC=$DIR/cuda-12.0/lib/libnvrtc.so.12
if [ ! -f "$NVRTC" ]; then
    echo "no CUDA runtime compiler at $NVRTC; run tools/setup_cuda_compiler.sh first" >&2
    exit 1
fi

# Every kernel file is compiled for compute_75 (RTX 20 series on), except mma.cu and bf16.cu, whose tensor-core
# instructions need compute_80, and exact.cu, whose asynchronous copies (cp.async) do; the library loads those
# modules only where the driver accepts them.
arch_of() {
    case "$(basename "$1")" in
        mma.cu | bf16.cu | exact.cu) echo compute_80 ;;
        *) echo compute_75 ;;
    esac
}

# The sources and the headers every source may include by name are in kernels/.
KERNELS=$HERE/../kernels
for source in "$KERNELS"/*.cu; do
    ptx=${source%.cu}.ptx
    # NVRTC loads its builtins library (libnvrtc-builtins.so.12.0) from the library path.
    LD_LIBRARY_PATH="$(dirname "$NVRTC")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        python3 -I "$HERE/compile_ptx.py" "$NVRTC" "$source" "$ptx.body" \
        --gpu-architecture="$(arch_of "$source")" --fmad=false -default-device
    {
        # The hash covers the headers too (in name order), which every source may include.
        echo "// source sha256: $(cat "$source" "$KERNELS"/*.cuh | sha256sum | cut -d' ' -f1)"
        echo "// Made by tools/build_cuda_kernels.sh from $(basename "$source"). Do not edit; edit the source and run the script."
        cat "$ptx.body"
    } > "$ptx"
    rm -f "$ptx.body"
    echo "wrote $ptx ($(wc -c < "$ptx") bytes, $(grep -c '^.visible .entry' "$ptx") kernels)"
done
