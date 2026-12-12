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
# fp4.cu (compute_120a) needs CUDA 12.8's compiler, the first to know that architecture; every other file CUDA 12.0's
# (tools/setup_cuda_compiler.sh says why).
for v in 12.0 12.8; do
    if [ ! -f "$DIR/cuda-$v/lib/libnvrtc.so.12" ]; then
        echo "no CUDA $v runtime compiler in $DIR/cuda-$v; run tools/setup_cuda_compiler.sh first" >&2
        exit 1
    fi
done
nvrtc_of() {
    case "$(basename "$1")" in
        fp4.cu) echo "$DIR/cuda-12.8/lib/libnvrtc.so.12" ;;
        *) echo "$DIR/cuda-12.0/lib/libnvrtc.so.12" ;;
    esac
}

# Every kernel file is compiled for compute_75 (RTX 20 series on), except mma.cu and bf16.cu, whose tensor-core
# instructions need compute_80, exact.cu, whose asynchronous copies (cp.async) do, and fp4.cu, whose block-scaled FP4
# instruction needs compute_120a (code for compute capability 12.0 alone); the library loads those modules only where
# the driver accepts them.
arch_of() {
    case "$(basename "$1")" in
        fp4.cu) echo compute_120a ;;
        mma.cu | bf16.cu | exact.cu) echo compute_80 ;;
        *) echo compute_75 ;;
    esac
}

# The sources and the headers every source may include by name are in kernels/.
KERNELS=$HERE/../kernels

# compile <source> <ptx> <what it says it was made from> [--only=<format>]: one PTX file, with its two header lines.
compile() {
    source=$1
    ptx=$2
    made_from=$3
    shift 3
    # NVRTC loads its builtins library (libnvrtc-builtins.so.12.x) from the library path.
    nvrtc=$(nvrtc_of "$source")
    LD_LIBRARY_PATH="$(dirname "$nvrtc")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        python3 -I "$HERE/compile_ptx.py" "$nvrtc" "$source" "$ptx.body" \
        --gpu-architecture="$(arch_of "$source")" --fmad=false -default-device "$@"
    {
        # The hash covers the headers too (in name order), which every source may include.
        echo "// source sha256: $(cat "$source" "$KERNELS"/*.cuh | sha256sum | cut -d' ' -f1)"
        echo "// Made by tools/build_cuda_kernels.sh from $made_from. Do not edit; edit the source and run the script."
        cat "$ptx.body"
    } > "$ptx"
    rm -f "$ptx.body"
}

# The formats a source has kernels for: those its lines that instantiate kernels name (an upper-case macro called
# from the first column with the format first: tools/compile_ptx.py, `--only`), in the order they first appear.
formats_of() {
    sed -n 's/^[A-Z][A-Z0-9_]*(\([a-z0-9_]*\)[,)].*/\1/p' "$1" | awk '!seen[$0]++'
}

for source in "$KERNELS"/*.cu; do
    name=$(basename "$source" .cu)
    case "$name" in
        # A file of kernels for each format (and linear.cu's `common`, the kernels of no format), each loaded when
        # the library first needs it: all the formats in one file took the driver a minute to compile, the first
        # time a program ran on a machine.
        linear | mma)
            rm -rf "${KERNELS:?}/$name" "$KERNELS/$name.ptx"
            mkdir "$KERNELS/$name"
            kernels=0
            for format in $(formats_of "$source") $([ "$name" = linear ] && echo common); do
                # 177: "declared but never referenced", which the other formats' helpers all are in a file of one.
                compile "$source" "$KERNELS/$name/$format.ptx" "$name.cu (--only=$format)" "--only=$format" \
                    --diag-suppress=177
                kernels=$((kernels + $(grep -c '^.visible .entry' "$KERNELS/$name/$format.ptx")))
            done
            echo "wrote $KERNELS/$name/ ($(ls "$KERNELS/$name" | wc -l) files, $(cat "$KERNELS/$name"/*.ptx | wc -c) bytes, $kernels kernels)"
            ;;
        *)
            ptx=${source%.cu}.ptx
            compile "$source" "$ptx" "$name.cu"
            echo "wrote $ptx ($(wc -c < "$ptx") bytes, $(grep -c '^.visible .entry' "$ptx") kernels)"
            ;;
    esac
done
