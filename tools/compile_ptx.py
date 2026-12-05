#!/usr/bin/env python3
"""Compiles one CUDA C kernel file to PTX with NVIDIA's runtime compiler (NVRTC), called through ctypes.

Usage (tools/build_cuda_kernels.sh runs it):

    python3 -I tools/compile_ptx.py <libnvrtc.so.12> <source.cu> <output.ptx> <option>...

The options are NVRTC's (`--gpu-architecture=compute_75`, `--fmad=false`, ...), but for one of ours:

    --only=<format>   the kernels of one format (`q4_k`), or `common` for those of no format. A source instantiates a
                      format's kernels in lines of its own, a macro of an upper-case name called from the first
                      column with the format first (`DEFINE_KERNELS(q4_k)`, `FAST_ENTRIES(q6_k)`); those of
                      every other format are blanked (so line numbers stay), and
                      `TENSMATH_FORMAT_<format>` and `TENSMATH_ONE_FORMAT` are defined, for the few kernels
                      written out by hand, and the lookup tables only some formats read, to test with `#ifdef`. The library loads a format's kernels when weights of that format first arrive, so
                      the driver compiles only those a program uses.

On failure the
compiler's log is printed and the exit status is 1. Nothing but the source file and the headers beside it
(`*.cuh`, which it may include by name) is read, and those of the directories the environment variable PTX_HEADERS
names: NVRTC includes no system header.
"""
import ctypes
import glob
import os
import re
import sys


def one_format(source, only):
    """`source` with the lines that instantiate another format's kernels blanked (see `--only` above)."""
    start = re.compile(rb"^[A-Z][A-Z0-9_]*\(([a-z0-9_]+)[,)]")
    lines = source.split(b"\n")
    for i, line in enumerate(lines):
        match = start.match(line)
        if match and match.group(1) != only.encode():
            lines[i] = b""
    return b"\n".join(lines)


def main(argv):
    if len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    library, source_path, output_path, options = argv[1], argv[2], argv[3], argv[4:]
    nvrtc = ctypes.CDLL(library)
    nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p

    def check(code, what):
        if code != 0:
            raise RuntimeError(f"{what}: {nvrtc.nvrtcGetErrorString(code).decode()}")

    with open(source_path, "rb") as f:
        source = f.read()
    only = [o.split("=", 1)[1] for o in options if o.startswith("--only=")]
    options = [o for o in options if not o.startswith("--only=")]
    if only:
        source = one_format(source, only[-1])
        options += [f"-DTENSMATH_FORMAT_{only[-1]}", "-DTENSMATH_ONE_FORMAT"]
    # The headers a source may include by name: those beside it, then those of each directory PTX_HEADERS names.
    directories = [os.path.dirname(os.path.abspath(source_path))]
    for extra in filter(None, os.environ.get("PTX_HEADERS", "").split(os.pathsep)):
        if os.path.abspath(extra) not in directories:
            directories.append(os.path.abspath(extra))
    names, contents = [], []
    for directory in directories:
        for header in sorted(glob.glob(os.path.join(directory, "*.cuh"))):
            with open(header, "rb") as f:
                contents.append(f.read())
            names.append(os.path.basename(header).encode())
    header_array = (ctypes.c_char_p * len(names))(*contents)
    name_array = (ctypes.c_char_p * len(names))(*names)
    program = ctypes.c_void_p()
    check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source, source_path.encode(), len(names), header_array,
                                   name_array), "nvrtcCreateProgram")
    encoded = [o.encode() for o in options]
    array = (ctypes.c_char_p * len(encoded))(*encoded)
    result = nvrtc.nvrtcCompileProgram(program, len(encoded), array)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(log_size))
    log = ctypes.create_string_buffer(log_size.value)
    nvrtc.nvrtcGetProgramLog(program, log)
    if log.value.strip():
        print(log.value.decode(errors="replace"), file=sys.stderr)
    check(result, "nvrtcCompileProgram")
    size = ctypes.c_size_t()
    check(nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size)), "nvrtcGetPTXSize")
    ptx = ctypes.create_string_buffer(size.value)
    check(nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    with open(output_path, "wb") as f:
        f.write(ptx.value)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
