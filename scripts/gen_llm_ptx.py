import ctypes
import os
import sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
nvrtc_path = sys.argv[1]
arch = sys.argv[2] if len(sys.argv) > 2 else "compute_80"
source = open(os.path.join(root, "src", "llm_kernels.cuh"), "rb").read()

lib = ctypes.CDLL(nvrtc_path)
program = ctypes.c_void_p()
status = lib.nvrtcCreateProgram(ctypes.byref(program), source, b"llm_kernels.cu", 0, None, None)
if status != 0:
    sys.exit("nvrtcCreateProgram failed with %d" % status)
options = [("--gpu-architecture=" + arch).encode(), b"--std=c++14"]
array = (ctypes.c_char_p * len(options))(*options)
status = lib.nvrtcCompileProgram(program, len(options), array)
size = ctypes.c_size_t()
lib.nvrtcGetProgramLogSize(program, ctypes.byref(size))
log = ctypes.create_string_buffer(size.value)
lib.nvrtcGetProgramLog(program, log)
if size.value > 1:
    print(log.value.decode())
if status != 0:
    sys.exit("kernel compilation failed with %d" % status)
lib.nvrtcGetPTXSize(program, ctypes.byref(size))
ptx = ctypes.create_string_buffer(size.value)
lib.nvrtcGetPTX(program, ptx)
text = ptx.value.decode()
if ')PTX"' in text:
    sys.exit("PTX text contains the raw string terminator")
with open(os.path.join(root, "src", "llm_kernels_ptx.inc"), "w") as f:
    f.write('R"PTX(' + text + ')PTX"\n')
print("wrote %d bytes of PTX for %s" % (len(text), arch))
