"""ctypes bridge to src/kernels.c (compiled on first use with the system C compiler).

Set NB_CC to choose a compiler (default: cc, then gcc, then clang). On Windows use
WSL, MSYS2/MinGW gcc, or `clang` from LLVM; the build command is printed on failure.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

_SRC = Path(__file__).with_name('kernels.c')
_LIB = None
_D = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_I = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')


def _compiler():
    for name in [os.environ.get('NB_CC'), 'cc', 'gcc', 'clang']:
        if name and shutil.which(name):
            return name
    raise RuntimeError('No C compiler found; install gcc/clang or set NB_CC.')


def lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    digest = hashlib.sha256(_SRC.read_bytes()).hexdigest()[:12]
    ext = '.dll' if sys.platform == 'win32' else '.so'
    build = Path(__file__).with_name('_build'); build.mkdir(exist_ok=True)
    target = build / f'kernels_{digest}{ext}'
    if not target.exists():
        tmp = target.with_suffix(f'.{os.getpid()}{ext}')
        cmd = [_compiler(), '-O3', '-shared', '-fPIC', '-o', str(tmp), str(_SRC), '-lm']
        if sys.platform == 'win32':
            cmd.remove('-fPIC')
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f'Compilation failed: {" ".join(cmd)}\n{e.stderr}') from e
        os.replace(tmp, target)
    L = ctypes.CDLL(str(target))
    c_int, c_dbl, c_u64 = ctypes.c_int, ctypes.c_double, ctypes.c_uint64
    L.run_neural.argtypes = [c_int] * 5 + [_D, _D, _D, _D, _D, _I, _D,
                             c_int, c_dbl, c_dbl, c_dbl, c_u64, c_dbl, c_int, c_dbl, c_dbl,
                             c_dbl, c_dbl, c_int, _I, _D, _D, _D]
    L.run_linear.argtypes = [c_int] * 3 + [_D, _D, _D, c_dbl, c_dbl, c_int, _I, _D, _D]
    L.run_supervised.argtypes = [c_int] * 5 + [c_dbl, _D, _D, _D, _D, _I]
    _LIB = L
    return L


def _c(a, dtype=np.float64):
    return np.ascontiguousarray(a, dtype=dtype)
