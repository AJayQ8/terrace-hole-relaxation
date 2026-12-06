"""Constrained diffuse curvature update. Compile the C kernel once in a temporary directory."""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
from scipy import fft, ndimage
from scipy.special import expit

SOURCE = Path(__file__).with_name("precontact_curvature.c")
F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS","ALIGNED"))
INT = ctypes.c_int
DBL = ctypes.c_double


def build():
    darwin = platform.system() == "Darwin"
    flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fno-fast-math"]
    flags += ["-dynamiclib"] if darwin else ["-shared", "-fPIC"]
    compiler = os.environ.get("CC", "cc")
    key = hashlib.sha256(SOURCE.read_bytes() + repr((compiler, flags, platform.machine())).encode()).hexdigest()[:16]
    cache = Path(tempfile.gettempdir()) / ("murphy-rounding-" + str(os.getuid()))
    cache.mkdir(mode=0o700, exist_ok=True)
    lib = cache / (key + (".dylib" if darwin else ".so"))
    if not lib.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as work:
            tmp = Path(work) / lib.name
            subprocess.run([compiler, *flags, str(SOURCE), "-o", str(tmp), "-lm"], check=True)
            os.replace(tmp, lib)
    return lib


def terrace(p):
    return p*p*(3-2*p)


def distance_grid(mask,pixel_um,dx):
    ny,nx=mask.shape
    grid=tuple(fft.next_fast_len(max(12,round(n*pixel_um/dx)),real=True) for n in (ny,nx))
    spacing=tuple(n*pixel_um/g for n,g in zip((ny,nx),grid))
    distance=(np.maximum(ndimage.distance_transform_edt(mask)-.5,0)-
              np.maximum(ndimage.distance_transform_edt(~mask)-.5,0))*pixel_um
    y,x=np.meshgrid((np.arange(grid[0])+.5)*ny/grid[0]-.5,
                    (np.arange(grid[1])+.5)*nx/grid[1]-.5,indexing="ij")
    return ndimage.map_coordinates(distance,(y,x),order=1,mode="nearest"),spacing


def image_values(u,shape):
    ny,nx=shape
    y,x=np.meshgrid((np.arange(ny)+.5)*u.shape[0]/ny-.5,
                    (np.arange(nx)+.5)*u.shape[1]/nx-.5,indexing="ij")
    return ndimage.map_coordinates(u,(y,x),order=1,mode="nearest")


class FastCurvature:
    def __init__(self, model, fields):
        self.model = model
        self.state = np.ascontiguousarray(fields,dtype=np.float64)
        if self.state.ndim != 3 or len(self.state) not in (1,2):
            raise ValueError("Expected one or two terrace layers.")
        self.scratch = np.empty(4*self.state.size,dtype=np.float64)
        self.library = ctypes.CDLL(str(build()))
        self.step = self.library.curvature_steps
        self.step.argtypes = [F64,F64,INT,INT,INT,DBL,DBL,DBL,DBL,DBL,DBL,DBL,INT,INT,ctypes.POINTER(DBL)]
        self.step.restype = INT

    def area(self):
        return float(terrace(self.state).sum()*np.prod(self.model.spacing))

    def advance(self, seconds, gain, guard):
        model = self.model
        dy,dx=model.spacing
        cell = dx*dy
        target = float(terrace(self.state).sum())
        stable=model.step_fraction*min(model.epsilon**2,.5/(dy**-2+dx**-2))/model.mobility
        n=max(1,int(np.ceil(seconds/stable)))
        dt=seconds/n
        supplied=gain/(cell*seconds)
        worst=0.
        for first in range(0,n,40):
            guard()
            error=DBL()
            status=self.step(self.state,self.scratch,*self.state.shape,dy,dx,model.epsilon,
                             model.mobility,dt,target,supplied,first,min(40,n-first),ctypes.byref(error))
            worst=max(worst,abs(error.value))
            if status or worst>1e-8:
                raise ArithmeticError(f"Local curvature step failed ({status}, {error.value} µm²).")
        return worst
