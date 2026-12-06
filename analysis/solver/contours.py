"""Subpixel outlines and polygon moments measured from the registered masks."""
from dataclasses import dataclass
import numpy as np
from contourpy import contour_generator
from scipy import ndimage

PIXEL = 5/154
SMOOTHINGS = (1, 2, 3)


@dataclass
class Shape:
    loops: list
    area: float
    perimeter: float
    stretch: np.ndarray


def polygon_area(points):
    centered = points-points.mean()
    return float((centered.conj()*np.roll(centered,-1)).imag.sum()/2)


def centered_shape(curves):
    """Combine all resolved loops, subtracting islands' internal holes in area moments."""
    total_area = 0.
    first_moment = 0j
    for z in curves:
        after = np.roll(z,-1)
        cross = (z.conj()*after).imag
        total_area += cross.sum()/2
        first_moment += ((z+after)*cross).sum()/6
    if total_area <= 0:
        raise ArithmeticError("The closed outline has no positive area.")
    center = first_moment/total_area
    boundary, length = [], 0.
    moment = np.zeros(3)
    for curve in curves:
        z = curve-center
        after = np.roll(z,-1)
        length += abs(after-z).sum()
        x, y, u, v = z.real, z.imag, after.real, after.imag
        cross = x*v-y*u
        moment += [cross@(x*x+x*u+u*u)/12, cross@(y*y+y*v+v*v)/12,
                   cross@(2*x*y+x*v+u*y+2*u*v)/24]
        boundary.append(np.column_stack((x,y)))
    xx,yy,xy = moment/total_area
    principal = np.sqrt(np.maximum(0,np.linalg.eigvalsh([[xx,xy],[xy,yy]])))
    stretch = 4*np.array([xx-yy,2*xy])/principal.sum()
    return Shape(boundary,float(total_area),float(length),stretch)


def read_shapes(mask, pitch):
    field = ndimage.gaussian_filter(mask.astype(float),.65)
    raw = [p for p in contour_generator(z=field).lines(.5)
           if len(p)>15 and np.linalg.norm(p[-1]-p[0])<.02]
    if not raw:
        raise ValueError("No closed, readable island edge.")
    # Same area and perimeter reader and sampling as the archived merger comparisons.
    signed = [polygon_area(p[:,0]+1j*p[:,1]) for p in raw]
    outside_sign = np.sign(max(signed,key=abs))
    filtered = {s:[] for s in SMOOTHINGS}
    for p,area in zip(raw,signed):
        z = (p[:,0]+1j*p[:,1])*pitch
        if outside_sign<0:
            z = z[::-1]
        arclength = np.r_[0.,np.cumsum(abs(np.diff(z)))]
        length = arclength[-1]
        n = max(64,int(np.ceil(length/(.016*pitch/PIXEL))))
        samples = np.arange(n)*length/n
        values = np.interp(samples,arclength,z.real)+1j*np.interp(samples,arclength,z.imag)
        transform = np.fft.fft(values)
        frequency = 2*np.pi*np.fft.fftfreq(n,d=length/n)
        for s in SMOOTHINGS:
            if length>=8*s*pitch:
                filtered[s].append(np.fft.ifft(transform*np.exp(-.5*(frequency*s*pitch)**2)))
    return {s:centered_shape(curves) for s,curves in filtered.items() if curves}


def curve_samples(mask,sigma):
    # A short isotropic sample filter removes diagonal pixel staircases.
    image=ndimage.gaussian_filter(mask.astype("float64"),.65)
    loops=contour_generator(z=image).lines(.5)
    closed=[x for x in loops if len(x)>15 and np.linalg.norm(x[0]-x[-1])<.02]
    if not closed:return None
    def signed_area(x):return .5*np.sum(x[:-1,0]*x[1:,1]-x[1:,0]*x[:-1,1])
    xy=max(closed,key=lambda v:abs(signed_area(v)))*PIXEL
    if signed_area(xy)<0:xy=xy[::-1]
    ds=np.linalg.norm(np.diff(xy,axis=0),axis=1);t=np.r_[0,np.cumsum(ds)];L=t[-1]
    if L<8*sigma:return None
    n=max(64,int(np.ceil(L/.016)));s=np.arange(n)*L/n
    c=np.interp(s,t,xy[:,0])+1j*np.interp(s,t,xy[:,1])
    k=2*np.pi*np.fft.fftfreq(n,d=L/n);fft=np.fft.fft(c)*np.exp(-.5*(k*sigma)**2)
    points=np.fft.ifft(fft);vel=np.fft.ifft(1j*k*fft);acc=np.fft.ifft(-k*k*fft)
    speed=np.maximum(abs(vel),1e-7)
    kap=np.imag(np.conj(vel)*acc)/speed**3
    normal=-1j*vel/speed
    return points,normal,kap,speed
