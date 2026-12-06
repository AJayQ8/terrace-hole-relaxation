"""Dent fractions, image moments and rasterization on the experimental pixel grid."""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from matplotlib.path import Path as Polygon
from contours import read_shapes, PIXEL

WIDTHS = (1, 2, 3)


def anisotropy(mask):
    y,x = np.nonzero(mask)
    u,v = x-x.mean(), y-y.mean()
    xx,yy,xy = u@u,v@v,u@v
    return float(np.hypot(xx-yy,2*xy)/(xx+yy))


def polygon_area(points):
    p = np.asarray(points) - np.mean(points, axis=0)
    q = np.roll(p,-1,axis=0)
    return float(abs(p[:,0] @ q[:,1] - p[:,1] @ q[:,0]) / 2)


def hull_gap(points):
    hull = points[ConvexHull(points).vertices]
    area, envelope = polygon_area(points), polygon_area(hull)
    return max(0., 1-area/envelope), hull


def clip_x(points, x, side):
    """Clip an ordered outline to one half-plane, retaining intersections in order."""
    if len(points)==0:
        return points
    result=[]
    last=points[-1]
    keep_last=side*(last[0]-x)>=0
    for p in points:
        keep=side*(p[0]-x)>=0
        if keep!=keep_last:
            result.append(last+(p-last)*((x-last[0])/(p[0]-last[0])))
        if keep:
            result.append(p)
        last,keep_last=p,keep
    return np.asarray(result)


def between_parents(points, parents):
    direction=parents[1]-parents[0]
    direction/=np.linalg.norm(direction)
    perp=np.array([-direction[1],direction[0]])
    rotated=points @ np.column_stack([direction,perp])
    lo,hi=np.sort(parents @ direction)
    hull=rotated[ConvexHull(rotated).vertices]
    total=polygon_area(hull)-polygon_area(rotated)
    if total<1e-10:
        return None
    def inside(poly):
        segment=clip_x(clip_x(poly,lo,1),hi,-1)
        return polygon_area(segment) if len(segment)>2 else 0.
    return float(np.clip((inside(hull)-inside(rotated))/total,0,1))


def read_outline(mask,pitch,parents_relative=None):
    mask=ndimage.binary_fill_holes(mask)
    labels,n=ndimage.label(mask,structure=np.ones((3,3),dtype=bool))
    if n!=1:
        raise ValueError(f"Found {n} disconnected components")
    y,x=np.nonzero(labels)
    field=np.pad(mask[y.min():y.max()+1,x.min():x.max()+1],5)
    shapes=read_shapes(field,pitch)
    out={}
    q=anisotropy(field)
    for scale in WIDTHS:
        shape=shapes.get(scale)
        if shape is None or len(shape.loops)!=1:
            continue
        p=shape.loops[0]
        h,hull=hull_gap(p)
        row={"H":h,"Q":q}
        if parents_relative is not None:
            row["junction_share"]=between_parents(p,parents_relative)
        out[str(scale)]=row
    return out


def geometry_mask(z,shape):
    xy=np.column_stack((z.real,z.imag))/PIXEL
    a,b=np.maximum(0,np.floor(xy.min(axis=0)).astype(int)-1)
    e,f=np.minimum(shape[::-1],np.ceil(xy.max(axis=0)).astype(int)+2)
    if min(a,b)==0 or e==shape[1] or f==shape[0]:
        raise ArithmeticError("A moving patch reached its image boundary")
    yy,xx=np.mgrid[b:f,a:e]
    out=np.zeros(shape,bool)
    out[b:f,a:e]=Polygon(xy).contains_points(np.column_stack((xx.ravel(),yy.ravel()))).reshape(xx.shape)
    return out


def measurements(mask):
    vals=read_outline(mask,PIXEL)
    return {"H":[vals[str(v)]["H"] for v in (1,2,3)],"Q":vals["2"]["Q"]}
