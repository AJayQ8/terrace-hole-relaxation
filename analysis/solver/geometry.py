"""Uniform sampling and geometry of a simple closed curve."""
import numpy as np
from scipy.spatial import cKDTree


def _cross(a, b):
    return a.real * b.imag - a.imag * b.real


def _signed_area(curve):
    centered = curve - curve[0]
    return 0.5 * float(np.sum(_cross(centered, np.roll(centered, -1))))


def _centroid(curve):
    centered = curve - curve[0]
    following = np.roll(centered, -1)
    wedges = _cross(centered, following)
    return curve[0] + np.sum((centered + following) * wedges) / (3 * wedges.sum())


def _simple_polygon(curve):
    following = np.roll(curve, -1)
    edges = following - curve
    lengths = np.abs(edges)
    epsilon = 1e-12 * max(np.ptp(curve.real), np.ptp(curve.imag))
    if lengths.min() <= epsilon:
        return False

    next_edges = np.roll(edges, -1)
    reversed_edges = (edges * next_edges.conj()).real < 0
    if np.any(reversed_edges & (np.abs(_cross(edges, next_edges)) <= epsilon * lengths)):
        return False

    centers = (curve + following) / 2
    tree = cKDTree(np.column_stack((centers.real, centers.imag)))
    pairs = tree.query_pairs(lengths.max() + epsilon, output_type="ndarray")
    separation = pairs[:, 1] - pairs[:, 0]
    i, j = pairs[(separation != 1) & (separation != len(curve) - 1)].T
    if not len(i):
        return True

    # Exclude separated bounding boxes, then test for crossing or contact.
    a, b, c, d = curve[i], following[i], curve[j], following[j]
    boxes_overlap = (
        (np.maximum(a.real, b.real) + epsilon >= np.minimum(c.real, d.real))
        & (np.maximum(c.real, d.real) + epsilon >= np.minimum(a.real, b.real))
        & (np.maximum(a.imag, b.imag) + epsilon >= np.minimum(c.imag, d.imag))
        & (np.maximum(c.imag, d.imag) + epsilon >= np.minimum(a.imag, b.imag))
    )
    ac, ad = _cross(b - a, c - a), _cross(b - a, d - a)
    ca, cb = _cross(d - c, a - c), _cross(d - c, b - c)
    scale_ab, scale_cd = epsilon * lengths[i], epsilon * lengths[j]
    same_side_ab = ((ac > scale_ab) & (ad > scale_ab)) | ((ac < -scale_ab) & (ad < -scale_ab))
    same_side_cd = ((ca > scale_cd) & (cb > scale_cd)) | ((ca < -scale_cd) & (cb < -scale_cd))
    return not np.any(boxes_overlap & ~same_side_ab & ~same_side_cd)


def _validated_loop(curve):
    curve = np.asarray(curve, dtype=np.complex128)
    if curve.ndim != 1 or len(curve) < 3 or not np.isfinite(curve).all():
        raise ValueError("Expected a finite one-dimensional complex loop.")
    curve = curve[curve != np.roll(curve, 1)]
    if len(curve) < 3 or not _simple_polygon(curve):
        raise ValueError("The input boundary must be a simple polygon.")
    signed_area = _signed_area(curve)
    if signed_area == 0:
        raise ValueError("The input boundary has zero enclosed area.")
    if signed_area < 0:
        curve = curve[::-1]
    return curve


def initialize(curve, n):
    """Sample an exterior polygon at n arclength positions, preserving area and centroid."""
    if not isinstance(n, (int, np.integer)) or n < 8:
        raise ValueError("The curve mesh must have at least eight vertices.")
    curve = _validated_loop(curve)
    closed = np.append(curve, curve[0])
    arclength = np.r_[0, np.cumsum(np.abs(np.diff(closed)))]
    positions = np.arange(n) * (arclength[-1] / n)
    sampled = np.interp(positions, arclength, closed)
    sampled_area = _signed_area(sampled)
    if sampled_area <= 0 or not _simple_polygon(sampled):
        raise ValueError("Arclength sampling needs more vertices to resolve the boundary.")
    scale = np.sqrt(_signed_area(curve) / sampled_area)
    return _centroid(curve) + scale * (sampled - _centroid(sampled))
