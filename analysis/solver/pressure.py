"""Moving terrace outlines under local curvature or one-sided Laplace pressure.

The pressure boundary value is the signed curvature. Its normal derivative
drives the motion. The prescribed net area gain is allocated uniformly or
through the exterior Laplace field. The Nyström discretization uses periodic
logarithmic product quadrature for the two-dimensional single layer.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import next_fast_len
from scipy.interpolate import CubicSpline
from scipy.linalg import circulant, solve

from geometry import _centroid, _signed_area, _simple_polygon, initialize


@lru_cache(maxsize=50)
def periodic_matrices(count):
    waves = np.fft.fftfreq(count, 1/count)
    slopes = waves.copy()
    if count % 2 == 0:
        slopes[count//2] = 0.
    derivative = circulant(np.fft.ifft(1j*slopes).real)
    second = circulant(np.fft.ifft(-waves**2).real)
    log_modes = np.zeros(count)
    nonzero = waves != 0
    log_modes[nonzero] = .5/np.abs(waves[nonzero])
    log_weights = circulant(np.fft.ifft(log_modes).real)
    chord = 2*np.abs(np.sin(np.pi*(np.arange(count)[:,None]-np.arange(count))/count))
    np.fill_diagonal(chord, 1.)
    return derivative, second, log_weights, chord


def contour_geometry(z):
    first, second, _, _ = periodic_matrices(len(z))
    # Real-valued matrix-vector products avoid promoting the dense matrices to complex.
    zp = first@z.real + 1j*(first@z.imag)
    zpp = second@z.real + 1j*(second@z.imag)
    speed = np.abs(zp)
    if np.min(speed) <= 1.e-9:
        raise ArithmeticError("Degenerate contour parameterization")
    normal = -1j*zp/speed
    curvature = (zp.conj()*zpp).imag/speed**3
    laplace_s = (second-first*((zp.conj()*zpp).real/speed**2)[:,None])/speed[:,None]**2
    return speed, normal, curvature, laplace_s


def layer_operators(z, speed, normal, curvature):
    count = len(z)
    _, _, log_weights, chord = periodic_matrices(count)
    # Rows are the evaluation nodes, columns are the source nodes.
    distance = z[None,:]-z[:,None]
    absolute = np.abs(distance)
    np.fill_diagonal(absolute, 1.)
    reference = 4*max(np.ptp(z.real),np.ptp(z.imag))
    regular = np.log(absolute/(reference*chord))
    np.fill_diagonal(regular, np.log(speed/reference))
    single = (log_weights-regular/count)*speed[None,:]
    double = -(distance*normal[None,:].conj()).real/absolute**2
    np.fill_diagonal(double, -.5*curvature)
    double *= speed[None,:]/count
    double.flat[::count+1] += .5
    # Constant interior pressure has identically zero normal derivative.
    double.flat[::count+1] -= double.sum(axis=1)
    return single, double


def resample(z):
    pair = np.r_[z,z[0]]
    distances = np.r_[0.,np.cumsum(np.abs(np.diff(pair)))]
    return CubicSpline(distances,pair,bc_type="periodic")(np.arange(len(z))*distances[-1]/len(z))


def start_curve(z, spacing, target_area=None):
    length = np.abs(np.roll(z,-1)-z).sum()
    count = max(48,2*next_fast_len(int(np.ceil(length/(2*spacing)))))
    sampled = initialize(z,count)
    sampled = resample(sampled)
    if target_area is None:
        target_area = _signed_area(sampled)
    center = _centroid(sampled)
    return center+(sampled-center)*np.sqrt(target_area/_signed_area(sampled))


def motion(z, law, coefficient_time, gain):
    speed, normal, curvature, laplace_s = contour_geometry(z)
    weights = speed*(2*np.pi/len(z))
    if law in ("local_limit", "local_harmonic"):
        operator = np.eye(len(z))-coefficient_time*laplace_s
        rhs = -coefficient_time*curvature
        if law == "local_harmonic":
            # Normalize the exterior harmonic measure to the prescribed gain.
            # Apply this drive through the same implicit operator as curvature.
            single, _ = layer_operators(z,speed,normal,curvature)
            influx = solve(single,np.ones(len(z)),check_finite=False)
            rhs += gain*(influx/(weights@influx))
        w = solve(operator,rhs,assume_a="gen",check_finite=False)
    else:
        single, interior = layer_operators(z,speed,normal,curvature)
        if law == "interior":
            boundary = interior
        elif law in ("exterior", "exterior_harmonic"):
            boundary = np.eye(len(z))-interior
        else:
            raise ValueError(f"Unrecognized law: {law}")
        operator = single-coefficient_time*(boundary@laplace_s)
        rhs = -coefficient_time*(boundary@curvature)
        if law in ("exterior", "exterior_harmonic"):
            # The bounded exterior harmonic function approaches an unknown
            # constant. Select that value by enforcing zero net harmonic flux.
            response = solve(operator,np.column_stack((rhs,np.ones(len(z)))),check_finite=False)
            w, gauge = response.T
            if law == "exterior_harmonic":
                # The far-field source feeds the contour through the exterior field.
                w = w + gauge * (gain - weights @ w) / (weights @ gauge)
                return w, normal, curvature, weights
            w = w-gauge*(weights@w)/(weights@gauge)
        else:
            w = solve(operator,rhs,check_finite=False)
    w += (gain-weights@w)/weights.sum()
    return w, normal, curvature, weights


def advance(z, start, end, coefficient, law, gain_at, max_step, guard):
    target0 = _signed_area(z)
    initial_gain = gain_at(start)
    age = float(start)
    step = min(max_step,end-start)
    count = 0
    biggest_projection = 0.
    while age < end-1e-10:
        guard()
        dt = min(step,end-age)
        gain = gain_at(age+dt)-gain_at(age)
        move, normal, curvature, weights = motion(z,law,coefficient*dt,gain)
        ratio = max(np.max(np.abs(move)) / (.42*np.mean(weights)),
                    np.max(np.abs(move*curvature)) / .22)
        if ratio <= 1.05:
            nxt = resample(z+normal*move)
            signed = _signed_area(nxt)
            if signed <= 0 or not _simple_polygon(nxt):
                ratio = 2.
        if ratio > 1.05:
            step = dt*max(.15,.72/ratio)
            if step < 1.e-6:
                raise ArithmeticError("Moving boundary could not resolve the neck")
            continue
        correct = target0+gain_at(age+dt)-initial_gain
        if correct <= 0:
            raise ValueError("Supplied area became nonpositive")
        delta = abs(signed-correct)/correct
        biggest_projection = max(biggest_projection,delta)
        center = _centroid(nxt)
        z = center+(nxt-center)*np.sqrt(correct/signed)
        age += dt
        count += 1
        step = min(max_step,dt*min(1.8,.85/max(ratio,.08)))
        if count > 100000:
            raise ArithmeticError("Unexpected step count")
    return z,count,biggest_projection


def verify(guard=lambda: None):
    from time import perf_counter
    start = perf_counter()
    theta = 2*np.pi*np.arange(96)/96
    ellipse = np.cos(theta)*1.35+1j*np.sin(theta)*.75
    speed,n,curv,_ = contour_geometry(ellipse)
    single,dbl = layer_operators(ellipse,speed,n,curv)
    p = (ellipse**2).real
    q = solve(single,dbl@p,check_finite=False)
    exact = 2*(ellipse*n).real
    err = np.max(np.abs(q-exact))/np.max(abs(exact))
    # An exterior analytic function vanishing at infinity gives a second,
    # noncircular Dirichlet-to-Neumann control.
    exterior_p = (1/ellipse**2).real
    exterior_q = solve(single,(np.eye(len(p))-dbl)@exterior_p,check_finite=False)
    exact_outer = (2*n/ellipse**3).real
    outer_error = np.max(abs(exterior_q-exact_outer))/np.max(abs(exact_outer))
    if max(err,outer_error)>.005:
        raise ArithmeticError(("noncircular harmonic-pressure control",err,outer_error))
    cases = []
    for law in ("local_limit","interior","exterior"):
        for radius,m in ((.7,2),(1.1,2),(.7,3)):
            z=radius*(1+.003*np.cos(m*theta))*np.exp(1j*theta)
            z=start_curve(z,radius*.061)
            power = 2 if law=="local_limit" else 3
            eigen = (m*m-1)*(1 if law=="local_limit" else m)
            coeff = radius**power/eigen
            def amp(points):
                zz = points-_centroid(points)
                phi = np.unwrap(np.angle(zz))
                order = np.argsort(phi)
                grid = np.linspace(0,2*np.pi,2048,endpoint=False)
                radial = np.interp(grid,phi[order],abs(zz)[order],period=2*np.pi)
                return 2*abs(np.mean(radial*np.exp(-1j*m*grid)))
            original = amp(z)
            out,_,_ = advance(z,0,.48,coeff,law,lambda _:0.,.012,guard)
            ratio = amp(out)/original
            if abs(ratio-np.exp(-.48))>.022:
                raise ArithmeticError((law,"circle mode",radius,m,ratio))
            cases.append([law,radius,m,float(ratio)])
        z=np.exp(1j*theta)
        out,_,_=advance(z,0,15.,.00005,law,lambda t:.5*t/15,2.,guard)
        if abs(_signed_area(out)-_signed_area(z)-.5)>1e-9 or np.ptp(abs(out-_centroid(out)))>.0003:
            raise ArithmeticError("Uniformly supplied circle failed")
    return {"ellipse_harmonic_relative_Linf":float(err),"exterior_harmonic_relative_Linf":float(outer_error),
            "mode_checks_law_radius_m_ratio":cases,"exact_ratio":float(np.exp(-.48)),
            "elapsed_seconds":perf_counter()-start}
