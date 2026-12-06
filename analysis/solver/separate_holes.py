"""Perimeter-growth regression for the separately observed holes."""
import numpy as np
FRAME_SECONDS = 26.2


def regression(rows, key="mean_P_um", local=False, weighting="duration", nboot=0):
    per = np.array([q[key] for q in rows])
    dt = np.array([q["frames"]*FRAME_SECONDS for q in rows])
    area = np.array([q["delta_area_um2"] for q in rows])
    x = 2*np.pi/per
    y = area/(dt*per)
    group = np.array([q["window"]*4+q["quadrant"] if local else q["window"] for q in rows])
    base = (dt/(15*FRAME_SECONDS))**2 if weighting=="duration" else np.ones(len(x))
    block = np.array([q["tile"] for q in rows])
    def solve(w, details=False):
        def centered(v):
            n = np.bincount(group,weights=w,minlength=max(group)+1)
            avg = np.bincount(group,weights=w*v,minlength=len(n)) / np.maximum(n,1e-30)
            return v-avg[group]
        xx, yy = centered(x), centered(y)
        B = -np.sum(w*xx*yy)/np.sum(w*xx*xx)
        if not details:
            return float(B)
        residual = yy+B*xx
        unique = sorted(set(group))
        u = [float(np.average((y+B*x)[group==k],weights=w[group==k])) for k in unique]
        return {"B_um2_s":float(B),"bulk_drive_nm_min":[v*60000 for v in u], "by_group":list(map(int,unique)),
                "n":len(x),"tiles":len(set(block)),
                "median_abs_equivalent_displacement_fit_nm":float(np.median(abs(residual*dt))*1000),
                "median_abs_equivalent_displacement_to_constant_speed_nm":float(np.median(abs(yy*dt))*1000)}
    results = solve(base,True)
    if nboot:
        rng = np.random.default_rng(71496)
        tiles = np.unique(block)
        vals = []
        for it in range(nboot):
            multiplicity = np.bincount(rng.choice(tiles,len(tiles)),minlength=16)
            vals.append(solve(base*multiplicity[block]))
        results["within_field_spatial_tile_95pct_um2_s"] = np.percentile(vals,[2.5,97.5]).tolist()
    return results
