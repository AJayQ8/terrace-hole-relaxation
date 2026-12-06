/* Double-precision local implementation of the two-stage curvature update.
 * Each layer has insulating spatial boundaries. A single multiplier supplies
 * the prescribed total terrace area across all layers. Using two layers
 * therefore removes diffuse interaction before the selected contact criterion.
 */
#include <math.h>
#include <stddef.h>

static double area(const double *p, size_t n) {
    double answer = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double u = p[i];
        answer += u * u * (3.0 - 2.0 * u);
    }
    return answer;
}

static int rates(const double *p, double *out, double *h, int layers, int ny,
                 int nx, double inv_dy2, double inv_dx2, double inv_eps2,
                 double mobility, double supplied) {
    size_t plane = (size_t)ny * nx, total = plane * layers;
    double moment = 0.0, norm = 0.0;
    for (int layer = 0; layer < layers; ++layer) {
        size_t base = (size_t)layer * plane;
        for (int y = 0; y < ny; ++y) {
            size_t row = base + (size_t)y * nx;
            for (int x = 0; x < nx; ++x) {
                size_t i = row + x;
                double u = p[i];
                double down = y+1 < ny ? p[i+nx] - u : 0.0;
                double up = y > 0 ? u - p[i-nx] : 0.0;
                double right = x+1 < nx ? p[i+1] - u : 0.0;
                double left = x > 0 ? u - p[i-1] : 0.0;
                double lap = (down-up) * inv_dy2 + (right-left) * inv_dx2;
                double w = 6.0 * u * (1.0-u);
                double raw = mobility * (lap - u*(1.0-u)*(1.0-2.0*u)*inv_eps2);
                h[i] = w;
                out[i] = raw;
                moment += w * raw;
                norm += w * w;
            }
        }
    }
    if (!(norm > 1e-15)) return 1;
    double multiplier = (supplied - moment)/norm;
    for (size_t i = 0; i < total; ++i) out[i] += h[i] * multiplier;
    return 0;
}

int curvature_steps(double *p, double *scratch, int layers, int ny, int nx,
                    double dy, double dx, double eps, double mobility,
                    double dt, double target_initial, double supplied,
                    int first, int count, double *last_error) {
    size_t n = (size_t)layers * ny * nx;
    double *trial = scratch, *first_rate = scratch+n;
    double *second_rate = scratch+2*n, *h = scratch+3*n;
    double inv_dy2 = 1.0/(dy*dy), inv_dx2 = 1.0/(dx*dx);
    double inv_eps2 = 1.0/(eps*eps);
    for (int s=first; s<first+count; ++s) {
        if (rates(p,first_rate,h,layers,ny,nx,inv_dy2,inv_dx2,inv_eps2,mobility,supplied)) return 1;
        for (size_t i=0; i<n; ++i) trial[i] = p[i] + dt*first_rate[i];
        if (rates(trial,second_rate,h,layers,ny,nx,inv_dy2,inv_dx2,inv_eps2,mobility,supplied)) return 2;
        for (size_t i=0; i<n; ++i) p[i] += .5*dt*(first_rate[i]+second_rate[i]);
        double target = target_initial + supplied*dt*(s+1);
        for (int projection=0; projection<4; ++projection) {
            double residue = target-area(p,n);
            if (fabs(residue) <= fmax(target,1.)*2e-14) break;
            double norm = 0.;
            for (size_t i=0; i<n; ++i) {
                h[i]=6.*p[i]*(1.-p[i]);
                norm+=h[i]*h[i];
            }
            if (!(norm > 1e-15)) return 3;
            for (size_t i=0; i<n; ++i) p[i] += (residue/norm)*h[i];
        }
    }
    double target_end = target_initial + supplied*dt*(first+count);
    *last_error = (area(p,n)-target_end)*dx*dy;
    return isfinite(*last_error) ? 0 : 4;
}

