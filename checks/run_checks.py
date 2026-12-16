#!/usr/bin/env python3
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
run_checks.py -- quick checks of the code in icarus_map.py and ipm_numba.py
against results we know independently. Takes about a minute.

What it does, step by step:
  1. Rectangle: the closed-form deflection of the uniform rectangle against a
     direct numerical integral of point-mass deflections over the rectangle.
  2. Macro model alone: with no microlenses the map must be flat and equal to
     mu_macro = 1 / ((1 - kappa - gamma)(1 - kappa + gamma)) in every pixel.
  3. One point lens: the map against the analytic point-source magnification
     (u^2 + 2) / (u sqrt(u^2 + 4)), averaged over each pixel.
  4. Star field: the inverse polygon mapping against plain inverse ray
     shooting (random rays counted in each pixel), with Poisson errors.
  5. Folded cells: the numba IPM against a version that does every cell with
     shapely, on a field close to the critical curve with many folded cells.

The checks only call the functions of the two modules on small test cases;
they do not change them.

How to run (from the folder that contains icarus_map.py):
    python checks/run_checks.py
Exit code: 0 all checks pass, 2 at least one fails.

Latest update: 16/12/2026
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import icarus_map as im
from ipm_numba import run_ipm


# ==================================================================================
# ==================================================================================
#  USER SETTINGS -- the only block to edit. It sets how strict each check is.
# ==================================================================================
# ==================================================================================

# ---- 1. Tolerances ----
TOL_RECT = 2e-3            # relative error allowed for the rectangle (limited by the numerical integral)
TOL_MACRO = 1e-9           # relative error allowed for the flat macro map
TOL_POINT = 1e-2           # relative error allowed in 99% of the pixels for the point lens
TOL_Z_MEDIAN = 0.3         # IPM vs ray shooting: |median| of (IPM - IRS) / Poisson error
TOL_Z_STD = 1.5            # ... and its standard deviation (1 for pure Poisson noise)
TOL_SHAPELY = 1e-9         # numba vs shapely IPM, largest relative difference per pixel

# ---- 2. Random seed for the test lenses ----
SEED = 7

# ==================================================================================
#  END OF USER SETTINGS -- everything below is internal code.
# ==================================================================================


# region 1) Test cases
# edges() gives the corners of a ray grid. make_map() shoots rays with
# icarus_map.shoot_rays() for a given kappa, gamma and lenses, and maps them with
# run_ipm(); the module settings are changed only in memory, for this run. With
# compensate=False the negative rectangle is left out (kappa_star = 0).
# shapely_ipm() is the IPM of the original ICARUS.py, where every cell goes
# through shapely (slow, used only on a small grid).
# region code

def edges(x_half, y_half, per_unit):
    nx, ny = int(2 * x_half * per_unit), int(2 * y_half * per_unit)
    return np.linspace(-x_half, x_half, nx + 1), np.linspace(-y_half, y_half, ny + 1)


def make_map(kappa, gamma, masses, lx, ly, rect, x_e, y_e, bins, compensate=True):
    im.KAPPA, im.GAMMA = kappa, gamma
    kappa_star = 0.0
    if compensate and len(masses):
        kappa_star = np.pi * masses.sum() / ((rect[1] - rect[0]) * (rect[3] - rect[2]))
    beta_x, beta_y = im.shoot_rays(x_e, y_e, masses, lx, ly, kappa_star, rect)
    density = (len(x_e) - 1) * (len(y_e) - 1) / ((x_e[-1] - x_e[0]) * (y_e[-1] - y_e[0]))
    return run_ipm(beta_x, beta_y, bins, bins, density), beta_x, beta_y, kappa_star


def shapely_ipm(beta_x, beta_y, bins, density):
    from shapely.geometry import Polygon, box
    n = len(bins) - 1
    d = bins[1] - bins[0]
    hist = np.zeros((n, n))
    for j in range(beta_x.shape[0] - 1):
        for i in range(beta_x.shape[1] - 1):
            p = [(beta_x[j, i], beta_y[j, i]), (beta_x[j, i + 1], beta_y[j, i + 1]),
                 (beta_x[j + 1, i + 1], beta_y[j + 1, i + 1]), (beta_x[j + 1, i], beta_y[j + 1, i])]
            xs, ys = [q[0] for q in p], [q[1] for q in p]
            if max(xs) < bins[0] or min(xs) > bins[-1] or max(ys) < bins[0] or min(ys) > bins[-1]:
                continue
            poly = Polygon(p)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.area == 0:
                continue
            b = poly.bounds
            for sj in range(max(0, int((b[1] - bins[0]) / d)), min(n - 1, int((b[3] - bins[0]) / d)) + 1):
                for si in range(max(0, int((b[0] - bins[0]) / d)), min(n - 1, int((b[2] - bins[0]) / d)) + 1):
                    pix = box(bins[si], bins[sj], bins[si + 1], bins[sj + 1])
                    if poly.intersects(pix):
                        hist[sj, si] += poly.intersection(pix).area / poly.area
    return hist.T / (density * (d * d))

# endregion
# endregion


# region 2) Checks
# Each check prints one line, PASS or FAIL, with the number it tested, and
# returns True if it passes.
# region code

def check_rectangle():
    rect, kappa = (-50.0, 50.0, -4.0, 4.0), 0.01
    h = 0.05
    xs = np.arange(rect[0] + h / 2, rect[1], h)
    ys = np.arange(rect[2] + h / 2, rect[3], h)
    X, Y = np.meshgrid(xs, ys)
    worst = 0.0
    for px, py in [(10.0, 1.0), (49.0, -3.9), (-20.0, 6.0)]:            # inside, near a corner, outside
        dx, dy = px - X, py - Y
        r2 = dx * dx + dy * dy
        numeric = np.array([np.sum(dx / r2), np.sum(dy / r2)]) * kappa / np.pi * h * h
        closed = np.array(im.rect_deflection(np.array(px), np.array(py), kappa, *rect))
        worst = max(worst, np.abs(closed - numeric).max() / np.abs(numeric).max())
    return report("rectangle deflection", worst < TOL_RECT, f"max relative error {worst:.1e}")


def check_macro_only():
    x_e, y_e = edges(3.0, 1.5, 40)
    bins = np.linspace(-0.5, 0.5, 51)
    none = np.zeros(0)
    mu, *_ = make_map(0.5, 0.2, none, none, none, (0.0, 1.0, 0.0, 1.0), x_e, y_e, bins)
    want = 1.0 / (0.3 * 0.7)
    err = np.abs(mu / want - 1).max()
    return report("macro model alone", err < TOL_MACRO, f"mu in [{mu.min():.6f}, {mu.max():.6f}], expected {want:.6f}")


def check_point_lens():
    x_e, y_e = edges(4.0, 4.0, 50)
    bins = np.linspace(-1.0, 1.0, 41)
    m, lx, ly = np.array([1.0]), np.array([0.0123]), np.array([0.0071])     # off-centre, so no pixel sits on the lens
    mu, *_ = make_map(0.0, 0.0, m, lx, ly, (0.0, 1.0, 0.0, 1.0), x_e, y_e, bins, compensate=False)

    # The analytic magnification averaged over 10 x 10 points in each pixel, compared
    # away from the lens (u > 0.25), where it changes slowly across a pixel.
    d = bins[1] - bins[0]
    sub = (np.arange(10) + 0.5) / 10 * d
    px = (bins[:-1, None] + sub[None, :]).ravel()
    u = np.hypot(px[:, None] - lx[0], px[None, :] - ly[0])
    analytic = ((u * u + 2) / (u * np.sqrt(u * u + 4))).reshape(40, 10, 40, 10).mean(axis=(1, 3))
    centres = 0.5 * (bins[:-1] + bins[1:])
    far = np.hypot(centres[:, None] - lx[0], centres[None, :] - ly[0]) > 0.25
    rel = np.abs(mu[far] / analytic[far] - 1)
    return report("one point lens", np.percentile(rel, 99) < TOL_POINT,
                  f"median relative error {np.median(rel):.1e}, 99% below {np.percentile(rel, 99):.1e}")


def check_ray_shooting(rng):
    kappa, gamma = 0.45, 0.25
    rect = (-16.0, 16.0, -10.0, 10.0)
    n = 60
    m = np.full(n, 0.3)
    lx, ly = rng.uniform(rect[0], rect[1], n), rng.uniform(rect[2], rect[3], n)
    x_e, y_e = edges(12.0, 6.0, 20)
    bins = np.linspace(-1.2, 1.2, 21)
    mu, _, _, kappa_star = make_map(kappa, gamma, m, lx, ly, rect, x_e, y_e, bins)

    # Inverse ray shooting: the same lens equation at random points, counted per pixel.
    from lenstronomy.LensModel.lens_model import LensModel
    lens = LensModel(["POINT_MASS"] * n)
    kw = [{"theta_E": np.sqrt(mi), "center_x": a, "center_y": b} for mi, a, b in zip(m, lx, ly)]
    counts = np.zeros((20, 20))
    n_rays, area = 0, 24.0 * 12.0
    for _ in range(10):
        x, y = rng.uniform(-12, 12, 400_000), rng.uniform(-6, 6, 400_000)
        bx, by = lens.ray_shooting(x, y, kw)
        sx, sy = im.rect_deflection(x, y, kappa_star, *rect)
        bx, by = bx + sx - (kappa + gamma) * x, by + sy - (kappa - gamma) * y
        counts += np.histogram2d(bx, by, bins=[bins, bins])[0]
        n_rays += x.size
    rays_per_area = n_rays / area
    pix = (bins[1] - bins[0]) ** 2
    mu_irs = counts / (rays_per_area * pix)
    z = (mu - mu_irs) / (np.sqrt(np.maximum(counts, 1)) / (rays_per_area * pix))
    ok = abs(np.median(z)) < TOL_Z_MEDIAN and np.std(z) < TOL_Z_STD
    return report("IPM vs ray shooting", ok, f"(IPM - IRS) / Poisson error: median {np.median(z):+.2f}, "
                  f"std {np.std(z):.2f}; mean mu {mu.mean():.3f} vs {mu_irs.mean():.3f}")


def check_shapely(rng):
    kappa, gamma = 0.80, 0.18                                     # 1 - kappa - gamma = 0.02: near critical
    rect = (-30.0, 30.0, -5.0, 5.0)
    n = 12
    m = rng.uniform(0.1, 1.0, n)
    lx, ly = rng.uniform(rect[0], rect[1], n), rng.uniform(rect[2], rect[3], n)
    x_e, y_e = edges(20.0, 2.0, 10)
    bins = np.linspace(-0.4, 0.4, 41)
    mu, beta_x, beta_y, _ = make_map(kappa, gamma, m, lx, ly, rect, x_e, y_e, bins)
    density = (len(x_e) - 1) * (len(y_e) - 1) / (40.0 * 4.0)
    reference = shapely_ipm(beta_x, beta_y, bins, density)
    err = np.abs(mu - reference).max() / reference.max()
    return report("numba IPM vs shapely", err < TOL_SHAPELY, f"largest difference {err:.1e} of the maximum")


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok

# endregion
# endregion


def main():
    start = time.time()
    rng = np.random.default_rng(SEED)

    # Steps 1-5: every check runs even if an earlier one fails, so all results are shown.
    results = [check_rectangle(), check_macro_only(), check_point_lens(),
               check_ray_shooting(rng), check_shapely(rng)]

    print(f"{sum(results)} of {len(results)} checks pass ({time.time() - start:.0f} s)")
    return 0 if all(results) else 2


# ==================================================================================
#  Run the script
# ==================================================================================
if __name__ == "__main__":
    sys.exit(main())
