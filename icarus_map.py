#!/usr/bin/env python3
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
icarus_map.py -- microlensing magnification map of a star near the critical
curve of a galaxy cluster (Icarus, behind MACS J1149).

What it does, step by step:
  1. Places the microlenses (stars and stellar remnants of the intracluster
     light) at random in a rectangle around the ray grid, with masses drawn
     from a Kroupa IMF plus a remnant recipe, up to a convergence KAPPA_STAR.
  2. Shoots a regular grid of rays through the lens equation
         beta = theta - alpha_macro - sum_i alpha_i + alpha_rect,
     where alpha_macro comes from a constant convergence and shear, alpha_i
     are the point masses (lenstronomy POINT_MASS) and alpha_rect removes the
     mean mass of the microlenses with a uniform rectangle of convergence
     -kappa_star (closed form, Weisenbach 2025, arXiv:2506.02114, Eq. B8).
  3. Maps the grid cells onto the source-plane pixels with the inverse polygon
     mapping of ipm_numba.py, which gives the magnification of each pixel.
  4. Saves the map, the list of microlenses and a figure of the map.

Angles are in code units, the Einstein radius of 1 Msun; the conversion to
microarcseconds and to km in the source plane follows from the redshifts and
the cosmology of USER SETTINGS. The ray grid needs about 5.5 GB of memory with
the default settings.

How to run:
    python icarus_map.py
Output (in OUT_DIR): map.npz, lenses.csv, map.png and map.pdf.
Exit code: 0 OK, 1 warnings only.

Latest update: 14/12/2026
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import shutil
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import astropy.units as u
from astropy.constants import G, c, M_sun
from astropy.cosmology import FlatLambdaCDM
from lenstronomy.LensModel.lens_model import LensModel

from ipm_numba import run_ipm


# ==================================================================================
# ==================================================================================
#  USER SETTINGS -- the only block to edit. It sets the random seed, the lens
#  model, the microlenses, the ray grid, the map and the figure.
# ==================================================================================
# ==================================================================================

# ---- 1. Run ----
SEED = 43                  # random seed for the positions and masses of the microlenses
OUT_DIR = "runs/seed43"    # folder for the output files (created if missing)

# ---- 2. Macro lens model at the position of the star ----
KAPPA = 0.826              # total convergence (microlenses included)
GAMMA = 0.169              # shear, along the x axis

# ---- 3. Microlenses ----
KAPPA_STAR = 0.01          # convergence in microlenses
EQUAL_MASS = None          # None: masses from the IMF + remnants; a number: every lens has this mass (Msun)
BUFFER_X = 200.0           # the microlenses fill the ray grid plus this margin in x (code units)
BUFFER_Y = 3.0             # ... and this margin in y

# ---- 4. Ray grid in the image plane ----
X_HALF = 300.0             # the grid covers -X_HALF < x < X_HALF (code units)
Y_HALF = 5.0               # ... and -Y_HALF < y < Y_HALF
RAYS_PER_UNIT = 240        # grid cells per code unit, along each axis (integer)
CHUNK_ROWS = 100           # rows shot at a time (only changes the memory used while shooting)

# ---- 5. Map in the source plane ----
BETA_HALF = 0.4            # the map covers -BETA_HALF < beta < BETA_HALF on both axes (code units)
N_PIXELS = 8000            # pixels per side (square pixels)

# ---- 6. Redshifts and cosmology (flat LambdaCDM) ----
Z_LENS = 0.544             # MACS J1149
Z_SOURCE = 1.49            # Icarus
H0 = 70.0                  # Hubble constant (km/s/Mpc)
OMEGA_M = 0.3              # matter density

# ---- 7. Figure ----
MU_MIN_PLOT = 1.0          # colour scale of the map, lower end
MU_MAX_PLOT = 2.0e4        # ... upper end
LABEL_SIZE = 16            # axis labels
TICK_SIZE = 14             # tick labels

# ==================================================================================
#  END OF USER SETTINGS -- everything below is internal code.
# ==================================================================================


# region 1) Units
# lensing_scales() gives the Einstein radius of 1 Msun (the code unit) in
# microarcseconds, and the length in the source plane (km) of 1 microarcsecond,
# from the redshifts and the cosmology.
# region code

def lensing_scales():
    cosmo = FlatLambdaCDM(H0=H0, Om0=OMEGA_M)
    d_l = cosmo.angular_diameter_distance(Z_LENS)
    d_s = cosmo.angular_diameter_distance(Z_SOURCE)
    # Flat universe: D_ls = (D_M(z_s) - D_M(z_l)) / (1 + z_s) (Hogg 1999, Eq. 19).
    d_ls = (cosmo.comoving_transverse_distance(Z_SOURCE)
            - cosmo.comoving_transverse_distance(Z_LENS)) / (1 + Z_SOURCE)
    theta_e = np.sqrt(4 * G * M_sun / c**2 * d_ls / (d_l * d_s)) * u.rad
    code_to_muas = theta_e.to(u.uas).value
    km_per_muas = (d_s * (1 * u.uas).to(u.rad).value).to(u.km).value
    return code_to_muas, km_per_muas

# endregion
# endregion


# region 2) Microlenses
# draw_power_law() draws masses from a power law between two limits.
# sample_masses() draws initial masses from a Kroupa IMF between 0.01 and
# 50 Msun (slopes -0.3, -1.3, -2.3, breaks at 0.08 and 0.5 Msun) and turns those
# above 1.1 Msun into remnants: white dwarfs after Cunningham et al. 2024
# (arXiv:2310.15410), neutron stars 0.4 sqrt(m) for 8-16 Msun and black holes
# m/4 above 16 Msun.
# draw_microlenses() sets the number of lenses from KAPPA_STAR and the mean mass,
# and draws their positions and masses. The calls to np.random keep the order
# of the original ICARUS.py, so a seed gives the same lenses as before.
# region code

def draw_power_law(n, alpha, m_min, m_max):
    x = np.random.uniform(0, 1, n)
    ap1 = alpha + 1
    return (x * (m_max**ap1 - m_min**ap1) + m_min**ap1)**(1.0 / ap1)


def sample_masses(n):
    m_min, m_break1, m_break2, m_max = 0.01, 0.08, 0.5, 50.0
    alpha0, alpha1, alpha2 = -0.3, -1.3, -2.3

    # Relative weight of each segment of the IMF (continuous at the breaks).
    integral = lambda m, alpha: m**(alpha + 1) / (alpha + 1)
    c0 = 1.0
    c1 = c0 * m_break1**(alpha0 - alpha1)
    c2 = c1 * m_break2**(alpha1 - alpha2)
    w0 = c0 * (integral(m_break1, alpha0) - integral(m_min, alpha0))
    w1 = c1 * (integral(m_break2, alpha1) - integral(m_break1, alpha1))
    w2 = c2 * (integral(m_max, alpha2) - integral(m_break2, alpha2))
    total = w0 + w1 + w2

    segment = np.random.choice([0, 1, 2], size=n, p=[w0 / total, w1 / total, w2 / total])
    initial = np.zeros(n)
    for k, (alpha, lo, hi) in enumerate([(alpha0, m_min, m_break1),
                                         (alpha1, m_break1, m_break2),
                                         (alpha2, m_break2, m_max)]):
        n_k = np.sum(segment == k)
        if n_k > 0:
            initial[segment == k] = draw_power_law(n_k, alpha, lo, hi)

    # Stars above 1.1 Msun are dead by now: replace them by their remnants.
    final = np.copy(initial)
    wd_lo = (initial > 1.1) & (initial <= 5.0)
    final[wd_lo] = 0.55 + 0.09 * (initial[wd_lo] - 1.0)
    wd_hi = (initial > 5.0) & (initial <= 8.0)
    final[wd_hi] = 0.91 + 0.16 * (initial[wd_hi] - 5.0)
    ns = (initial > 8.0) & (initial <= 16.0)
    final[ns] = 0.4 * np.sqrt(initial[ns])
    bh = initial > 16.0
    final[bh] = initial[bh] / 4.0
    return final


def draw_microlenses(rect):
    x1, x2, y1, y2 = rect
    area = (x2 - x1) * (y2 - y1)
    np.random.seed(SEED)

    mean_mass = EQUAL_MASS if EQUAL_MASS is not None else np.mean(sample_masses(100000))
    n = max(1, int(KAPPA_STAR * area / (np.pi * mean_mass)))
    x = np.random.uniform(x1, x2, n)
    y = np.random.uniform(y1, y2, n)
    masses = np.full(n, float(EQUAL_MASS)) if EQUAL_MASS is not None else sample_masses(n)
    return masses, x, y

# endregion
# endregion


# region 3) Ray shooting
# rect_deflection() is the deflection of a uniform rectangle of convergence
# kappa covering [x1, x2] x [y1, y2]: the point-mass deflection integrated
# over the rectangle, which has the closed form
#     G(u, v) = u arctan(v/u) + (v/2) ln(u^2 + v^2) - v
# evaluated at the four corners (Weisenbach 2025, Eq. B8, in real notation).
# shoot_rays() maps every corner of the ray grid to the source plane with the
# lens equation, CHUNK_ROWS rows at a time.
# region code

def rect_deflection(x, y, kappa, x1, x2, y1, y2):
    def G(a, b):
        r2 = a * a + b * b
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a == 0, 0.0, a * np.arctan(b / np.where(a == 0, 1, a)))
            l = np.where(r2 == 0, 0.0, 0.5 * b * np.log(np.where(r2 == 0, 1, r2)))
        return t + l - b
    ax = G(x - x1, y - y1) - G(x - x2, y - y1) - G(x - x1, y - y2) + G(x - x2, y - y2)
    ay = G(y - y1, x - x1) - G(y - y2, x - x1) - G(y - y1, x - x2) + G(y - y2, x - x2)
    return ax * kappa / np.pi, ay * kappa / np.pi


def shoot_rays(x_edges, y_edges, masses, lx, ly, kappa_star, rect):
    lens_model = LensModel(lens_model_list=["POINT_MASS"] * len(masses))
    kwargs = [{"theta_E": np.sqrt(m), "center_x": x0, "center_y": y0}
              for m, x0, y0 in zip(masses, lx, ly)]

    n_rows = len(y_edges)
    beta_x = np.zeros((n_rows, len(x_edges)))
    beta_y = np.zeros((n_rows, len(x_edges)))
    for i in range(0, n_rows, CHUNK_ROWS):
        j = min(i + CHUNK_ROWS, n_rows)
        xx, yy = np.meshgrid(x_edges, y_edges[i:j])
        xx, yy = xx.ravel(), yy.ravel()

        bx, by = lens_model.ray_shooting(xx, yy, kwargs)           # theta - sum of point masses
        sheet_x, sheet_y = rect_deflection(xx, yy, kappa_star, *rect)
        bx, by = bx + sheet_x, by + sheet_y                         # + the negative rectangle
        bx = bx - (KAPPA + GAMMA) * xx                              # - the macro model
        by = by - (KAPPA - GAMMA) * yy

        beta_x[i:j] = bx.reshape(j - i, len(x_edges))
        beta_y[i:j] = by.reshape(j - i, len(x_edges))
    return beta_x, beta_y

# endregion
# endregion


# region 4) Checks
# window_is_covered() checks that, for the macro model alone, the images of the
# whole map fall inside the ray grid. If they do not (for instance after
# moving KAPPA or GAMMA closer to the critical curve), part of the light is
# missed without any error.
# region code

def window_is_covered():
    lam_x = abs(1.0 - KAPPA - GAMMA)
    lam_y = abs(1.0 - KAPPA + GAMMA)
    return BETA_HALF / lam_x < X_HALF and BETA_HALF / lam_y < Y_HALF

# endregion
# endregion


# region 5) Output
# set_paper_style() sets LaTeX fonts (Computer Modern if LaTeX is missing),
# inward ticks on all four sides and the font sizes of USER SETTINGS.
# plot_map() draws the map in microarcseconds, square, on a log colour scale,
# and saves it as PNG (300 dpi) and PDF.
# region code

def set_paper_style():
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE,
    })
    if shutil.which("latex") is None:
        print("note: LaTeX not found, the figure uses Computer Modern without LaTeX")
        return
    plt.rcParams["text.usetex"] = True
    try:
        test = plt.figure()
        test.text(0.5, 0.5, r"$\mu$")
        test.canvas.draw()
        plt.close(test)
    except Exception as err:
        plt.close("all")
        plt.rcParams["text.usetex"] = False
        print(f"note: LaTeX could not render text ({type(err).__name__}), the figure uses Computer Modern without LaTeX")


def plot_map(mu, code_to_muas, path):
    set_paper_style()
    extent = np.array([-BETA_HALF, BETA_HALF, -BETA_HALF, BETA_HALF]) * code_to_muas
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(mu.T, origin="lower", extent=extent, aspect="equal", cmap="magma",
                   norm=LogNorm(vmin=MU_MIN_PLOT, vmax=MU_MAX_PLOT))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\mu$", fontsize=LABEL_SIZE)
    cbar.ax.tick_params(labelsize=TICK_SIZE)
    ax.set_xlabel(r"$\beta_x$ ($\mu$as)")
    ax.set_ylabel(r"$\beta_y$ ($\mu$as)")
    fig.tight_layout()
    fig.savefig(f"{path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    plt.close(fig)

# endregion
# endregion


def main():
    status = 0
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Step 1: units, and a warning if the ray grid is too small for the map.
    code_to_muas, km_per_muas = lensing_scales()
    mu_macro = 1.0 / ((1.0 - KAPPA - GAMMA) * (1.0 - KAPPA + GAMMA))
    print(f"1 code unit = {code_to_muas:.3f} muas;  1 muas = {km_per_muas:.3e} km in the source plane")
    print(f"macro model: kappa = {KAPPA}, gamma = {GAMMA} -> mu_macro = {mu_macro:.1f}")
    if not window_is_covered():
        print("WARNING: the images of the map fall outside the ray grid; enlarge X_HALF or Y_HALF.")
        status = 1

    # Step 2: the microlenses. The rectangle compensates their mean mass, with
    # the convergence actually drawn (it differs from KAPPA_STAR by a few %).
    rect = (-X_HALF - BUFFER_X, X_HALF + BUFFER_X, -Y_HALF - BUFFER_Y, Y_HALF + BUFFER_Y)
    masses, lx, ly = draw_microlenses(rect)
    area = (rect[1] - rect[0]) * (rect[3] - rect[2])
    kappa_star = np.pi * masses.sum() / area
    separation = np.sqrt(np.pi * masses.mean() / kappa_star)
    print(f"microlenses: N = {len(masses)}, total mass {masses.sum():.2f} Msun "
          f"(expected {KAPPA_STAR * area / np.pi:.2f}), mean {masses.mean():.4f}, "
          f"heaviest {masses.max():.2f} Msun")
    print(f"kappa_star drawn = {kappa_star:.5f}; mean separation between lenses "
          f"{separation:.1f} code units ({separation * code_to_muas:.1f} muas)")
    np.savetxt(os.path.join(OUT_DIR, "lenses.csv"), np.column_stack((masses, lx, ly)),
               delimiter=",", header="mass_Msun,x_code_units,y_code_units", comments="")

    # Step 3: shoot the rays through the corners of the grid cells.
    n_x, n_y = int(2 * X_HALF * RAYS_PER_UNIT), int(2 * Y_HALF * RAYS_PER_UNIT)
    x_edges = np.linspace(-X_HALF, X_HALF, n_x + 1)
    y_edges = np.linspace(-Y_HALF, Y_HALF, n_y + 1)
    t = time.time()
    beta_x, beta_y = shoot_rays(x_edges, y_edges, masses, lx, ly, kappa_star, rect)
    print(f"  ray shooting: {(time.time() - t) / 60:.2f} min ({n_x} x {n_y} cells)")

    # Step 4: inverse polygon mapping onto the source-plane pixels.
    bins_x = np.linspace(-BETA_HALF, BETA_HALF, N_PIXELS + 1)
    bins_y = np.linspace(-BETA_HALF, BETA_HALF, N_PIXELS + 1)
    ray_density = n_x * n_y / ((2 * X_HALF) * (2 * Y_HALF))
    mu = run_ipm(beta_x, beta_y, bins_x, bins_y, ray_density)
    del beta_x, beta_y

    # Step 5: the mean magnification of the map should be close to mu_macro.
    # It is not exact: the map is small and sees only a few microlenses.
    print(f"<mu> of the map = {mu.mean():.1f}  (ratio to mu_macro: {mu.mean() / mu_macro:.3f})")

    # Step 6: save the map and its figure.
    np.savez_compressed(
        os.path.join(OUT_DIR, "map.npz"),
        mag_scaled=mu, bins_x=bins_x, bins_y=bins_y,
        kappa=KAPPA, gamma=GAMMA, kappa_star=kappa_star, mu_macro=mu_macro,
        seed=SEED, n_lenses=len(masses), star_rect=np.array(rect),
        code_to_muas=code_to_muas, km_per_muas=km_per_muas,
    )
    plot_map(mu, code_to_muas, os.path.join(OUT_DIR, "map"))
    print(f"saved {OUT_DIR}/map.npz, lenses.csv, map.png, map.pdf "
          f"(total {(time.time() - start) / 60:.1f} min)")
    return status


# ==================================================================================
#  Run the script
# ==================================================================================
if __name__ == "__main__":
    sys.exit(main())
