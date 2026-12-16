#!/usr/bin/env python3
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
extract_trajectories.py -- random straight-line lightcurves through a map made
by icarus_map.py, optionally after smoothing it with the disc of the star.

What it does, step by step:
  1. Loads the map and the unit conversions saved with it.
  2. If SOURCE_RADIUS_RSUN is set, smooths the map with a uniform disc of that
     radius (finite source). Each pixel of the disc kernel holds the fraction
     of its area inside the disc, so the kernel sums to 1. With None, the map
     is used as it is (for instance a map whose pixels already have the size
     of the star).
  3. Draws N_PATHS straight paths: angle alpha uniform in [0, 2 pi), impact
     parameter b (distance from the map centre) uniform in [0, L/(2 sqrt 2)],
     with L the side of the map. Every path has the same length L/sqrt 2 and is
     centred on its point of closest approach, so it always ends inside the
     circle inscribed in the map.
  4. Reads the magnification along each path by linear interpolation between
     pixel centres, SAMPLES_PER_PIXEL points per pixel.
  5. Saves the lightcurves as a function of the distance along the path (muas)
     and plots a few of them. The effective velocity is applied later
     (t = s * km_per_muas / v), since it is a free parameter.

How to run:
    python extract_trajectories.py
Output: <map name>_trajectories_<R or point>.npz next to the map, and a figure
of the first N_PLOT lightcurves (PNG + PDF).
Exit code: 0 OK, 1 warnings only, 2 the map cannot be used.

Latest update: 15/12/2026
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import convolve


# ==================================================================================
# ==================================================================================
#  USER SETTINGS -- the only block to edit. It says which map to use, the size
#  of the star, how many paths to draw and what to plot.
# ==================================================================================
# ==================================================================================

# ---- 1. Map ----
MAP_FILE = "runs/seed43/map.npz"   # a map made by icarus_map.py

# ---- 2. The star ----
SOURCE_RADIUS_RSUN = 100.0  # stellar radius in solar radii; None to use the map without smoothing
RSUN_KM = 6.957e5           # one solar radius, in km
SUBSAMPLE = 11              # sub-pixel points per pixel side when building the disc kernel

# ---- 3. Paths ----
N_PATHS = 1000              # number of lightcurves
SEED = 42                   # random seed for the angles and impact parameters
SAMPLES_PER_PIXEL = 2       # points along each path per pixel crossed

# ---- 4. Figure ----
N_PLOT = 10                 # lightcurves shown in the figure (in two columns)
MU_RANGE = (1.0e2, 3.0e4)   # range of the magnification axis
LABEL_SIZE = 16             # axis labels
TICK_SIZE = 14              # tick labels
TITLE_SIZE = 14             # panel titles
COLOUR = "#0f7f7a"          # teal

# ==================================================================================
#  END OF USER SETTINGS -- everything below is internal code.
# ==================================================================================


# region 1) Map and finite source
# load_map() reads the magnification, the pixel edges and the unit conversions
# saved by icarus_map.py. disc_kernel() builds the uniform disc on the pixel
# grid (same kernel as compare_resolution.py). smooth() convolves the map with it;
# outside the map it repeats the edge pixels, which biases only a strip about
# one stellar radius wide along the edges.
# region code

def load_map(path):
    d = np.load(path)
    return d["mag_scaled"], d["bins_x"], d["bins_y"], float(d["code_to_muas"]), float(d["km_per_muas"])


def disc_kernel(radius, dx, dy):
    nx = int(np.ceil(radius / dx))
    ny = int(np.ceil(radius / dy))
    offsets = (np.arange(SUBSAMPLE) + 0.5) / SUBSAMPLE - 0.5      # sub-pixel positions
    xs = (np.arange(-nx, nx + 1)[:, None] + offsets[None, :]).ravel() * dx
    ys = (np.arange(-ny, ny + 1)[:, None] + offsets[None, :]).ravel() * dy
    inside = (xs[:, None] ** 2 + ys[None, :] ** 2) <= radius ** 2
    kernel = inside.reshape(2 * nx + 1, SUBSAMPLE, 2 * ny + 1, SUBSAMPLE).sum(axis=(1, 3))
    return kernel / kernel.sum()


def smooth(mu, bins_x, bins_y, code_to_muas, km_per_muas):
    radius = SOURCE_RADIUS_RSUN * RSUN_KM / km_per_muas / code_to_muas     # code units
    dx, dy = bins_x[1] - bins_x[0], bins_y[1] - bins_y[0]
    print(f"R_star = {SOURCE_RADIUS_RSUN:g} Rsun -> radius {radius:.3e} code units "
          f"= {radius / dx:.2f} pixels")
    return convolve(mu, disc_kernel(radius, dx, dy), mode="nearest"), radius / dx

# endregion
# endregion


# region 2) Paths
# sample_paths() draws the angle and impact parameter of every path and returns
# its starting point, direction and length (all in code units).
# read_paths() reads the map along the paths, in blocks of paths to save memory.
# region code

def sample_paths(bins_x, bins_y, rng):
    cx, cy = 0.5 * (bins_x[0] + bins_x[-1]), 0.5 * (bins_y[0] + bins_y[-1])
    side = min(bins_x[-1] - bins_x[0], bins_y[-1] - bins_y[0])
    b_max = side / (2 * np.sqrt(2))
    length = side / np.sqrt(2)

    alpha = rng.uniform(0, 2 * np.pi, N_PATHS)
    b = rng.uniform(0, b_max, N_PATHS)
    x_close = cx - b * np.sin(alpha)                  # point of closest approach to the centre
    y_close = cy + b * np.cos(alpha)
    x0 = x_close - 0.5 * length * np.cos(alpha)       # start of the path
    y0 = y_close - 0.5 * length * np.sin(alpha)
    return x0, y0, alpha, b, length


def read_paths(mu, bins_x, bins_y, x0, y0, alpha, s, block=100):
    xc = 0.5 * (bins_x[:-1] + bins_x[1:])
    yc = 0.5 * (bins_y[:-1] + bins_y[1:])
    interp = RegularGridInterpolator((xc, yc), mu, method="linear",
                                     bounds_error=False, fill_value=np.nan)
    mags = np.empty((len(x0), len(s)), dtype=np.float32)
    for i in range(0, len(x0), block):
        sl = slice(i, i + block)
        xs = x0[sl, None] + s[None, :] * np.cos(alpha[sl, None])
        ys = y0[sl, None] + s[None, :] * np.sin(alpha[sl, None])
        mags[sl] = interp(np.column_stack((xs.ravel(), ys.ravel()))).reshape(xs.shape)
    return mags

# endregion
# endregion


# region 3) Figure
# set_paper_style() sets LaTeX fonts (Computer Modern if LaTeX is missing),
# inward ticks on all four sides, a light grid and the font sizes above.
# plot_examples() draws the first N_PLOT lightcurves and saves PNG (300 dpi) + PDF.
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
        "axes.grid": True, "grid.alpha": 0.25,
        "axes.labelsize": LABEL_SIZE, "axes.titlesize": TITLE_SIZE,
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


def plot_examples(s_muas, mags, alpha, b_muas, path):
    set_paper_style()
    n = min(N_PLOT, len(mags))
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, 2.6 * rows), sharex=True, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.set_visible(False)
            continue
        ax.plot(s_muas, mags[i], color=COLOUR, lw=1.2)
        ax.set_yscale("log")
        ax.set_ylim(*MU_RANGE)
        ax.set_title(rf"$\alpha = {np.degrees(alpha[i]):.0f}^\circ$, $b = {b_muas[i]:.2f}\,\mu$as")
        if i % 2 == 0:
            ax.set_ylabel(r"$\mu$")
    for ax in axes[-1]:
        ax.set_xlabel(r"$s$ ($\mu$as)")
    fig.tight_layout()
    fig.savefig(f"{path}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    plt.close(fig)

# endregion
# endregion


def main():
    status = 0

    # Step 1: load the map; stop if it has no unit conversions (maps made before icarus_map.py).
    try:
        mu, bins_x, bins_y, code_to_muas, km_per_muas = load_map(MAP_FILE)
    except KeyError as err:
        print(f"ERROR: {MAP_FILE} has no {err}; make the map with icarus_map.py.")
        return 2
    dx = bins_x[1] - bins_x[0]

    # Step 2: finite source (optional). Warn if the disc is not resolved by the pixels.
    if SOURCE_RADIUS_RSUN is not None:
        mu, radius_pix = smooth(mu, bins_x, bins_y, code_to_muas, km_per_muas)
        if radius_pix < 1.0:
            print("WARNING: the stellar radius is smaller than one pixel; the smoothing is only approximate.")
            status = 1
        tag = f"R{SOURCE_RADIUS_RSUN:g}"
    else:
        tag = "point"

    # Step 3: the paths, all of the same length.
    rng = np.random.default_rng(SEED)
    x0, y0, alpha, b, length = sample_paths(bins_x, bins_y, rng)
    n_points = int(length / dx * SAMPLES_PER_PIXEL) + 1
    s = np.linspace(0.0, length, n_points)

    # Step 4: read the map along them. NaN would mean a path left the map (it should not).
    mags = read_paths(mu, bins_x, bins_y, x0, y0, alpha, s)
    if np.isnan(mags).any():
        print("WARNING: some points fall outside the map (NaN in the lightcurves).")
        status = 1

    # Step 5: save, in muas, and plot a few lightcurves.
    out = os.path.splitext(MAP_FILE)[0] + f"_trajectories_{tag}"
    s_muas, b_muas = s * code_to_muas, b * code_to_muas
    np.savez_compressed(
        out + ".npz",
        s_muas=s_muas, mags=mags, angle_rad=alpha, b_muas=b_muas,
        x0_code=x0, y0_code=y0, length_muas=length * code_to_muas,
        km_per_muas=km_per_muas, code_to_muas=code_to_muas,
        source_radius_rsun=np.nan if SOURCE_RADIUS_RSUN is None else SOURCE_RADIUS_RSUN,
        seed=SEED, map_file=MAP_FILE,
    )
    years = length * code_to_muas * km_per_muas / 3.156e7      # path length / (1 km/s), in years
    print(f"saved {out}.npz: {N_PATHS} lightcurves of {length * code_to_muas:.3f} muas, "
          f"{n_points} points each ({mags.nbytes / 1e6:.0f} MB)")
    print(f"one path lasts {years / 1000:.1f} yr at 1000 km/s and {years / 2000:.1f} yr at 2000 km/s")
    plot_examples(s_muas, mags, alpha, b_muas, out)
    print(f"figure -> {out}.png / .pdf")
    return status


# ==================================================================================
#  Run the script
# ==================================================================================
if __name__ == "__main__":
    sys.exit(main())
