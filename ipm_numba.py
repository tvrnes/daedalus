#!/usr/bin/env python3
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
ipm_numba.py -- inverse polygon mapping (IPM) of a ray grid onto the pixels of
the source plane, used by icarus_map.py.

What it does, step by step:
  1. Each cell of the image-plane ray grid has four corners; mapped to the
     source plane they form a quadrilateral.
  2. The quadrilateral is cut against every source pixel it touches
     (Sutherland-Hodgman clipping), and each pixel receives the fraction of
     the quadrilateral's area that falls inside it.
  3. Cells that fold onto themselves (on a critical curve the quadrilateral
     crosses itself) are left out of the fast loop and done afterwards with
     shapely: buffer(0) turns the crossed shape into a valid polygon and the
     whole weight of the cell is spread over that polygon.
  4. The magnification of a pixel is the image-plane area it receives divided
     by its own area: mu = (sum of fractions) / (ray density * pixel area).

The fast loop is compiled with numba. On a test lens it reproduces a version
that does every cell with shapely to ~1e-12 per pixel (checks/check_ipm.py).

How to use it:
    from ipm_numba import run_ipm
    mu = run_ipm(beta_x, beta_y, bins_x, bins_y, ray_density)
Needs numba and shapely (pip install numba shapely).

Latest update: 14/12/2026
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import time

import numpy as np
from numba import njit


# region 1) Geometry
# orient() is the z-component of the cross product (b - a) x (c - a): its sign
# says on which side of the line ab the point c lies.
# segments_touch() says whether two segments cross or touch; we use it to spot
# folded cells (opposite edges that cross). Borderline cases count as touching,
# so they go to shapely, which is always exact.
# clip() cuts a polygon with one pixel edge (Sutherland-Hodgman) and keeps the
# part on the pixel side. area() is the shoelace formula.
# region code

@njit(cache=True)
def orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


@njit(cache=True)
def segments_touch(ax, ay, bx, by, cx, cy, dx, dy):
    if max(ax, bx) < min(cx, dx) or max(cx, dx) < min(ax, bx):
        return False
    if max(ay, by) < min(cy, dy) or max(cy, dy) < min(ay, by):
        return False
    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    return (o1 * o2 <= 0.0) and (o3 * o4 <= 0.0)


@njit(cache=True)
def clip(px, py, n, axis, val, keep_ge, ox, oy):
    # Cut the polygon (px, py) with the line x = val (axis 0) or y = val (axis 1),
    # keeping the side >= val if keep_ge, else the side <= val. The result goes to (ox, oy).
    if n == 0:
        return 0
    m = 0
    sx = px[n - 1]
    sy = py[n - 1]
    sc = sx if axis == 0 else sy
    s_in = sc >= val if keep_ge else sc <= val
    for k in range(n):
        ex = px[k]
        ey = py[k]
        ec = ex if axis == 0 else ey
        e_in = ec >= val if keep_ge else ec <= val
        if e_in != s_in:                       # the edge crosses the line: add the crossing point
            t = (val - sc) / (ec - sc)
            ox[m] = sx + t * (ex - sx)
            oy[m] = sy + t * (ey - sy)
            m += 1
        if e_in:                               # the end point is on the kept side: keep it
            ox[m] = ex
            oy[m] = ey
            m += 1
        sx = ex
        sy = ey
        sc = ec
        s_in = e_in
    return m


@njit(cache=True)
def area(px, py, n):
    a = 0.0
    for k in range(n):
        k2 = k + 1 if k + 1 < n else 0
        a += px[k] * py[k2] - px[k2] * py[k]
    return 0.5 * abs(a)

# endregion
# endregion


# region 2) The IPM loop
# ipm_kernel() goes over every cell of the ray grid. Cells whose quadrilateral
# misses the map are skipped. Folded or non-finite cells are listed for
# shapely_cells(). The rest are clipped column by column and then row by row,
# so a long thin quadrilateral only visits the pixels it actually crosses.
# shapely_cells() does the listed cells with shapely (Polygon, buffer(0), box).
# run_ipm() calls both and turns the accumulated fractions into magnification.
# region code

@njit(cache=True)
def ipm_kernel(beta_x, beta_y, bins_x, bins_y, d_beta_x, d_beta_y,
               beta_x_min, beta_y_min, beta_x_max, beta_y_max,
               hist, bad_j, bad_i):
    ny, nx = beta_x.shape
    n_bins_y, n_bins_x = hist.shape
    n_bad = 0
    qx = np.empty(4)
    qy = np.empty(4)
    ax_ = np.empty(64)
    ay_ = np.empty(64)
    cx_ = np.empty(64)
    cy_ = np.empty(64)
    dx_ = np.empty(64)
    dy_ = np.empty(64)

    for j in range(ny - 1):
        for i in range(nx - 1):
            # The four corners of the cell, in order around it.
            x1 = beta_x[j, i]
            y1 = beta_y[j, i]
            x2 = beta_x[j, i + 1]
            y2 = beta_y[j, i + 1]
            x3 = beta_x[j + 1, i + 1]
            y3 = beta_y[j + 1, i + 1]
            x4 = beta_x[j + 1, i]
            y4 = beta_y[j + 1, i]

            # Skip the cell if its bounding box misses the map.
            bx_min = min(min(x1, x2), min(x3, x4))
            bx_max = max(max(x1, x2), max(x3, x4))
            by_min = min(min(y1, y2), min(y3, y4))
            by_max = max(max(y1, y2), max(y3, y4))
            if bx_max < beta_x_min or bx_min > beta_x_max \
                    or by_max < beta_y_min or by_min > beta_y_max:
                continue

            # Folded (opposite edges cross) or non-finite cells: list them for shapely.
            finite = (np.isfinite(x1) and np.isfinite(x2) and np.isfinite(x3)
                      and np.isfinite(x4) and np.isfinite(y1) and np.isfinite(y2)
                      and np.isfinite(y3) and np.isfinite(y4))
            if (not finite) \
                    or segments_touch(x1, y1, x2, y2, x3, y3, x4, y4) \
                    or segments_touch(x2, y2, x3, y3, x4, y4, x1, y1):
                if n_bad < bad_j.shape[0]:
                    bad_j[n_bad] = j
                    bad_i[n_bad] = i
                n_bad += 1
                continue

            qx[0] = x1
            qx[1] = x2
            qx[2] = x3
            qx[3] = x4
            qy[0] = y1
            qy[1] = y2
            qy[2] = y3
            qy[3] = y4
            cell_area = area(qx, qy, 4)
            if cell_area == 0.0:
                continue

            # Pixels covered by the bounding box (int() truncates towards zero).
            min_bx = max(0, int((bx_min - beta_x_min) / d_beta_x))
            max_bx = min(n_bins_x - 1, int((bx_max - beta_x_min) / d_beta_x))
            min_by = max(0, int((by_min - beta_y_min) / d_beta_y))
            max_by = min(n_bins_y - 1, int((by_max - beta_y_min) / d_beta_y))

            for si in range(min_bx, max_bx + 1):
                # The part of the quadrilateral inside column si.
                n = clip(qx, qy, 4, 0, bins_x[si], True, ax_, ay_)
                n = clip(ax_, ay_, n, 0, bins_x[si + 1], False, cx_, cy_)
                if n < 3:
                    continue

                # Rows that this piece can reach (one extra on each side for rounding).
                cymin = cy_[0]
                cymax = cy_[0]
                for k in range(1, n):
                    cymin = min(cymin, cy_[k])
                    cymax = max(cymax, cy_[k])
                sj0 = max(min_by, int(np.floor((cymin - beta_y_min) / d_beta_y)) - 1)
                sj1 = min(max_by, int(np.floor((cymax - beta_y_min) / d_beta_y)) + 1)

                for sj in range(sj0, sj1 + 1):
                    # The part inside pixel (si, sj): add its share of the cell.
                    n2 = clip(cx_, cy_, n, 1, bins_y[sj], True, ax_, ay_)
                    n2 = clip(ax_, ay_, n2, 1, bins_y[sj + 1], False, dx_, dy_)
                    if n2 >= 3:
                        hist[sj, si] += area(dx_, dy_, n2) / cell_area
    return n_bad


def shapely_cells(beta_x, beta_y, bad_j, bad_i, bins_x, bins_y, d_beta_x, d_beta_y,
                  beta_x_min, beta_y_min, hist):
    if len(bad_j) == 0:
        return
    from shapely.geometry import Polygon, box

    n_bins_y, n_bins_x = hist.shape
    for j, i in zip(bad_j, bad_i):
        p1, p2 = (beta_x[j, i], beta_y[j, i]), (beta_x[j, i + 1], beta_y[j, i + 1])
        p3, p4 = (beta_x[j + 1, i + 1], beta_y[j + 1, i + 1]), (beta_x[j + 1, i], beta_y[j + 1, i])

        poly = Polygon([p1, p2, p3, p4])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.area == 0:
            continue

        bounds = poly.bounds
        min_bx = max(0, int((bounds[0] - beta_x_min) / d_beta_x))
        max_bx = min(n_bins_x - 1, int((bounds[2] - beta_x_min) / d_beta_x))
        min_by = max(0, int((bounds[1] - beta_y_min) / d_beta_y))
        max_by = min(n_bins_y - 1, int((bounds[3] - beta_y_min) / d_beta_y))

        for sj in range(min_by, max_by + 1):
            for si in range(min_bx, max_bx + 1):
                pixel = box(bins_x[si], bins_y[sj], bins_x[si + 1], bins_y[sj + 1])
                if poly.intersects(pixel):
                    hist[sj, si] += poly.intersection(pixel).area / poly.area


def run_ipm(beta_x, beta_y, bins_x, bins_y, ray_density, max_bad=20_000_000):
    # beta_x, beta_y: source-plane positions of the ray-grid corners, shape (rows, columns).
    # bins_x, bins_y: pixel edges of the map. ray_density: grid cells per unit image-plane area.
    # Returns mu with shape (len(bins_x) - 1, len(bins_y) - 1).
    start = time.time()
    beta_x = np.ascontiguousarray(beta_x, dtype=np.float64)
    beta_y = np.ascontiguousarray(beta_y, dtype=np.float64)
    bins_x = np.ascontiguousarray(bins_x, dtype=np.float64)
    bins_y = np.ascontiguousarray(bins_y, dtype=np.float64)
    n_bins_x, n_bins_y = len(bins_x) - 1, len(bins_y) - 1
    d_beta_x = (bins_x[-1] - bins_x[0]) / n_bins_x
    d_beta_y = (bins_y[-1] - bins_y[0]) / n_bins_y

    hist = np.zeros((n_bins_y, n_bins_x))
    bad_j = np.empty(max_bad, dtype=np.int32)
    bad_i = np.empty(max_bad, dtype=np.int32)
    n_bad = ipm_kernel(beta_x, beta_y, bins_x, bins_y, d_beta_x, d_beta_y,
                       bins_x[0], bins_y[0], bins_x[-1], bins_y[-1], hist, bad_j, bad_i)
    if n_bad > max_bad:
        raise RuntimeError(f"{n_bad} folded cells, more than max_bad = {max_bad}; "
                           f"call run_ipm(..., max_bad={n_bad})")
    t_numba = time.time() - start

    shapely_cells(beta_x, beta_y, bad_j[:n_bad], bad_i[:n_bad], bins_x, bins_y,
                  d_beta_x, d_beta_y, bins_x[0], bins_y[0], hist)

    print(f"  IPM: {(time.time() - start) / 60:.2f} min "
          f"(numba loop {t_numba / 60:.2f} min, {n_bad} folded cells with shapely)")
    return hist.T / (ray_density * (d_beta_x * d_beta_y))

# endregion
# endregion
