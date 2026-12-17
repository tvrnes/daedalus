# daedalus

Microlensing magnification maps for a star that lies very close to the critical
curve of a galaxy cluster, and lightcurves extracted from them. The default
settings describe Icarus (MACS J1149 LS1, z_s = 1.49) behind MACS J1149
(z_l = 0.544), observed by Kelly et al. (2018). The code is named after Daedalus, the father of Icarus in Greek mythology.

## What the code does

1. `icarus_map.py` places the microlenses (intracluster stars and stellar
   remnants) at random, shoots a regular grid of rays through the lens equation
   and maps it onto the source plane with inverse polygon mapping. It saves the
   magnification map, the list of microlenses and a figure.
2. `ipm_numba.py` is the inverse polygon mapping used by step 1: each cell of
   the ray grid becomes a quadrilateral in the source plane, and its area is
   shared among the pixels it overlaps.
3. `extract_trajectories.py` smooths the map with the disc of the star
   (optional) and reads it along random straight paths, giving the lightcurves
   as a function of distance in the source plane.

Every script has a block of USER SETTINGS at the top; nothing else needs to be
edited.

## Physics and units

The source-plane position of a ray at image-plane position θ is

    β = θ − α_macro(θ) − Σ_i α_i(θ) + α_rect(θ)

- **Macro model.** A constant convergence κ and shear γ along x, so
  α_macro = ((κ + γ) x, (κ − γ) y). The defaults κ = 0.826, γ = 0.169 give
  μ_macro = 1/[(1 − κ − γ)(1 − κ + γ)] ≈ 583 on the positive-parity side of the
  critical curve. This is a local approximation around the image of the star,
  not an explicit fold caustic.
- **Microlenses.** Point masses, α_i = M_i (θ − θ_i)/|θ − θ_i|², computed with
  lenstronomy (`POINT_MASS`). Initial masses follow a Kroupa (2001) IMF between
  0.01 and 50 M☉; stars above 1.1 M☉ are replaced by white dwarfs (Cunningham
  et al. 2024), neutron stars (0.4 √m for 8–16 M☉) or black holes (m/4 above
  16 M☉). The number of lenses is set by κ★ = 0.01 and the mean mass. Optionally
  all lenses have one mass (`EQUAL_MASS`).
- **Mass compensation.** κ already contains the mean density of the
  microlenses, so their mass is removed with a uniform rectangle of convergence
  −κ★ (the value actually drawn) covering the same area. Its deflection has a
  closed form (Weisenbach 2025, arXiv:2506.02114, Eq. B8). A finite rectangle
  is needed: an infinite sheet would leave a shear of order κ★ ≈ 0.01, larger
  than 1 − κ − γ = 0.005.
- **Units.** Angles are in code units, the Einstein radius of 1 M☉. With
  H0 = 70 km/s/Mpc and Ω_m = 0.3 (flat ΛCDM), 1 code unit = 1.816 μas and
  1 μas = 2.611 × 10¹¹ km in the source plane. Both are computed from the
  redshifts and saved with each map.
- **Finite source.** The star is a uniform disc (no limb darkening) of radius
  R★ = 100 R☉ by default, 1.47 pixels with the default map.

## Installation

Python 3.10 or later. In a virtual environment:

    pip install -r requirements.txt

## Usage

    python icarus_map.py               # one map: about 10 min and 5.5 GB of memory with the defaults
    python extract_trajectories.py     # 1000 lightcurves from that map: about 1 min
    python checks/run_checks.py        # quick checks of the code: about 10 s

`icarus_map.py` writes `map.npz`, `lenses.csv`, `map.png` and `map.pdf` in
`OUT_DIR`. `extract_trajectories.py` writes `map_trajectories_R100.npz` and a
figure next to the map. Times are for a laptop (Apple silicon); the first run
also compiles the numba code, which is then cached.

To make several maps, the settings can be changed from the command line:

    for s in 43 44 45 46 47; do python -c "import icarus_map as m; m.SEED=$s; m.OUT_DIR='runs/seed$s'; m.main()"; done

## Checks

`checks/run_checks.py` tests the code against results known independently:
the rectangle deflection against a numerical integral, a flat map equal to
μ_macro with no microlenses, one point lens against its analytic
magnification, the inverse polygon mapping against plain inverse ray shooting,
and the numba mapping against a version that does every cell with shapely.

## Known limitations

- **Folded cells.** Cells that lie on a critical curve map to self-intersecting
  quadrilaterals. They are handled with shapely (`buffer(0)`), which keeps one
  lobe; the weight of the cell is conserved, but it is placed on that lobe only.
  These are about 5000 of the 3.5 × 10⁸ cells of a default map.
- **Mean magnification.** The map covers a small patch of the source plane, so
  its mean magnification fluctuates around μ_macro from one seed to another
  (between 0.88 and 1.03 of μ_macro for seeds 43–47).
- **Lightcurves.** All paths have the same length, L/√2 for a map of side L, so
  they always stay inside the circle inscribed in the map. Paths from one map
  overlap, so they are not independent; independent samples come from
  different seeds.

## Citing

If you use this code, please cite it with the metadata in `CITATION.cff` (the
DOI is assigned by Zenodo at each release), and cite lenstronomy (Birrer &
Amara 2018; Birrer et al. 2021).

## References

- Cunningham T., Tremblay P.-E., O'Brien M. W. 2024, MNRAS 527, 3602 (arXiv:2310.15410)
- Kelly P. L. et al. 2018, Nature Astronomy 2, 334
- Kroupa P. 2001, MNRAS 322, 231
- Mediavilla E. et al. 2006, ApJ 653, 942
- Weisenbach L. 2025, arXiv:2506.02114
- Birrer S., Amara A. 2018, Physics of the Dark Universe 22, 189
- Birrer S. et al. 2021, Journal of Open Source Software 6, 3283

## Acknowledgements

This work is supported by the Spanish grant PID2022-137268NB-C52, funded by
MCIN/AEI/10.13039/501100011033/FEDER and ERDF/EU.

## Author and license

Ángela Turnes-Méndez, Institut de Ciències del Cosmos (ICCUB), Universitat de
Barcelona, under the supervision of Jordi Miralda-Escudé (ICCUB, ICREA).
Released under the BSD 3-Clause license (see `LICENSE`).
