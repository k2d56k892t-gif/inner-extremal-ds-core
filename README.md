# Scripts for "Bounded-Curvature Black Holes from Threshold-Triggered Vacuum Transitions"

Reproduction scripts for the preprint by Robert Bujdoso (revision 9). arXiv link: to be added once posted.

## Requirements

Python 3.10 or newer, with numpy, scipy, sympy, mpmath and matplotlib:

    pip install numpy scipy sympy mpmath matplotlib

Run each script from this folder, for example `python3 profiles_ABC.py`.

## Contents

Units: G = c = 1, M = 1 unless stated. K_H = 3/(4M⁴).

| Script | Reproduces |
| --- | --- |
| `profiles_ABC.py` | Profiles A, B, C from the parameters in Section 5.1: L, r₋, K_max/K_H, tides, κ₋, squeeze table (5.4), Section 7 values |
| `profileA_family.py` | Profile A's smoothstep family (Section 5.1): K_max at other R₁, the minimum over R₁ (0.71M, 18.04 K_H), and δ = 0.05 and 0.1 |
| `profileD_search.py` | Profile D search (Section 5.5). `python3 profileD_search.py <n_q> <seed>`; set `QB=600` for the bound on q used for n_q ≥ 3 |
| `profileD_params.txt` | Profile D parameters: L, R₁, x₋, q₀…q₃ |
| `profileD_verify_exact.py` | Exact-rational / 60-digit check of the triple zero, NEC and K_max for Profile D |
| `profileD_squeeze.py` | Jacobi-equation squeeze for Profile D (Section 5.4 table row D) |
| `profileD_tide.py` | Profile D largest radial tide (Sections 5.5 and 7): 9.0 × horizon, 1.0 × 10⁻² m/s² for Sgr A* |
| `profileD_plot.py` | Figure of Profile D against Profile B |
| `inner_extremal_conditions.py` | Symbolic f′, f″, f‴ at a horizon (Section 5.5) |
| `evaporation_fixed_density.py`, `evaporation_curvature_growth.py` | Section 9.1, branch 2 illustrative sequence |
| `hayward_remnant.py` | Sections 8 and 9.1 Hayward remnant check: Planck-density core, extremal mass, temperature, evaporation time from 1.5 M* to 1.0001 M* |
| `ovalle_comparison.py` | Section 1.1 comparison: K_max/K_H of the regular Schwarzschild interiors of Ovalle and of Casadio, Kamenshchik and Ovalle (lowest 14.75 K_H and about 11.6 K_H), and a check of their weak energy condition |

## Notes
- Profiles B and C are evaluated from their published knot values. The original differential-evolution runs that produced them, including Profile C's power-law and ten-knot runs (Section 5.2), are not reproduced here; `profileD_search.py` uses the same method.
- Profile D results are best values found, not proven minima (Section 5.5).
- At the knots of Profiles B and C, ρ′ and so K and the radial tide jump. The scripts evaluate both one-sided values exactly, and the tables quote the larger one.
