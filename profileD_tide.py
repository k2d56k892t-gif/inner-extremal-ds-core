"""Largest radial tide for Profile D (Sections 5.5 and 7).
Same calculation as profiles_ABC.py: radial tide |f''|/2, divided by its horizon value 0.25 (M = 1),
taken over r in (0, 2.1M) on a fine grid. Uses the Profile D build from profileD_search.py and the
stored parameters in profileD_params.txt.
"""
import numpy as np
from profileD_search import build, R2

GM_SGR = 4.3e6 * 4.925491e-6      # GM/c^3 of Sgr A* in seconds
C = 299792458.0

p = np.loadtxt('profileD_params.txt'); L, R1, xm = p[:3]; P, W = build(L, R1, xm, p[3:])
rm = R1 + W*xm

def fpp(r):
    if r <= R1: return -2/L**2
    if r >= R2: return -4/r**3
    return P.deriv(2)((r - R1)/W)/W**2

grid = np.linspace(1e-3, 2.1, 60001)
T = np.array([abs(fpp(r))/2 for r in grid])
tide = T.max()/0.25
r_peak = grid[T.argmax()]

# Horizon tide for a 2 m body at Sgr A*: (|f''|/2 at r = 2M) * c^2/M^2 * 2 m, with M = GM/c^2 in metres
M_m = GM_SGR*C
horizon = 0.25*C**2/M_m**2*2.0

print(f"Profile D: largest radial tide = {tide:.1f} x horizon value ({tide:.3f}), at r = {r_peak:.3f}M "
      f"(core {1/L**2/0.25:.2f}, r- = {rm:.3f}M)")
print(f"Sgr A*, 2 m body: horizon tide {horizon:.3e} m/s^2")
print(f"   largest tide with the rounded horizon tide 1.1e-3 m/s^2 (Section 7 table): {tide*1.1e-3:.1e} m/s^2")
print(f"   largest tide with the unrounded horizon tide: {tide*horizon:.2e} m/s^2")
# Tides scale as 1/M^2, so the largest tide falls to 10 g at M = 4.3e6 Msun * sqrt(largest tide at Sgr A* / 10 g)
print(f"   10 g mass {4.3e6*np.sqrt(horizon*tide/(10*9.80665)):.1e} Msun")
