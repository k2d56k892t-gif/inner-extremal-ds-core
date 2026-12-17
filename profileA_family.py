"""Profile A's smoothstep family (Section 5.1): K_max/K_H as R1 and the layer width delta vary.
Uses the Profile A construction from profiles_ABC.py, g = 1 - S(x), with R2 = 2M(1 - delta); units M = 1.
"""
import numpy as np, warnings
from scipy.optimize import minimize_scalar
warnings.filterwarnings("ignore")
import profiles_ABC as abc

def kmax(R1, R2=1.98, N=6000):
    """Largest Kretschmann scalar over (1e-4, 2.1), in units of K_H."""
    P = abc.make(dict(R1=R1, R2=R2, g=abc.PROFILES["A"]["g"], gp=abc.PROFILES["A"]["gp"]))
    f, fp, fpp = P["f"], P["fp"], P["fpp"]
    best = 0.0
    for r in np.linspace(1e-4, 2.1, N):
        a, b, c = f(r), fp(r), fpp(r)
        best = max(best, c*c + 4*b*b/r**2 + 4*(1 - a)**2/r**4)
    return best/abc.KH

def best_R1(R2):
    """Bounded minimization over R1 in [0.3M, 1.3M], tolerance 1e-3 M (Section 5.2)."""
    o = minimize_scalar(lambda R1: kmax(R1, R2), bounds=(0.3, 1.3), method="bounded", options=dict(xatol=1e-3))
    return o.x, o.fun

print("delta = 0.01 (R2 = 1.98M):")
for R1 in [0.25, 0.7, 1.0, 1.5, 1.9]:
    print(f"  R1 = {R1:4.2f}M: Kmax/KH = {kmax(R1):.2f}")
x, k = best_R1(1.98)
print(f"  minimum over R1: R1 = {x:.4f}M, Kmax/KH = {k:.3f}")
for delta in [0.05, 0.1]:
    x, k = best_R1(2*(1 - delta))
    print(f"delta = {delta}: minimum over R1: R1 = {x:.3f}M, Kmax/KH = {k:.2f}")
