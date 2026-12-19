"""Curvature maxima of the regular Schwarzschild interiors of Ovalle and of Casadio, Kamenshchik and Ovalle (Section 1.1).
Both families have f = 1 - A G(x) for r <= h = 2M, x = r/h, and exact Schwarzschild outside; units M = 1.
  one-parameter: A = 1/(n-2), G = (n+1) x^2 - 3 x^n                       (Ovalle Eq. 33; CKO Eq. 18)
  two-parameter: A = (n+1)(l+1)/((n-2)(l-2)),
                 G = x^2 - 3(l-2)/((n+1)(l-n)) x^n + 3(n-2)/((l+1)(l-n)) x^l   (Ovalle Eq. 35; CKO Eq. 26)
The tangential pressure jumps at r = h; K there is the interior one-sided value, the larger side.
Also checks the weak energy condition, rho >= 0 and rho + p_t >= 0 (rho + p_r = 0), for 0 < r <= h,
which covers the trapped region between the horizons because T^t_t = T^r_r.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

M = 1.0; H = 2*M; KH = 3/(4*M**4)

def one_param(n):
    return 1/(n - 2), [(n + 1, 2), (-3.0, n)]

def two_param(n, l):
    return (n + 1)*(l + 1)/((n - 2)*(l - 2)), [(1.0, 2), (-3*(l - 2)/((n + 1)*(l - n)), n), (3*(n - 2)/((l + 1)*(l - n)), l)]

def parts(A, terms, x):
    G = sum(c*x**k for c, k in terms)
    G1 = sum(c*k*x**(k - 1) for c, k in terms)
    G2 = sum(c*k*(k - 1)*x**(k - 2) for c, k in terms)
    return A*G, A*G1, A*G2

def K(A, terms, x):
    """Kretschmann scalar at r = h x, in units of K_H."""
    g, g1, g2 = parts(A, terms, x); r = H*x
    fp, fpp = -g1/H, -g2/H**2
    return (fpp**2 + 4*fp**2/r**2 + 4*g**2/r**4)/KH

def kmax(A, terms, N=20001):
    xs = np.linspace(1e-6, 1.0, N); k = K(A, terms, xs); i = int(k.argmax())
    if 0 < i < N - 1:
        res = minimize_scalar(lambda x: -K(A, terms, x), bounds=(xs[i - 1], xs[i + 1]), method="bounded", options={"xatol": 1e-10})
        return -res.fun, res.x
    return k[i], xs[i]

def wec_min(A, terms, N=20001):
    """Smallest 8 pi h^2 rho and 8 pi h^2 (rho + p_t) on 0 < r <= h."""
    xs = np.linspace(1e-6, 1.0, N); g, g1, g2 = parts(A, terms, xs)
    return ((g + xs*g1)/xs**2).min(), ((2*g - xs**2*g2)/(2*xs**2)).min()

print("One-parameter family:")
for n in [3, 4, 5, 6, 8, 10, 20, 30]:
    A, t = one_param(n); k, x = kmax(A, t); e, s = wec_min(A, t)
    print(f"  n = {n:2d}: K_max = {k:8.2f} K_H at r = {x:.3f} h   WEC min: {e:+.1e}, {s:+.1e}")
best = min((kmax(*one_param(n))[0], n) for n in range(3, 61))
print(f"  lowest over integer n = 3..60: {best[0]:.2f} K_H at n = {best[1]}")

print("Two-parameter family:")
for n, l in [(3, 4), (4, 5), (4, 8), (5, 20), (7, 8), (10, 40)]:
    A, t = two_param(n, l); k, x = kmax(A, t); e, s = wec_min(A, t)
    print(f"  n = {n:2d}, l = {l:2d}: K_max = {k:7.2f} K_H at r = {x:.3f} h   WEC min: {e:+.1e}, {s:+.1e}")
ints = min((kmax(*two_param(n, l), N=4001)[0], n, l) for n in range(3, 13) for l in range(n + 1, 81))
k, x = kmax(*two_param(ints[1], ints[2]))
print(f"  lowest over integer 3 <= n < l <= 80: {k:.2f} K_H at n = {ints[1]}, l = {ints[2]}")
grid = min((kmax(*two_param(n, l), N=4001)[0], n, l) for n in np.arange(2.5, 12.01, 0.25) for l in np.arange(n + 0.5, 80.01, 0.5))
res = minimize(lambda p: kmax(*two_param(p[0], p[1]))[0] if 2 < p[0] < p[1] - 0.05 else 1e9, [grid[1], grid[2]], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4})
A, t = two_param(*res.x); e, s = wec_min(A, t)
print(f"  lowest over real n, l (grid, then Nelder-Mead): {res.fun:.2f} K_H at n = {res.x[0]:.3f}, l = {res.x[1]:.3f}   WEC min: {e:+.1e}, {s:+.1e}")
print("WEC min values of order 1e-14 are rounding: rho and rho + p_t vanish at r = h.")
print("For comparison, the best profile of Section 5 reaches 9.0 K_H.")
