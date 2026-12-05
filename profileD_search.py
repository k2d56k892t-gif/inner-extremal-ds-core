"""Search for inner-extremal (kappa_- = 0) profiles in the horizon-triggered normalization.
Units M = 1, outer edge of layer R2 = 1.98 (delta = 0.01), outer horizon at 2M in vacuum.
f is built directly in the layer r in [R1, R2] as a polynomial in x = (r-R1)/(R2-R1) that
  - matches de Sitter (f = 1 - r^2/L^2) to C^2 at R1,
  - matches Schwarzschild (f = 1 - 2/r) to C^2 at R2,
  - has a triple zero at x_- (f = f' = f'' = 0): kappa_- = 0 exactly,
plus free shape terms x^3 (1-x)^3 (x-x_-)^3 * q(x) that preserve all nine conditions.
Mass is normalised automatically (f equals Schwarzschild at R2).
NEC: rho' <= 0 everywhere. Objective: max Kretschmann / K_H.
"""
import numpy as np, sys
from scipy.optimize import differential_evolution, minimize

M = 1.0; R2 = 1.98; KH = 3/(4*M**4)
import os; QB = float(os.environ.get("QB", 200))

def build(L, R1, xm, q):
    W = R2 - R1
    # conditions: value/1st/2nd derivative in x at 0, xm, 1
    f0 = [1 - R1**2/L**2, -2*R1/L**2*W, -2/L**2*W**2]
    f1 = [1 - 2*M/R2, 2*M/R2**2*W, -4*M/R2**3*W**2]
    fm = [0.0, 0.0, 0.0]
    deg = 8
    A = []; b = []
    for x0, vals in [(0.0, f0), (xm, fm), (1.0, f1)]:
        for k in range(3):
            row = []
            for n in range(deg + 1):
                if n < k: row.append(0.0)
                else:
                    c = np.prod(range(n - k + 1, n + 1)) if k > 0 else 1
                    row.append(c * x0**(n - k))
            A.append(row); b.append(vals[k])
    base = np.polynomial.Polynomial(np.linalg.solve(np.array(A), np.array(b)))
    X = np.polynomial.Polynomial([0, 1])
    bump = X**3 * (1 - X)**3 * (X - xm)**3
    extra = bump * np.polynomial.Polynomial(list(q) if len(q) else [0.0])
    P = base + extra
    return P, W

def evaluate(params, nq, npts=3000, full=False):
    L, R1, xm = params[:3]; q = params[3:3+nq]
    if not (0.05 < R1 < min(L, R2) - 1e-3) or not (0.02 < xm < 0.98):
        return 1e9, None
    P, W = build(L, R1, xm, q)
    x = np.linspace(0, 1, npts); r = R1 + W*x
    f = P(x); fr = P.deriv(1)(x)/W; frr = P.deriv(2)(x)/W**2
    mprime = (1 - f - r*fr)/2
    rho = mprime/(4*np.pi*r**2)
    mpp = -fr - r*frr/2
    drho = (mpp*r**2 - 2*r*mprime)/(4*np.pi*r**4)
    pen = 0.0
    # sign structure: f > 0 before x_-, f < 0 after
    before = x < xm - 1e-3; after = x > xm + 1e-3
    pen += 1e3*np.sum(np.clip(-f[before], 0, None)) + 1e3*np.sum(np.clip(f[after], 0, None))
    # NEC: rho' <= 0 (scale by rho_v)
    rhov = 3/(8*np.pi*L**2)
    pen += 1e4*np.sum(np.clip(drho*W/rhov, 0, None))/npts*100
    pen += 1e3*np.sum(np.clip(-rho/rhov, 0, None))
    K = frr**2 + 4*fr**2/r**2 + 4*(1 - f)**2/r**4
    Kcore = 24/L**4; Kext = 48*M**2/R2**6
    Kmax = max(K.max(), Kcore, Kext)/KH
    if full:
        return Kmax, dict(L=L, R1=R1, xm=xm, rm=R1 + W*xm, q=q, P=P, W=W, x=x, r=r, f=f, fr=fr, frr=frr,
                          rho=rho, drho=drho, K=K, pen=pen, Kcore=Kcore/KH, rhov=rhov)
    return Kmax + pen, None

if __name__ == "__main__":
    nq = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    bounds = [(0.5, 1.98), (0.1, 1.9), (0.03, 0.97)] + [(-QB, QB)]*nq
    res = differential_evolution(lambda p: evaluate(p, nq)[0], bounds, seed=seed, popsize=40,
                                 maxiter=1500, tol=1e-10, polish=False, workers=1)
    loc = minimize(lambda p: evaluate(p, nq)[0], res.x, method="Nelder-Mead",
                   options=dict(maxiter=20000, xatol=1e-9, fatol=1e-9))
    best = loc.x if loc.fun < res.fun else res.x
    Kmax, d = evaluate(best, nq, npts=60000, full=True)
    print(f"nq={nq} seed={seed} Kmax/KH={Kmax:.3f} pen={d['pen']:.2e} L={d['L']:.4f} R1={d['R1']:.4f} "
          f"r-={d['rm']:.4f} Kcore={d['Kcore']:.2f} params={np.array2string(best, precision=6, separator=',')}")
