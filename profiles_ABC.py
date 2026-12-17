"""Reproduce the Section 5.1 / 5.4 / 7 tables for Profiles A, B, C (units G = c = 1, M = 1).
Density: rho = rho_v for r <= R1, rho_v * g(x) in the layer, 0 for r >= R2; rho_v fixed by m(R2) = M.
"""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

S = lambda x: 6*x**5 - 15*x**4 + 10*x**3
PROFILES = {
    "A": dict(R1=0.7, R2=1.98, g=lambda x: 1 - S(x), gp=lambda x: -30*x**2*(1-x)**2),
    "B": dict(R1=1.006, R2=1.98, knots=[1, 0.9273, 0.7827, 0.5881, 0.4482, 0.2825, 0.1331, 0]),
    "C": dict(R1=1.2003, R2=1.9785, knots=[1, 0.7205, 0.4585, 0.2184, 0.0014, 0.0001, 0.0001, 0]),
}
GM_SGR = 4.3e6 * 4.925491e-6       # GM/c^3 of Sgr A* in seconds
C_LIGHT = 299792458.0
HORIZON_TIDE = 0.25*C_LIGHT**2/(GM_SGR*C_LIGHT)**2*2.0   # radial tide at r = 2M on a 2 m body at Sgr A*, m/s^2
TEN_G = 100.0                      # illustrative survival threshold, 100 m/s^2 (about 10 g), as in Section 7
KH = 0.75                          # Schwarzschild Kretschmann at r = 2M

def make(p):
    R1, R2 = p["R1"], p["R2"]; W = R2 - R1
    if "knots" in p:
        xs = np.linspace(0, 1, len(p["knots"])); ks = np.array(p["knots"], float)
        g = lambda x: np.interp(x, xs, ks)
        sl = np.diff(ks)/np.diff(xs)
        gp = lambda x: sl[min(int(x*(len(xs)-1)), len(sl)-1)]
        brk = [R1 + W*t for t in xs[1:-1]]
    else:
        g, gp, brk = p["g"], p["gp"], []
    lay = lambda s: g((s-R1)/W)*s*s
    I = quad(lay, R1, R2, points=brk, limit=400, epsabs=1e-14)[0]
    rhov = 1/(4*np.pi*(R1**3/3 + I))
    def m(r):
        if r <= R1: return 4*np.pi*rhov*r**3/3
        rr = min(r, R2)
        return 4*np.pi*rhov*(R1**3/3 + quad(lay, R1, rr, points=[b for b in brk if b < rr], limit=400, epsabs=1e-14)[0]) if r < R2 else 1.0
    rho = lambda r: rhov if r <= R1 else (rhov*g((r-R1)/W) if r < R2 else 0.0)
    drho = lambda r: 0.0 if (r <= R1 or r >= R2) else rhov*gp((r-R1)/W)/W
    f = lambda r: 1 - 2*m(r)/r
    fp = lambda r: 2*m(r)/r**2 - 8*np.pi*r*rho(r)
    def fpp(r):
        mm, mp = m(r), 4*np.pi*r*r*rho(r); mpp = 8*np.pi*r*rho(r) + 4*np.pi*r*r*drho(r)
        return -4*mm/r**3 + 4*mp/r**2 - 2*mpp/r
    return dict(rhov=rhov, L=np.sqrt(3/(8*np.pi*rhov)), f=f, fp=fp, fpp=fpp, R1=R1, R2=R2)

def analyse(name, p):
    P = make(p); f, fp, fpp = P["f"], P["fp"], P["fpp"]
    rs = np.linspace(1e-4, 2.1, 20001)
    fv = np.array([f(r) for r in rs]); z = np.where(np.sign(fv[:-1]) != np.sign(fv[1:]))[0]
    rm = brentq(f, rs[z[0]], rs[z[0]+1], xtol=1e-14); rp = brentq(f, rs[z[-1]], rs[z[-1]+1], xtol=1e-14)
    # Kretschmann and radial tide on a fine grid; knot jumps are resolved from both sides
    grid = np.unique(np.concatenate([np.linspace(1e-3, 2.1, 60001)]))
    K = []; T = []
    for r in grid:
        a, b, c = f(r), fp(r), fpp(r); K.append(c*c + 4*b*b/r**2 + 4*(1-a)**2/r**4); T.append(abs(c)/2)
    K = np.array(K); T = np.array(T)
    km = abs(fp(rm))/2; kp = abs(fp(rp))/2
    # E = 1 Jacobi integration from r+ to r-
    def run(xi0, v0):
        rhs = lambda t, y: [-np.sqrt(max(1 - f(y[0]), 0)), y[2], -fpp(y[0])/2*y[1]]
        ev = lambda t, y: y[0] - rm; ev.terminal = True
        s = solve_ivp(rhs, [0, 10], [rp - 1e-9, xi0, v0], events=ev, rtol=1e-10, atol=1e-12, max_step=2e-3)
        return s.t[-1], s.y[1, -1], s.y[2, -1]
    tau, xi1, v1 = run(1.0, kp)
    _, xi2, v2 = run(1.0, 0.0)
    conv = 2/GM_SGR*100        # cm/s for a 2 m body per unit dv*M/xi
    tide = T.max()/0.25
    print(f"Profile {name}: L/M={P['L']:.3f} r-/M={rm:.3f} Kmax/KH={K.max()/KH:.1f} at r={grid[K.argmax()]:.2f} "
          f"tide/horizon={tide:.1f} kappa-M={km:.3f} kappa-/kappa+={km/kp:.1f} rho_v M^2={P['rhov']:.4f}")
    print(f"   exact dv*M/xi_H={-(kp+km):.3f} (Jacobi {v1-kp:.3f}) -> {abs(v1-kp)*conv:.1f} cm/s; inward rate at r- {abs(v1)*conv:.1f} cm/s; "
          f"released at rest {abs(v2)*conv:.1f} cm/s, length {xi2:.2f} xi_H; proper time {tau:.2f} M = {tau*GM_SGR:.0f} s; "
          f"10 g mass {4.3e6*np.sqrt(HORIZON_TIDE*tide/TEN_G):.1e} Msun")
    print(f"   Sgr A*, 2 m body: largest radial tide {HORIZON_TIDE*tide:.1e} m/s^2 (horizon tide {HORIZON_TIDE:.3e} m/s^2)")

if __name__ == "__main__":
    for k, p in PROFILES.items(): analyse(k, p)
