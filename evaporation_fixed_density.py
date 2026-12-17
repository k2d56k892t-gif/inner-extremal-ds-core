# Branch (ii): core density fixed at its formation value while M decreases (quasi-static).
# Units M0 = 1. Layer shape g(x) fixed, R2 = 1.98 M (layer edge just inside current horizon), R1 solved from m(R2)=M.
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
S=lambda x:6*x**5-15*x**4+10*x**3
gA=lambda x:1-S(x)
kB=[1,0.9273,0.7827,0.5881,0.4482,0.2825,0.1331,0]
gB=lambda x:np.interp(x,np.linspace(0,1,8),kB)
gB.knots=np.linspace(0,1,8)[1:-1]   # interior knots, where g' jumps
def layer(g,R1,R2,rr):
    # integral of g(x(s)) s^2 from R1 to rr; telling quad where the knots are avoids roundoff warnings at the kinks
    W=R2-R1; pts=[R1+W*t for t in getattr(g,'knots',[]) if R1+W*t<rr]
    return quad(lambda s:g((s-R1)/W)*s*s,R1,rr,points=pts or None,limit=200)[0]
def mass_fn(rho,R1,R2,g):
    def m(r):
        if r<=R1: return 4*np.pi*rho*r**3/3
        rr=min(r,R2)
        return 4*np.pi*rho*R1**3/3+4*np.pi*rho*layer(g,R1,R2,rr)
    return m
def setup(M,rho,g,R2fac=1.98):
    R2=R2fac*M
    h=lambda R1: mass_fn(rho,R1,R2,g)(R2)-M
    if h(1e-6)>0 or h(R2*0.999999)<0: return None
    R1=brentq(h,1e-6,R2*0.999999); return R1,R2
def analyse(M,rho,g):
    s=setup(M,rho,g)
    if s is None: return None
    R1,R2=s; m=mass_fn(rho,R1,R2,g)
    rs=np.linspace(1e-3,2.2*M,3000); F=np.array([1-2*m(r)/r for r in rs])
    zs=np.where(np.sign(F[:-1])!=np.sign(F[1:]))[0]
    if len(zs)<2: return R1,R2,None,None,F.min()
    rp=brentq(lambda r:1-2*m(r)/r,rs[zs[-1]],rs[zs[-1]+1]); rm=brentq(lambda r:1-2*m(r)/r,rs[zs[0]],rs[zs[0]+1])
    h=1e-6; kp=abs((1-2*m(rp+h)/(rp+h))-(1-2*m(rp-h)/(rp-h)))/(2*h)/2
    return R1,R2,rm,rp,kp
for name,g,R1_0 in [("A",gA,0.7),("B",gB,1.006)]:
    # formation: R2=1.98, R1=R1_0, rho fixed by m(R2)=1
    rho=1/(4*np.pi*(R1_0**3/3+layer(g,R1_0,1.98,1.98)))
    L0=np.sqrt(3/(8*np.pi*rho)); print(f"Profile {name}: rho_v={rho:.4f}, L0={L0:.3f}, bound M>=L0/2={L0/2:.3f}")
    for M in [1,0.95,0.9,0.85,0.8,0.75,0.72,0.7,0.68,0.66,0.64,0.62,0.6,0.58]:
        a=analyse(M,rho,g)
        if a is None: print(f"  M={M:.2f}: no NEC profile of this shape fits"); continue
        R1,R2,rm,rp,kp=a
        if rm is None: print(f"  M={M:.2f}: R1={R1:.3f} no horizons (min f={kp:.3f})"); continue
        print(f"  M={M:.2f}: R1={R1:.3f} r-={rm:.3f} r+={rp:.3f} T/T_schw={kp*4*M:.3f}")
