import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
# Hayward remnant check (Sections 8 and 9.1): a Planck-density core, its extremal remnant,
# and the evaporation time towards it.
# Planck units G=c=hbar=1. Hayward: f=1-2 M r^2/(r^3+2 M l^2), core density rho = 3/(8 pi l^2)
l = np.sqrt(3/(8*np.pi))          # core at Planck density
lP=1.616e-35; mP=2.176e-8
print("l =",l,"l_P =",l*lP,"m; proton/l =",0.84e-15/(l*lP))
Mstar = 3*np.sqrt(3)/4*l
rext = np.sqrt(3)*l               # double horizon of the extremal hole
print("extremal M* =",Mstar,"m_P =",Mstar*mP,"kg; r_extremal =",rext)
f=lambda r,M: 1-2*M*r**2/(r**3+2*M*l**2)
def horizons(M):
    # For M > M*, f < 0 at r_extremal, so r- lies in (0, r_extremal) and r+ in (r_extremal, 2M+1).
    return [brentq(f,0,rext,args=(M,),xtol=1e-15), brentq(f,rext,2*M+1,args=(M,),xtol=1e-15)]
def T(M):
    # f'(r+) = (r+^2 - 3 l^2)/r+^3, using the horizon condition 2M = r+^3/(r+^2 - l^2).
    rp=horizons(M)[1]
    return (rp**2-3*l**2)/rp**3/(4*np.pi)
for M in [100,10,3,1,0.6,Mstar*1.05,Mstar*1.001]:
    hs=horizons(M); print(f"M={M:8.4f} r-={hs[0]:.4f} r+={hs[-1]:.4f} T={T(M):.3e} T_Schw={1/(8*np.pi*M):.3e}")

# Evaporation towards the remnant: dM/dt = -sigma A T^4, A = 4 pi r+^2, sigma = pi^2/60,
# with no greybody factors. The time is the integral of dM/(sigma A T^4).
sigma = np.pi**2/60
def rate(M):                      # -dM/dt
    rp=horizons(M)[1]
    return sigma*4*np.pi*rp**2*T(M)**4

print("\nnear-extremal check (M - M* = d M*):")
print("        d   T/sqrt(M-M*)   (-dM/dt)/(M-M*)^2")
for d in [1e-3,1e-4,1e-5]:
    dM=d*Mstar; print(f"  {d:7.0e}   {T(Mstar+dM)/np.sqrt(dM):.6f}       {rate(Mstar+dM)/dM**2:.6e}")
# Near r_extremal: f'(r+) ~ 2 (r+ - r_ext)/r_ext^2 and M - M* ~ (3 sqrt3/(8 l)) (r+ - r_ext)^2.
cT=(4/9)*np.sqrt(8*l/(3*np.sqrt(3)))
print(f"    limit   {cT:.6f}       {sigma*4*np.pi*rext**2*cT**4:.6e}")

# The integrand grows like 1/(M - M*)^2, so integrate over u = ln d on a grid even in u,
# where M = M* (1 + d) and dM = M* d du.
def evap_time(dlo, dhi, N):
    d=np.logspace(np.log10(dlo),np.log10(dhi),N)
    g=np.array([Mstar*x/rate(Mstar*(1+x)) for x in d])
    return np.trapezoid(g,np.log(d))

print("\nconvergence, 1.5 M* to 1.0001 M*:")
prev=None
for N in [1000,2000,4000,8000,16000]:
    t=evap_time(1e-4,0.5,N)
    print(f"  N={N:6d}   t = {t:.6e}" + ("" if prev is None else f"   change {abs(t/prev-1):.1e}"))
    prev=t
tq,err=quad(lambda u: Mstar*np.exp(u)/rate(Mstar*(1+np.exp(u))), np.log(1e-4), np.log(0.5), epsabs=0, epsrel=1e-10, limit=200)
print(f"  quad      t = {tq:.6e}")

print("\ntime to M*(1+d), from 1.5 M* (diverges like 1/d):")
for d in [1e-4,1e-5,1e-6]:
    t=quad(lambda u: Mstar*np.exp(u)/rate(Mstar*(1+np.exp(u))), np.log(d), np.log(0.5), epsabs=0, epsrel=1e-10, limit=200)[0]
    print(f"  d={d:5.0e}   t = {t:.4e}   t*d = {t*d:.4f}")

print(f"\ntime from 1.5 M* to 1.0001 M*: {prev:.4e} Planck times (Stefan-Boltzmann, no greybody factors)")
