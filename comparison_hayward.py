import numpy as np
from scipy.optimize import brentq
# Planck units G=c=hbar=1. Hayward: f=1-2 M r^2/(r^3+2 M l^2), core density rho = 3/(8 pi l^2)
l = np.sqrt(3/(8*np.pi))          # core at Planck density
lP=1.616e-35; mP=2.176e-8
print("l =",l,"l_P =",l*lP,"m; proton/l =",0.84e-15/(l*lP))
Mstar = 3*np.sqrt(3)/4*l
print("extremal M* =",Mstar,"m_P =",Mstar*mP,"kg; r_extremal =",np.sqrt(3)*l)
f=lambda r,M: 1-2*M*r**2/(r**3+2*M*l**2)
def horizons(M):
    rs=np.linspace(1e-4,3*M+5,200000); v=f(rs,M); idx=np.where(np.sign(v[:-1])!=np.sign(v[1:]))[0]
    return [brentq(f,rs[i],rs[i+1],args=(M,)) for i in idx]
def T(M):
    rp=max(horizons(M)); h=1e-7
    return (f(rp+h,M)-f(rp-h,M))/(2*h)/(4*np.pi)
for M in [100,10,3,1,0.6,Mstar*1.05,Mstar*1.001]:
    hs=horizons(M); print(f"M={M:8.4f} r-={hs[0]:.4f} r+={hs[-1]:.4f} T={T(M):.3e} T_Schw={1/(8*np.pi*M):.3e}")
# time to reach extremality: dM/dt = -sigma A T^4, ~ (M-M*)^? near extremal
Ms=np.linspace(Mstar*1.0001,Mstar*1.5,4000); rates=[]
for M in Ms:
    rp=max(horizons(M)); rates.append(4*np.pi*rp**2*T(M)**4)
rates=np.array(rates); dt=np.trapezoid(1/rates,Ms)
print("time from 1.5M* to 1.0001M* (Planck times, stefan-boltzmann sans greybody):",dt*np.pi**2/60)
