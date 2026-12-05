import numpy as np, warnings; warnings.filterwarnings("ignore")
exec(open('evaporation_fixed_density.py').read().split("for name,g,R1_0")[0])
from scipy.integrate import quad
for name,g,R1_0 in [("A",gA,0.7),]:
    rho=1/(4*np.pi*(R1_0**3/3+quad(lambda s:g((s-R1_0)/(1.98-R1_0))*s*s,R1_0,1.98)[0]))
    L0=np.sqrt(3/(8*np.pi*rho))
    Ms=[1,0.8]+list(L0/2*np.array([1.06,1.02,1.005,1.001]))
    for M in Ms:
        s=setup(M,rho,g)
        if s is None: print(name,M,"none"); continue
        R1,R2=s; m=mass_fn(rho,R1,R2,g)
        rs=np.linspace(1e-3,2.1*M,40000); mm=np.array([m(r) for r in rs]); f=1-2*mm/rs
        d1=np.gradient(f,rs); d2=np.gradient(d1,rs)
        K=d2**2+4*d1**2/rs**2+4*(1-f)**2/rs**4
        print(f"{name} M={M:.4f} layer width={R2-R1:.4f} Kmax/K_H(M0)={K.max()/0.75:.1f}")
