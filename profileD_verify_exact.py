# Independent high-precision rebuild of Profile D with sympy (exact rationals from the stored parameters)
import numpy as np, sympy as sp
import mpmath; mpmath.mp.dps=60
p=np.loadtxt('profileD_params.txt')
L,R1,xm=[sp.Rational(str(v)) for v in p[:3]]; q=[sp.Rational(str(v)) for v in p[3:]]
R2=sp.Rational(198,100); M=1
r=sp.symbols('r'); x=(r-R1)/(R2-R1)
c=sp.symbols('c0:9'); base=sum(c[n]*x**n for n in range(9))
bump=x**3*(1-x)**3*(x-xm)**3*sum(q[k]*x**k for k in range(len(q)))
f=base+bump
fds=1-r**2/L**2; fs=1-2*M/r
rm=R1+(R2-R1)*xm
eqs=[]
for k in range(3):
    eqs+= [sp.diff(f-fds,r,k).subs(r,R1), sp.diff(f-fs,r,k).subs(r,R2), sp.diff(f,r,k).subs(r,rm)]
sol=sp.solve(eqs,c); f=sp.expand(f.subs(sol))
print("checks (should be 0):",[sp.N(sp.diff(f,r,k).subs(r,rm),30) for k in range(3)])
m=r*(1-f)/2; rho=sp.diff(m,r)/(4*sp.pi*r**2); drho=sp.diff(rho,r)
rhov=3/(8*sp.pi*L**2)
num=sp.Poly(sp.numer(sp.together(sp.diff(m,r,2)*r-2*sp.diff(m,r))),r)  # sign of rho' = sign of (m'' r - 2 m')
roots=[rt for rt in num.nroots(n=40,maxsteps=500) if abs(sp.im(rt))<1e-25 and R1-1e-12<=sp.re(rt)<=R2+1e-12]
print("real zeros of rho' in [R1,R2]:",[sp.N(sp.re(z),12) for z in roots])
grid=np.linspace(float(R1),float(R2),20001)
g=sp.lambdify(r,drho/rhov,'mpmath'); vals=[float(g(mpmath.mpf(v))) for v in grid[1:-1]]
print("max rho'/rho_v on interior grid:",max(vals))
fr=sp.diff(f,r); frr=sp.diff(f,r,2)
K=sp.lambdify(r,(frr**2+4*fr**2/r**2+4*(1-f)**2/r**4)/sp.Rational(3,4),'mpmath')
Kv=[float(K(mpmath.mpf(v))) for v in grid]; i=int(np.argmax(Kv))
print("layer Kmax/KH:",Kv[i],"at r=",grid[i],"; core:",float(32/L**4))
fl=sp.lambdify(r,f,'mpmath'); fv=np.array([float(fl(mpmath.mpf(v))) for v in grid])
print("sign of f before/after r-:",(fv[grid<float(rm)-1e-6]>0).all(),(fv[grid>float(rm)+1e-6]<0).all(), " core f>0 needs R1<L:",R1<L)
print("f'''(r-):",sp.N(sp.diff(f,r,3).subs(r,rm),15))
bad1=grid[(grid<float(rm)-1e-6)&(fv<=0)]; bad2=grid[(grid>float(rm)+1e-6)&(fv>=0)]
print("bad before:",bad1[:5],len(bad1)," bad after:",bad2[:5],len(bad2), "rm=",float(rm))
print("f near rm:",[(v,float(fl(mpmath.mpf(v)))) for v in [float(rm)-1e-3,float(rm)+1e-3]])
