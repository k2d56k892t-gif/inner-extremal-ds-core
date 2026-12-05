import numpy as np
from scipy.integrate import solve_ivp, quad
from profileD_search import build, R2
p=np.loadtxt('profileD_params.txt'); L,R1,xm=p[:3]; P,W=build(L,R1,xm,p[3:]); rm=R1+W*xm
def f(r): return 1-r**2/L**2 if r<=R1 else (1-2/r if r>=R2 else P((r-R1)/W))
def fpp(r): return -2/L**2 if r<=R1 else (-4/r**3 if r>=R2 else P.deriv(2)((r-R1)/W)/W**2)
def run(xi0,v0):
    rhs=lambda t,y:[-np.sqrt(1-f(y[0])),y[2],-fpp(y[0])/2*y[1]]
    ev=lambda t,y:y[0]-rm; ev.terminal=True
    s=solve_ivp(rhs,[0,5],[2-1e-10,xi0,v0],events=ev,rtol=1e-11,atol=1e-13,max_step=1e-3)
    return s.y[1,-1],s.y[2,-1]
xi,v=run(1,0.25); print("free fall: xi(r-)=",xi,"v(r-)=",v,"dv=",v-0.25)
imp=quad(lambda r:-fpp(r)/2/np.sqrt(1-f(r)),rm,2,points=[R2],limit=400)[0]
print("impulse estimate dv*M/xi =",imp)
xi2,v2=run(1,0.0); print("released at rest at r+: dv=",v2,"final length",xi2)
GM=4.3e6*4.925491e-6; conv=2/GM*100
print("cm/s: exact",0.25*conv," impulse",abs(imp)*conv," rest",abs(v2)*conv," inward rate at r-",abs(v)*conv)
print("Profile A check conv:",0.779*conv)
