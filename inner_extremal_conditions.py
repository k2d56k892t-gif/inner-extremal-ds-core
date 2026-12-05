import sympy as sp
r=sp.symbols('r',positive=True); m=sp.Function('m')(r); rho=sp.Function('rho')(r)
f=1-2*m/r
sub={sp.Derivative(m,r):4*sp.pi*r**2*rho}
d=[sp.diff(f,r,k) for k in range(4)]
def S(e):
    e=e.subs(sp.Derivative(m,(r,3)),sp.diff(4*sp.pi*r**2*rho,r,2)).subs(sp.Derivative(m,(r,2)),sp.diff(4*sp.pi*r**2*rho,r)).subs(sp.Derivative(m,r),4*sp.pi*r**2*rho)
    return sp.simplify(e.subs(m,r/2))
for k in range(1,4): print(f"f^({k}) at 2m=r:",S(d[k]))
