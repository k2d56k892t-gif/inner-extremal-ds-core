import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from profileD_search import build, R2
p=np.loadtxt('profileD_params.txt'); L,R1,xm=p[:3]; P,W=build(L,R1,xm,p[3:]); rm=R1+W*xm
r=np.linspace(1e-3,2.6,30000)
inl=(r>R1)&(r<R2); x=(r-R1)/W
f=np.where(r<=R1,1-r**2/L**2,np.where(r>=R2,1-2/r,P(x)))
fr=np.where(r<=R1,-2*r/L**2,np.where(r>=R2,2/r**2,P.deriv(1)(x)/W))
frr=np.where(r<=R1,-2/L**2,np.where(r>=R2,-4/r**3,P.deriv(2)(x)/W**2))
rho=(1-f-r*fr)/(8*np.pi*r**2); rv=3/(8*np.pi*L**2)
K=(frr**2+4*fr**2/r**2+4*(1-f)**2/r**4)/0.75
# Profile B for comparison (paper Section 5.1)
kB=[1,0.9273,0.7827,0.5881,0.4482,0.2825,0.1331,0]; R1B,R2B,rvB=1.006,1.98,0.0631
gB=np.where(r<=R1B,1,np.where(r>=R2B,0,np.interp((r-R1B)/(R2B-R1B),np.linspace(0,1,8),kB)))
mB=cumulative_trapezoid(4*np.pi*rvB*gB*r**2,r,initial=0); mB*=1/np.interp(R2B,r,mB)
fB=1-2*mB/r; hh=r[1]-r[0]; fBr=np.gradient(fB,hh); fBrr=np.gradient(fBr,hh)
KB=(fBrr**2+4*fBr**2/r**2+4*(1-fB)**2/r**4)/0.75
cD,cB,grey,ink="#257de0","#f47230","#8a8a8a","#191919"
plt.rcParams.update({"font.size":10,"axes.edgecolor":"#bdbdbd","axes.labelcolor":ink,"xtick.color":"#666","ytick.color":"#666"})
fig,ax=plt.subplots(3,1,figsize=(7,9),sharex=True,gridspec_kw=dict(hspace=0.12))
# (a) density
a=ax[0]; a.plot(r,rho,color=cD,lw=2,label="Profile D (κ₋ = 0)")
a.plot(r,np.where(r<=2.05,gB*rvB,np.nan) ,color=cB,lw=2,label="Profile B (κ₋ = 0.26/M)")
sel=(r>1.0)&(r<1.85); a.plot(r[sel],1/(8*np.pi*r[sel]**2),color=grey,lw=1.2,ls="--",label="1/(8πr²): tangent at r₋")
a.set_ylabel("density ρ M²"); a.set_ylim(-0.004,0.125)
a.annotate("density touches 1/(8πr²)\nwith matching slope at r₋",xy=(rm,1/(8*np.pi*rm**2)),xytext=(0.25,0.035),fontsize=9,color=ink,arrowprops=dict(arrowstyle="-",color=grey,lw=0.8))
a.legend(frameon=False,fontsize=9,loc="upper right")
# (b) metric function
a=ax[1]; a.axhline(0,color="#d0d0d0",lw=1)
a.plot(r,f,color=cD,lw=2); a.plot(r,fB,color=cB,lw=2)
a.plot([rm],[0],"o",ms=8,mfc="white",mec=cD,mew=2); a.plot([2],[0],"o",ms=8,mfc="white",mec=ink,mew=1.5)
a.annotate(f"r₋ = {rm:.2f}M\ntriple zero: f = f′ = f″ = 0",xy=(rm,0),xytext=(0.35,-0.55),fontsize=9,arrowprops=dict(arrowstyle="-",color=grey,lw=0.8))
a.annotate("r₊ = 2M",xy=(2,0),xytext=(2.1,0.28),fontsize=9,arrowprops=dict(arrowstyle="-",color=grey,lw=0.8))
a.set_ylabel("f(r)"); a.set_ylim(-0.85,1.05)
# (c) curvature
a=ax[2]; a.plot(r,K,color=cD,lw=2); a.plot(r[r>0.03],KB[r>0.03],color=cB,lw=2)
a.axhline(K.max(),color=cD,lw=0.8,ls=":"); a.text(0.02,K.max()+0.8,f"Profile D peak {K.max():.1f} K_H (core and layer equal)",fontsize=9,color=ink)
a.text(0.02,9.0+0.8,"Profile B peak 9.0 K_H",fontsize=9,color=ink); a.axhline(9.0,color=cB,lw=0.8,ls=":")
a.set_ylabel("Kretschmann K / K_H"); a.set_xlabel("r / M"); a.set_ylim(0,32); a.set_xlim(0,2.6)
for a in ax:
    a.spines[["top","right"]].set_visible(False); a.grid(axis="y",color="#eeeeee",lw=0.8)
    for xx,lab in [(R1,"R₁"),(R2,"R₂")]: a.axvline(xx,color="#e3e3e3",lw=0.8,zorder=0)
ax[0].text(R1,0.127,"R₁ (D)",ha="center",fontsize=8,color="#666"); ax[0].text(R2,0.127,"R₂",ha="center",fontsize=8,color="#666")
fig.suptitle("Profile D: an inner-extremal, NEC-satisfying horizon-triggered profile",fontsize=11,color=ink,x=0.08,ha="left",y=0.93)
fig.savefig("profileD.png",dpi=160,bbox_inches="tight",facecolor="white")
print("B Kmax",KB[(r>0.01)&(r<2.5)].max())
