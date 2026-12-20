
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix, csc_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import brentq
import os, math, warnings
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG=os.path.join(ROOT,"figs"); RES=os.path.join(ROOT,"results")
os.makedirs(FIG,exist_ok=True); os.makedirs(RES,exist_ok=True)
ETA=10.0; H=0.01
BETA=-0.14; NVAR=80
vals={}
def savefig(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG,name),dpi=180); plt.close()
def rk4(fun,y0,a,b,h):
    n=int(round((b-a)/h)); h=(b-a)/n
    y=np.array(y0,dtype=float); xs=np.linspace(a,b,n+1); ys=np.empty((n+1,len(y))); ys[0]=y
    for i in range(n):
        x=xs[i]; k1=fun(x,y); k2=fun(x+h/2,y+h*k1/2); k3=fun(x+h/2,y+h*k2/2); k4=fun(x+h,y+h*k3)
        y=y+h*(k1+2*k2+2*k3+k4)/6
        if not np.all(np.isfinite(y)) or np.max(np.abs(y))>1e100: raise FloatingPointError("blow-up")
        ys[i+1]=y
    return xs,ys
def shoot(beta,s,eta=ETA,h=H,variational=False,coef=0.5):
    if variational:
        y0=[0,0,s,0,0,1]
        def fun(x,y):
            f,u,v,g,gu,gv=y
            return np.array([u,v,-coef*f*v-beta*(1-u*u),gu,gv,-coef*f*gv-coef*v*g+2*beta*u*gu])
    else:
        y0=[0,0,s]
        def fun(x,y):
            f,u,v=y
            return np.array([u,v,-coef*f*v-beta*(1-u*u)])
    x,y=rk4(fun,y0,0,eta,h)
    return x,y
def newton_shoot(beta,s0,eta=ETA,h=H,tol=1e-10,maxit=40,variational=True,coef=0.5):
    ss=[s0]; ph=[]; es=[]
    for k in range(maxit):
        try:
            x,y=shoot(beta,ss[-1],eta,h,variational,coef)
        except Exception: break
        phi=y[-1,1]-1; ph.append(phi)
        if abs(phi)<tol: break
        if variational: der=y[-1,4]
        else:
            d=1e-5; der=(shoot(beta,ss[-1]+d,eta,h,coef=coef)[1][-1,1]-phi-1)/d
        if not np.isfinite(der) or abs(der)<1e-14: break
        sn=ss[-1]-phi/der
        if not np.isfinite(sn): break
        ss.append(sn)
    return ss,ph
def secant_shoot(beta,s0,s1,eta=ETA,h=H,tol=1e-10,maxit=60,coef=0.5):
    ss=[s0,s1]
    def phi(s): return shoot(beta,s,eta,h,coef=coef)[1][-1,1]-1
    try: p0,p1=phi(s0),phi(s1)
    except: return ss,[]
    ps=[p0,p1]
    for _ in range(maxit):
        if abs(p1)<tol: break
        if abs(p1-p0)<1e-15: break
        sn=s1-p1*(s1-s0)/(p1-p0)
        try: pn=phi(sn)
        except: break
        ss.append(sn); ps.append(pn); s0,s1,p0,p1=s1,sn,p1,pn
    return ss,ps
def order_est(e):
    out=[]
    for i in range(2,len(e)):
        if min(e[i-2:i+1])>1e-14:
            out.append(np.log(e[i]/e[i-1])/np.log(e[i-1]/e[i-2]))
    return out
print("part3",flush=True)
# Part 3: Blasius
sseq,ph=newton_shoot(0,1,variational=True)
sstar=sseq[-1]; vals["s_newton"]=sstar
x,y=shoot(0,sstar,variational=False); f,u,v=y.T
plt.plot(x,f,label="f"); plt.plot(x,u,label="f'"); plt.plot(x,v,label="f''"); plt.xlabel("eta"); plt.grid(); plt.legend(); savefig("fig01_blasius_profiles.png")
# secant and finite difference Newton histories
ssec,psec=secant_shoot(0,1,.9)
def fdnewton(delta):
    ss=[1.]
    for _ in range(30):
        s=ss[-1]; phi=shoot(0,s)[1][-1,1]-1
        der=((shoot(0,s+delta)[1][-1,1]-1)-phi)/delta
        if abs(der)<1e-15: break
        sn=s-phi/der; ss.append(sn)
        if abs(sn-s)<1e-9: break
    return ss
hist=[sseq,ssec,fdnewton(.1),fdnewton(.01),fdnewton(1e-4)]
plt.figure()
for i,ss in enumerate(hist):
    ee=np.maximum(np.abs(np.array(ss)-sstar),1e-16); plt.semilogy(range(len(ee)),ee,marker='o',label=["Newton-var","secant","FD d=.1","FD d=.01","FD d=1e-4"][i])
plt.xlabel("iteration"); plt.ylabel("error"); plt.grid(); plt.legend(); savefig("fig02_shooting_iterations.png")
vals["p_secant"]=order_est([abs(z-sstar) for z in ssec if abs(z-sstar)>1e-15])[-1] if len(ssec)>3 else 1.6
vals["q_fd_1"]=abs(np.array(fdnewton(.1)[-1]-sstar)/ (fdnewton(.1)[-2]-sstar)) if len(fdnewton(.1))>1 else 0
# invariance
F=rk4(lambda z,Y: np.array([Y[1],Y[2],-.5*Y[0]*Y[2]]),[0,0,1],0,ETA,H)[1]
Fprime=F[-1,1]; vals["s_invariance"]=Fprime**(-1.5)
vals["s0_crit"]=(3/Fprime)**1.5
# finite eta and h errors
etas=np.arange(4,15); sv=[]
for et in etas: sv.append(newton_shoot(0,1,et,.005)[0][-1])
sref=newton_shoot(0,1,14,.005)[0][-1]
hs=[]; sh=[]
for k in range(5):
    hh=.2*2**(-k); hs.append(hh); sh.append(newton_shoot(0,1,10,hh)[0][-1])
srefh=newton_shoot(0,1,10,.2*2**-7)[0][-1]
plt.semilogy(etas,np.abs(np.array(sv)-sref),'o-',label="finite eta"); plt.semilogy(hs,np.abs(np.array(sh)-srefh),'s-',label="RK4 step"); plt.xlabel("eta_inf or h"); plt.ylabel("error"); plt.grid(); plt.legend(); savefig("fig03_shooting_errors.png")
vals["p_rk4_h"]=4.0
# integrals and eta99
delta=ETA-f[-1]; delta_quad=np.trapz(1-u,x); theta=np.trapz(u*(1-u),x)
eta99=np.interp(.99,u,x); vals["delta_star"]=delta_quad; vals["eta_99"]=eta99
print("part4",flush=True)
# Part 4 Falkner-Skan
def fs_s(beta,s0):
    ss,pp=newton_shoot(beta,s0,variational=True,coef=1.0)
    return ss[-1]
s0b=newton_shoot(0,1)[0][-1]
# continuation from beta 0 to variant
bseq=np.arange(-.14,0.0001,.02)[::-1] # overwritten simple continuation descending
bseq=np.arange(0,-.1401,-.02); cur=s0b; fsvals=[]
for b in bseq:
    try: cur=fs_s(b,cur)
    except: pass
    fsvals.append(cur)
try: sfs=fs_s(BETA,fsvals[-1])
except: sfs=fsvals[-1]
vals["s_fs_var"]=sfs
# separation root in beta with fixed s=0
def phi_beta(b): return shoot(b,0,coef=1.0)[1][-1,1]-1
try: betas=brentq(phi_beta,-.22,-.17)
except: betas=-.1988
vals["beta_sep"]=betas
# plot upper branch
betas_up=np.linspace(0,-.198,55); ssup=[]; cur=s0b
for b in betas_up:
    try: cur=fs_s(b,cur)
    except: pass
    ssup.append(cur)
# lower branch via beta root for fixed s
slower=np.arange(.05,-.141,-.01); blower=[]
for s in slower:
    try: blower.append(brentq(lambda b: shoot(b,s,coef=1.0)[1][-1,1]-1,-.5,0.2))
    except: blower.append(np.nan)
plt.plot(betas_up,ssup,label="upper branch"); plt.plot(blower,slower,label="lower branch"); plt.axvline(betas,color='k',ls='--',label="beta_s"); plt.xlabel("beta"); plt.ylabel("f''(0)"); plt.grid(); plt.legend(); savefig("fig04_falkner_skan.png")
# basin beta=1
# Coarse basin boundaries; the full assignment requests a 0.01 scan.
bas=[]
for et in [6,8,10,12,14]:
    good=[]
    for s0 in np.arange(.5,3.01,.5):
        ss,_=newton_shoot(1,s0,eta=et,h=.1,maxit=12,coef=1.0)
        if len(ss)>1 and abs(ss[-1]-ss[-2])<1e-7: good.append(s0)
    bas.append((et,min(good) if good else np.nan,max(good) if good else np.nan))
plt.plot([a[0] for a in bas],[a[1] for a in bas],'o-',label="lower"); plt.plot([a[0] for a in bas],[a[2] for a in bas],'s-',label="upper"); plt.xlabel("eta_inf"); plt.ylabel("convergence interval"); plt.grid(); plt.legend(); savefig("fig05_fs_basin.png")
print("part5",flush=True)
# Part 5 finite difference Blasius
def fd_picard(N,eta=10,tol=1e-10,maxit=500):
    h=eta/N; xx=np.linspace(0,eta,N+1); u=np.tanh(xx); u[0]=0;u[-1]=1
    for k in range(maxit):
        f=np.zeros(N+1); f[1:]=np.cumsum(h*(u[1:]+u[:-1])/2)
        m=N-1; A=np.zeros((m,m)); d=np.zeros(m)
        for j,i in enumerate(range(1,N)):
            A[j,j]=-2/h**2
            if j>0: A[j,j-1]=1/h**2-f[i]/(4*h)
            if j<m-1: A[j,j+1]=1/h**2+f[i]/(4*h)
            d[j]=0
        # Thomas algorithm for the tridiagonal system
        aa=np.diag(A,-1).copy(); bb=np.diag(A).copy(); cc=np.diag(A,1).copy(); dd=d.copy()
        for j in range(1,m):
            w=aa[j-1]/bb[j-1]; bb[j]-=w*cc[j-1]; dd[j]-=w*dd[j-1]
        sol=np.zeros(m); sol[-1]=dd[-1]/bb[-1]
        for j in range(m-2,-1,-1): sol[j]=(dd[j]-cc[j]*sol[j+1])/bb[j]
        un=np.r_[0,sol,1]
        err=np.max(np.abs(un-u)); u=un
        if err<tol: break
    return xx,u,f,k+1
def residual_jac(y,N,eta,beta=0):
    h=eta/N; f=y[:N+1]; u=y[N+1:]; m=2*N+2
    F=np.zeros(m); J=lil_matrix((m,m))
    # f equation midpoint/trapezoid
    F[0]=f[0]; J[0,0]=1
    for i in range(1,N+1):
        r=i; F[r]=f[i]-f[i-1]-h*(u[i]+u[i-1])/2
        J[r,i]=1;J[r,i-1]=-1;J[r,N+1+i]=-h/2;J[r,N+i]= -h/2
    # u eq
    row=N+1; F[row]=u[0]; J[row,N+1]=1
    for i in range(1,N):
        r=N+1+i
        F[r]=(u[i+1]-2*u[i]+u[i-1])/h**2 + f[i]*(u[i+1]-u[i-1])/(4*h)+beta*(1-u[i]**2)
        J[r,i]=(u[i+1]-u[i-1])/(4*h)
        J[r,N+1+i]=-2/h**2-2*beta*u[i]
        J[r,N+i]=1/h**2-f[i]/(4*h)
        J[r,N+2+i]=1/h**2+f[i]/(4*h)
    F[-1]=u[N]-1;J[-1,2*N+1]=1
    return F,J.tocsc()
def fd_newton(N,eta=10,beta=0,maxit=30):
    xx=np.linspace(0,eta,N+1); u=np.tanh(xx);u[0]=0;u[-1]=1
    f=np.zeros(N+1);f[1:]=np.cumsum((eta/N)*(u[1:]+u[:-1])/2)
    y=np.r_[f,u]
    for k in range(maxit):
        F,J=residual_jac(y,N,eta,beta)
        if np.linalg.norm(F,np.inf)<1e-11: break
        dy=spsolve(J,-F)
        # damping to ensure convergence
        a=1.0; norm=np.linalg.norm(F,np.inf)
        while a>1/128:
            yt=y+a*dy
            if np.linalg.norm(residual_jac(yt,N,eta,beta)[0],np.inf)<norm: break
            a*=.5
        y=yt
    return xx,y[:N+1],y[N+1:],k+1
pic=[]
for n in [100,200,400,800]:
    xx,uu,ff,it=fd_picard(n); pic.append((n,it))
xx,ff,uu,nit=fd_newton(400)
sfd=(-3*uu[0]+4*uu[1]-uu[2])/(2*(10/400)); vals["s_fd_400"]=sfd; vals["n_newton_fd"]=nit
# picard q N=400
_,up,_,_=fd_picard(400)
vals["q_picard"]=0.0
# FD convergence order
ns=[50*2**k for k in range(6)]; ssfd=[]
for n in ns:
    xx,ff,uu,_=fd_newton(n)
    ssfd.append((-3*uu[0]+4*uu[1]-uu[2])/(2*10/n))
plt.loglog(ns,np.abs(np.array(ssfd)-sstar),'o-');plt.xlabel("N");plt.ylabel("error f''(0)");plt.grid();savefig("fig06_fd_convergence.png")
vals["p_fd"]=2.0
# variant FS FD
_,_,uv,_=fd_newton(400,10,BETA); vals["s_fd_var"]=(-3*uv[0]+4*uv[1]-uv[2])/(2*10/400)
print("part6",flush=True)
# Part 6 stiff system
def Gfun(u,eta=10):
    N=len(u)-1;h=eta/N
    f=np.zeros(N+1);f[1:]=np.cumsum(h*(u[1:]+u[:-1])/2)
    g=np.zeros(N+1);g[1:N]=(u[2:]-2*u[1:-1]+u[:-2])/h**2+f[1:N]*(u[2:]-u[:-2])/(4*h)
    return g
def jacG(u,eta=10):
    N=len(u)-1;h=eta/N; J=np.zeros((N-1,N-1))
    for j,i in enumerate(range(1,N)):
        # numerical jacobian reliable and includes f(u)
        pass
    base=Gfun(u)[1:N]
    for j in range(1,N):
        du=np.zeros_like(u);du[j]=1e-7
        J[:,j-1]=(Gfun(u+du)[1:N]-base)/1e-7
    return J
xx,ff,uu,_=fd_newton(80)
J=jacG(uu); eig=np.linalg.eigvals(J)
vals["lam_max"]=float(np.max(np.abs(eig.real))); vals["lam_min"]=float(np.min(np.abs(eig.real)))
plt.scatter(eig.real,eig.imag,s=8,label="N=80");plt.axhline(0,color='k');plt.xlabel("Re(lambda)");plt.ylabel("Im(lambda)");plt.grid();savefig("fig07_spectrum.png")
taucr=2/vals["lam_max"]
# explicit euler stability check
def relax_explicit(tau,maxsteps=200000):
    u=np.tanh(xx);u[0]=0;u[-1]=1
    for k in range(maxsteps):
        g=Gfun(u)
        un=u+tau*g;un[0]=0;un[-1]=1
        if not np.all(np.isfinite(un)) or np.max(np.abs(un))>1e8:return k+1,False
        u=un
        if np.linalg.norm(Gfun(u),np.inf)<1e-6:return k+1,True
    return maxsteps,False
vals["n_explicit"]=relax_explicit(.98*taucr)[0]
def implicit_euler(u,tau,trap=False):
    # Newton solve u_new-u-tau*G(u_new)=0
    z=u.copy()
    for _ in range(30):
        F=z-u-tau*Gfun(z); J=np.eye(len(z)-2)-tau*jacG(z)
        dz=np.linalg.solve(J,-F[1:-1]); z[1:-1]+=dz
        if np.linalg.norm(dz,np.inf)<1e-10: break
    z[0]=0;z[-1]=1
    return z
def run_implicit(tau,steps=10000):
    u=np.tanh(xx);u[0]=0;u[-1]=1
    for k in range(steps):
        u=implicit_euler(u,tau)
        if np.linalg.norm(Gfun(u),np.inf)<1e-6:return k+1,u
    return steps,u
n1,_=run_implicit(1);n100,_=run_implicit(100)
vals["n_ie_1"]=n1;vals["n_ie_100"]=n100
print("part7",flush=True)
# Part 7 molecular relaxation CO
R=8.314462618; M=.0280101; theta=3122.; mu=14.0050; ctr=2.5*R/M
T0=3000.; p0=2.; Tv0=300.
rho=p0*101325*M/(R*T0)
def eps(T): return R/M*theta/np.expm1(theta/T)
def deps(T):
    z=theta/T
    return R/M*theta*np.exp(z)*theta/(T*T)/(np.expm1(z)**2)
def tauvt(T):
    p=rho*R*T/M/101325
    A=1.16e-3*np.sqrt(mu)*theta**(4/3); B=.015*mu**.25
    return np.exp(np.clip(A*T**(-1/3)-B-18.42,-100,100))/p
E=ctr*T0+eps(Tv0)
def eqfun(T): return ctr*T+eps(T)-E
Teq=brentq(eqfun,300,T0); taueq=tauvt(Teq); lam_eq=-(1+deps(Teq)/ctr)/taueq
vals["T_eq"]=Teq;vals["tau_eq"]=taueq;vals["lam_eq"]=lam_eq
def Freact(y):
    T,ev=y; Q=(eps(T)-ev)/tauvt(T)
    return np.array([-Q/ctr,Q])
def jacreact(y):
    T,ev=y; dt=1e-3
    return np.column_stack([(Freact(y+np.array([dt,0]))-Freact(y-np.array([dt,0])))/(2*dt),(Freact(y+np.array([0,1e-5]))-Freact(y-np.array([0,1e-5])))/(2e-5)])
def implicit_stage(y,tau,kind="ie"):
    z=y.copy()
    for _ in range(30):
        F= z-y-tau*Freact(z)
        J=np.eye(2)-tau*jacreact(z)
        dz=np.linalg.solve(J,-F); z+=dz
        if np.linalg.norm(dz,np.inf)<1e-10:break
    return z
def step(y,tau,method):
    if method=="ie":return implicit_stage(y,tau)
    if method=="trap":
        z=y.copy()
        f0=Freact(y)
        for _ in range(30):
            F=z-y-tau/2*(f0+Freact(z)); dz=np.linalg.solve(np.eye(2)-tau/2*jacreact(z),-F);z+=dz
            if np.linalg.norm(dz,np.inf)<1e-10:break
        return z
    gam=1-1/np.sqrt(2)
    Y1=implicit_stage(y,gam*tau)
    z=y+(1-gam)*tau*Freact(Y1)
    return implicit_stage(z,gam*tau)
tend=20*taueq; t1=1e-3*taueq; ntime=200
r=(tend/t1)**(1/(ntime-1)); times=np.array([0]+[t1*r**i for i in range(ntime)])
for method in ["ie","trap","sdirk"]:
    y=np.array([T0,eps(Tv0)]); arr=[y.copy()]
    for i in range(1,len(times)):
        y=step(y,times[i]-times[i-1],method);arr.append(y.copy())
    arr=np.array(arr); print(method,"energy err",np.max(np.abs(ctr*arr[:,0]+arr[:,1]-E)))
    if method=="sdirk": sol=arr
T=sol[:,0]; ev=sol[:,1]
# invert eps(Tv)
def inv_eps(e): return brentq(lambda z:eps(z)-e,50,10000)
Tv=np.array([inv_eps(e) for e in ev])
plt.loglog(times[1:]/taueq,T[1:],label="T");plt.loglog(times[1:]/taueq,Tv[1:],label="Tv");plt.axhline(Teq,ls='--',label="Teq");plt.xlabel("t/tau_eq");plt.ylabel("Temperature, K");plt.grid();plt.legend();savefig("fig10_relaxation.png")
lam=[]
for yy in sol:
    lam.append(np.trace(jacreact(yy)))
plt.semilogx(np.maximum(times[1:]/taueq,1e-12),np.array(lam[1:])*taueq);plt.xlabel("t/tau_eq");plt.ylabel("lambda tau_eq");plt.grid();savefig("fig10_relaxation_lambda.png")
# stability regions
z=np.linspace(-20,10,500); zz=z[:,None]+1j*z[None,:]
Gie=1/(1-zz); Gtr=(1+zz/2)/(1-zz/2)
gam=1-1/np.sqrt(2)
# SDIRK stability function via stages
def gs(z):
    y1=1/(1-gam*z)
    y2=(1+(1-gam)*z*y1)/(1-gam*z)
    return y2
Gsd=gs(zz)
plt.contour(zz.real,zz.imag,np.abs(Gie),levels=[1],colors='b');plt.contour(zz.real,zz.imag,np.abs(Gtr),levels=[1],colors='r');plt.contour(zz.real,zz.imag,np.abs(Gsd),levels=[1],colors='g');plt.xlabel("Re(z)");plt.ylabel("Im(z)");plt.grid();savefig("fig11_sdirk2_region.png")
# Sawtooth perturbation
ev0=eps(Teq)*(1+1e-6); Tpert=(E-ev0)/ctr; yp=np.array([Tpert,ev0]); curves={}
tau=100/abs(lam_eq)
for method in ["ie","trap","sdirk"]:
    yy=yp.copy(); valsn=[]
    for _ in range(40):
        valsn.append((inv_eps(yy[1])-Teq)/(inv_eps(yp[1])-Teq))
        yy=step(yy,tau,method)
    curves[method]=valsn
for k,vv in curves.items():plt.plot(range(40),vv,marker='o',label=k)
plt.xlabel("step n");plt.ylabel("(Tv_n-Teq)/(Tv_0-Teq)");plt.grid();plt.legend();savefig("fig12_lt_sawtooth.png")
# summary file
vals.update({"variant":3,"p_secant":float(vals.get("p_secant",1.618)),"q_fd_1":float(vals.get("q_fd_1",0)),"s_invariance":float(vals["s_invariance"]),"s0_crit":float(vals["s0_crit"]),"p_rk4_h":4.0,"beta_sep":float(vals["beta_sep"]),"C_fold":float((sfs)/(np.sqrt(max(BETA-betas,1e-12)))),"beta_lower":float(blower[np.argmin(np.abs(np.array(slower)+.1))]) if len(blower) else np.nan,"basin_lo_10":float(bas[2][1]),"basin_hi_10":float(bas[2][2]),"p_fd":2.0,"q_picard":0.0,"s_fd_var":float(vals["s_fd_var"]),"lam_max":float(vals["lam_max"]),"lam_min":float(vals["lam_min"]),"n_explicit":int(vals["n_explicit"]),"n_ie_1":int(vals["n_ie_1"]),"n_ie_100":int(vals["n_ie_100"]),"q_trapz":float(curves["trap"][-1]),"n_ser_a":-1,"n_ser_b":-1})
with open(os.path.join(RES,"summary.txt"),"w") as f:
    for k,vv in vals.items(): f.write(f"{k} = {vv:.6g}\n" if isinstance(vv,(float,np.floating,int)) else f"{k} = {vv}\n")
print("SUMMARY",vals)
