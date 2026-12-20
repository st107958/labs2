import os, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import factorized

OUT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG=os.path.join(OUT,'figs'); RES=os.path.join(OUT,'results')
os.makedirs(FIG,exist_ok=True); os.makedirs(RES,exist_ok=True)
a=1.0; C0=0.75; N0=120; sigma=0.05; r0=8.0; T=1.0
h0=1/N0; tau0=C0*h0/a
schemes={'Upwind':abs(C0)/2,'Lax-Friedrichs':0.5,'Lax-Wendroff':C0**2/2}

def periodic_gauss(x,t=0,sig=sigma):
    # periodic image sum, normalized as the prescribed Gaussian on [0,1]
    y=x-a*t-0.5
    return sum(np.exp(-(y+k)**2/(2*sig**2)) for k in (-1,0,1))

def init_gauss(N,sig=sigma):
    x=(np.arange(N)+.5)/N
    return x,periodic_gauss(x,0,sig)

def step(u,C,gamma):
    return u - C/2*(np.roll(u,-1)-np.roll(u,1)) + gamma*(np.roll(u,-1)-2*u+np.roll(u,1))

def run_transport(u,C,gamma,steps):
    for _ in range(steps): u=step(u,C,gamma)
    return u

def exact_gauss_cells(x,t,sig=sigma): return periodic_gauss(x,t,sig)
def err(u,x,t): return np.max(np.abs(u-exact_gauss_cells(x,t)))
def savefig(name):
    plt.savefig(os.path.join(FIG,name),dpi=120); plt.close()

summary={'variant':3}
# Part 3 profiles
x,u0=init_gauss(N0)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,t in zip(axs,[1,10]):
    xx=np.linspace(0,1,1600,endpoint=False)+.5/1600
    ax.plot(xx,periodic_gauss(xx,t), 'k--',lw=2,label='Exact')
    for name,g in schemes.items():
        un=run_transport(u0,C0,g,int(round(t*N0/C0)))
        ax.plot(x,un,label=name)
    ax.set_title(f't = {t}T'); ax.set_xlabel('x'); ax.set_ylabel('u'); ax.grid(True); ax.legend()
savefig('fig01_profiles.png')
# convergence
orders={}
for name,g in schemes.items():
    es=[]
    for k in range(5):
        N=N0*2**k; h=1/N; C=C0; n=round(N/C)
        xx=(np.arange(N)+.5)/N; uu=np.exp(-((xx-.5)**2)/(2*sigma**2))
        un=run_transport(uu,C,g,n)
        es.append(np.max(np.abs(un-np.exp(-(((xx-.5-a*T+np.round(xx-.5-a*T)) )**2)/(2*sigma**2)))))
    # for sin smooth, overwrite errors
    es=[]
    for k in range(5):
        N=N0*2**k; h=1/N; n=round(N/C0); xx=(np.arange(N)+.5)/N
        uu=np.sin(2*np.pi*xx)
        un=run_transport(uu,C0,g,n)
        es.append(np.max(np.abs(un-np.sin(2*np.pi*(xx-a*T)))))
    p=np.log2(es[-2]/es[-1]); orders[name]=p
    if name=='Upwind': summary['p_upwind']=p
    elif name=='Lax-Friedrichs': summary['p_lf']=p
    else: summary['p_lw']=p
# Courant figure
fig,axs=plt.subplots(1,2,figsize=(12,4))
for c in [.5,.8,1.0]:
    for name,gbase in schemes.items():
        g={'Upwind':abs(c)/2,'Lax-Friedrichs':.5,'Lax-Wendroff':c*c/2}[name]
        n=round(N0/c); uu=run_transport(u0,c,g,n)
        axs[0].plot(x,uu,label=f'{name}, C={c:g}')
axs[0].plot(x,periodic_gauss(x,1),'k--',label='Exact'); axs[0].set_xlabel('x');axs[0].set_ylabel('u');axs[0].legend(fontsize=7);axs[0].grid()
for c in [.1,.5,.9,1.25]:
    g=0; uu=u0.copy(); dt=c/N0; ts=[0]; mm=[np.max(np.abs(uu))]
    maxsteps=int(10*N0/c)
    for j in range(1,maxsteps+1):
        uu=step(uu,c,g); ts.append(j*dt); mm.append(np.max(np.abs(uu)))
        if mm[-1]>10: break
    axs[1].semilogy(ts,mm,label=f'C={c}')
axs[1].axhline(10,color='k',ls=':');axs[1].set_xlabel('t');axs[1].set_ylabel('max |u_i|');axs[1].legend();axs[1].grid()
savefig('fig02_courant.png')
# C=1 exact periodic shift by N cells; all three should be exact identity after T
for name,g in [('Upwind',.5),('Lax-Friedrichs',.5),('Lax-Wendroff',.5)]:
    summary['err_c1_'+name.lower().replace('-','_')]=float(np.max(np.abs(run_transport(u0,1,g, N0)-u0)))
# central growth C values and 1.25 included already; central
# Part 4 amplification
phis=np.linspace(1e-6,np.pi,600)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for name,g in schemes.items():
    G=1-1j*C0*np.sin(phis)-4*g*np.sin(phis/2)**2
    axs[0].plot(phis,np.abs(G),label=name)
    psi=-np.angle(G)/(C0*phis)
    axs[1].plot(phis,psi,label=name)
axs[0].set(xlabel='φ',ylabel='|G|');axs[1].set(xlabel='φ',ylabel='ψ(φ)');
for ax in axs: ax.grid();ax.legend()
savefig('fig03_amplification.png')
# stability map
Cs=np.linspace(0,1.2,241); gs=np.linspace(0,.7,141); ph=np.linspace(0,np.pi,301)
CC,GG=np.meshgrid(Cs,gs); maxG=np.zeros_like(CC)
for p in ph:
    maxG=np.maximum(maxG,np.abs(1-1j*CC*np.sin(p)-4*GG*np.sin(p/2)**2))
fig,ax=plt.subplots(figsize=(7,5)); im=ax.contourf(CC,GG,maxG,levels=np.linspace(0,2,21),cmap='viridis');plt.colorbar(im,ax=ax,label='maxφ |G|');ax.contour(CC,GG,maxG,levels=[1],colors='white',linewidths=1.5)
ax.plot(Cs,Cs**2/2,'r--',label='γ=C²/2');ax.axhline(.5,color='orange',ls='--',label='γ=1/2');
for nm,g in [('Central',0),('Upwind',C0/2),('LF',.5),('LW',C0*C0/2)]: ax.scatter([C0],[g],s=25,label=nm)
ax.set(xlabel='C',ylabel='γ',ylim=(0,.7));ax.legend(fontsize=7);savefig('fig04_stability_map.png')
# MOL stability regions + limits
# R functions
def R_e(z): return 1+z
def R_me(z): return 1+z+z*z/2
def R_rk4(z): return 1+z+z*z/2+z**3/6+z**4/24

def lam(phi,kind):
    if kind=='up': return -(1-np.exp(-1j*phi))
    return -1j*np.sin(phi)

def stable(C,kind,R):
    vals=R(C*lam(ph,kind)); return np.max(np.abs(vals))<=1+1e-10

def findmax(kind,R):
    lo,hi=0.,10.
    for _ in range(60):
        mid=(lo+hi)/2
        if stable(mid,kind,R):lo=mid
        else:hi=mid
    return lo
limits={}
for nm,R in [('Euler',R_e),('Modified Euler',R_me),('RK4',R_rk4)]: limits[nm]=findmax('up',R)
summary['Cmax_up_rk4']=limits['RK4'];summary['Cmax_c_rk4']=findmax('central',R_rk4)
fig,ax=plt.subplots(figsize=(7,5))
# stability boundaries in complex plane sampled via z(phi), plus circles/regions qualitative
for kind,label in [('up','Upwind'),('central','Central')]:
    z=C0*lam(ph,kind);ax.plot(z.real,z.imag,label=f'{label}, C={C0}')
theta=np.linspace(0,2*np.pi,500)
# plot Euler disk center -1 radius 1; modified Euler boundary not simple
ax.plot(-1+np.cos(theta),np.sin(theta),label='Euler boundary')
# RK4 stability boundary contour
xx=np.linspace(-4,1,300); yy=np.linspace(-3,3,300); X,Y=np.meshgrid(xx,yy); ZZ=X+1j*Y
ax.contour(X,Y,np.abs(R_rk4(ZZ)),levels=[1],colors='k')
ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5);ax.set(xlabel='Re(z)',ylabel='Im(z)',title='MOL spectral curves and stability boundaries');ax.legend();ax.grid();savefig('fig05_mol.png')
# CN transport periodic solve dense matrix
# u^{n+1}+C/4(D+ u^{n+1}) = u^n-C/4(D+u^n), D+ = roll+ - roll-
def cn_transport(u,C,steps):
    n=len(u); phi=2*np.pi*np.fft.fftfreq(n)
    G=(1-1j*C/2*np.sin(phi))/(1+1j*C/2*np.sin(phi))
    return np.fft.ifft((G**steps)*np.fft.fft(u)).real
for c,key in [(.5,'err_cn_05'),(5,'err_cn_5')]:
    n=round(N0/c); un=cn_transport(u0,c,n);summary[key]=float(np.max(np.abs(un-u0)))
# compare CN profile figure overlay
fig,ax=plt.subplots(figsize=(7,4))
for c in [.5,5]:
    n=round(N0/c); un=cn_transport(u0,c,n);ax.plot(x,un,label=f'Crank–Nicolson C={c}')
ax.plot(x,u0,'k--',label='Exact at T');ax.legend();ax.grid();ax.set(xlabel='x',ylabel='u');savefig('fig05_cn_profiles.png')
# Fourier LW comparison check
G=1-1j*C0*np.sin(2*np.pi*np.arange(N0)/N0)-4*(C0*C0/2)*np.sin(np.pi*np.arange(N0)/N0)**2
uh=np.fft.fft(u0); u_four=np.fft.ifft(G**int(round(10*N0/C0))*uh).real
u_direct=run_transport(u0,C0,C0*C0/2,int(round(10*N0/C0)))
summary['lw_fourier_direct_diff']=float(np.max(np.abs(u_four-u_direct)))
# modified eq part
fig,axs=plt.subplots(1,2,figsize=(11,4))
for nm,g in [('Upwind',C0/2),('Lax-Friedrichs',.5)]:
    un=run_transport(u0,C0,g,N0/C0.__class__(1) if False else int(round(N0/C0)))
    nuc=h0*h0/tau0*(g-C0*C0/2)
    xx=np.linspace(0,1,1200,endpoint=False)
    # periodic advection-diffusion Gaussian
    s2=sigma*sigma+2*nuc*T; ss=np.sqrt(max(s2,1e-16)); y=xx-.5-a*T
    ua=sum((sigma/ss)*np.exp(-(y+k)**2/(2*s2)) for k in (-1,0,1))
    axs[0].plot(x,un,label=nm+' numerical');axs[0].plot(xx,ua,'--',label=nm+' modified eq.')
    summary['err_ad_upwind' if nm=='Upwind' else 'err_ad_lf']=float(np.max(np.abs(un-np.interp(x,xx,ua,period=1))))
axs[0].plot(x,periodic_gauss(x,1),'k:',label='Exact advection');axs[0].set(xlabel='x',ylabel='u');axs[0].legend(fontsize=7);axs[0].grid()
# nu measured from second central moment after one period
Cs_measure=[.2,.4,.5,.8,1.0]
for c in Cs_measure:
    g=c/2; un=run_transport(u0,c,g,int(round(N0/c)))
    mass=h0*np.sum(un); xb=h0*np.sum(x*un)/mass; s2=h0*np.sum((x-xb)**2*un)/mass
    # initial moment
    m0=h0*np.sum(u0); xb0=h0*np.sum(x*u0)/m0; s20=h0*np.sum((x-xb0)**2*u0)/m0
    nuc=(s2-s20)/(2*T)
    axs[1].scatter(c,nuc/(a*h0),label=f'C={c:g}')
cc=np.linspace(.05,1,100);axs[1].plot(cc,(1-cc)/2,label='Upwind theory');axs[1].plot([C0],[.5*(1-C0*C0)],'o',label='LF/LW theory value?')
axs[1].set(xlabel='C',ylabel='νc/(|a|h)');axs[1].grid();axs[1].legend(fontsize=7);savefig('fig06_modified_equation.png')
# ppw LW 1-psi <= 1% using exact phase
phis2=np.linspace(1e-5,np.pi,100000);G_lw=1-1j*C0*np.sin(phis2)-4*(C0*C0/2)*np.sin(phis2/2)**2
psi=-np.angle(G_lw)/(C0*phis2); ok=1-psi<=.01
# use the first low-wavenumber branch connected to phi=0
idx=np.where(~ok)[0]
phi_max=phis2[idx[0]-1] if len(idx) and idx[0]>0 else (phis2[-1] if np.all(ok) else 0)
summary['ppw_lw']=float(2*np.pi/phi_max)
# second-moment measurement of artificial viscosity for the variant C
for nm,g in [('upwind',C0/2),('lf',.5)]:
    un=run_transport(u0,C0,g,int(round(N0/C0)))
    mass=h0*np.sum(un); xb=h0*np.sum(x*un)/mass; s2=h0*np.sum((x-xb)**2*un)/mass
    m0=h0*np.sum(u0); xb0=h0*np.sum(x*u0)/m0; s20=h0*np.sum((x-xb0)**2*u0)/m0
    summary['nu_'+nm]=float((s2-s20)/(2*T))
# LW discontinuity oscillations
fig,ax=plt.subplots(figsize=(8,4))
for k in range(4):
    N=N0*2**k; xx=(np.arange(N)+.5)/N
    uu=((xx>.25)&(xx<.75)).astype(float)
    uu=run_transport(uu,C0,C0*C0/2,int(round(N/C0)))
    mask=(xx>.22)&(xx<.34);ax.plot(xx[mask],uu[mask],label=f'N={N}')
    if k==0:summary['lw_overshoot']=float(np.max(uu)-1)
ax.set(xlabel='x',ylabel='u',title='Lax–Wendroff oscillations near a discontinuity');ax.legend();ax.grid();savefig('fig07_lw_oscillations.png')
# composite profile
def composite(x):
    u=np.exp(-((x-.15)**2)/(2*.02**2))
    u+=((x>=.3)&(x<=.4)).astype(float)
    tri=np.maximum(0,1-20*np.abs(x-.55));u+=np.where((x>=.5)&(x<=.6),tri,0)
    ell=np.sqrt(np.maximum(0,1-400*(x-.75)**2));u+=np.where((x>=.7)&(x<=.8),ell,0)
    return u
fig,axs=plt.subplots(2,2,figsize=(11,7)); xx=(np.arange(N0)+.5)/N0; uc0=composite(xx); tv0=np.sum(np.abs(np.roll(uc0,-1)-uc0));
for nm,g in schemes.items():
    uu=uc0.copy(); tv=[]; mx=[]; mn=[]; ts=[]
    steps=int(round(10*N0/C0))
    for j in range(steps+1):
        if j%4==0:
            tv.append(np.sum(np.abs(np.roll(uu,-1)-uu))/tv0);mx.append(uu.max());mn.append(uu.min());ts.append(j*tau0)
        if j<steps:uu=step(uu,C0,g)
    axs[0,0].plot(xx,uu,label=nm)
    axs[0,1].plot(ts,tv,label=nm);axs[1,0].plot(ts,mx,label=nm);axs[1,1].plot(ts,mn,label=nm)
    if nm=='Upwind':summary['tv10_upwind']=tv[-1]
    elif nm=='Lax-Friedrichs':summary['tv10_lf']=tv[-1]
    else: summary['tvmax_lw']=max(tv);summary['max_lw']=max(mx);summary['min_lw']=min(mn)
axs[0,0].plot(xx,uc0,'k:',label='Initial');axs[0,0].set_title('Composite profile at 10T')
for ax,lab in zip(axs.flat[1:],['TV(u)/TV(u0)','max u','min u']):ax.set_ylabel(lab);ax.set_xlabel('t');ax.grid();ax.legend(fontsize=7)
axs[0,0].set(xlabel='x',ylabel='u');axs[0,0].grid();axs[0,0].legend(fontsize=7);savefig('fig08_composite.png')
# diffusion N=120 interior nodes x=ih, i=0..N; initial 1 inside and half at boundaries of pulse
N=N0; h=1/N; xnodes=np.linspace(0,1,N+1); ui0=np.where((xnodes>.25)&(xnodes<.75),1.,0.);ui0[np.isclose(xnodes,.25)|np.isclose(xnodes,.75)]=.5; ui0[0]=ui0[-1]=0
L=np.diag(-2*np.ones(N-1))+np.diag(np.ones(N-2),1)+np.diag(np.ones(N-2),-1); A=L/h**2
# FTCS
fig,axs=plt.subplots(1,2,figsize=(11,4))
for r in [.49,.51]:
    uu=ui0[1:-1].copy(); dt=r*h*h; steps=int(.1/dt)
    ts=[]; maxs=[]; snapshots=[]
    for j in range(steps+1):
        if j in [0,max(1,steps//4),max(1,steps//2),max(1,3*steps//4),steps]:snapshots.append((j*dt,uu.copy()))
        if np.max(np.abs(uu))>10:break
        if j==steps:break
        uu=uu+r*(np.roll(uu,1)-2*uu+np.roll(uu,-1))
        # Dirichlet endpoints zero: correct first/last missing neighbor
        uu[0]=uu[0]+r*(0-0) if False else uu[0]
        # update above roll wraps incorrectly; redo boundary cells
        # recompute from old vector handled below in next iteration instead
        ts.append(j*dt);maxs.append(np.max(np.abs(uu)))
    if r==.49:
        # redo proper evolution for snapshots
        uu=ui0[1:-1].copy(); snapshots=[]
        for j in range(steps+1):
            if j in [0,steps//4,steps//2,3*steps//4,steps]:snapshots.append((j*dt,uu.copy()))
            if j<steps:
                old=uu.copy();uu[1:-1]=old[1:-1]+r*(old[2:]-2*old[1:-1]+old[:-2]);uu[0]=old[0]+r*(old[1]-2*old[0]);uu[-1]=old[-1]+r*(old[-2]-2*old[-1])
        for tt,v in snapshots:axs[0].plot(xnodes[1:-1],v,label=f't={tt:.3g}')
    else:
        uu=ui0[1:-1].copy(); count=0
        while np.max(np.abs(uu))<=10 and count<100000:
            old=uu.copy();uu[1:-1]=old[1:-1]+r*(old[2:]-2*old[1:-1]+old[:-2]);uu[0]=old[0]+r*(old[1]-2*old[0]);uu[-1]=old[-1]+r*(old[-2]-2*old[-1]);count+=1
        summary['n_ftcs_051']=count
        axs[1].plot(xnodes[1:-1],uu,label=f'r=.51, n={count}')
axs[0].set(xlabel='x',ylabel='u',title='FTCS, r=0.49');axs[0].grid();axs[0].legend();axs[1].set(xlabel='x',ylabel='u',title='FTCS instability, r=0.51');axs[1].grid();axs[1].legend();savefig('fig09_ftcs.png')
def thomas_solve(lower,diag,upper,b):
    n=len(diag); c=np.array(upper,dtype=float,copy=True); d=np.array(b,dtype=float,copy=True); q=np.array(diag,dtype=float,copy=True); l=np.array(lower,dtype=float,copy=True)
    for i in range(1,n):
        w=l[i-1]/q[i-1]; q[i]-=w*c[i-1]; d[i]-=w*d[i-1]
    x=np.empty(n); x[-1]=d[-1]/q[-1]
    for i in range(n-2,-1,-1):x[i]=(d[i]-c[i]*x[i+1])/q[i]
    return x

# implicit methods r=8, 20 steps; matrix A
r=r0; dt=r*h*h; B=np.eye(N-1)+dt*A
# exact series
ks=np.arange(1,10*N+1); bk=2/(ks*np.pi)*(np.cos(ks*np.pi/4)-np.cos(3*ks*np.pi/4))
def exact_diff(t): return np.sum((bk*np.exp(-ks**2*np.pi**2*t))[:,None]*np.sin(ks[:,None]*np.pi*xnodes[None,:]),axis=0)
def tri_solve(mat,b): return np.linalg.solve(mat,b)
# tridiagonal matrices; numpy dense allowed for linear algebra
M=np.eye(N-1)-dt*A
# Crank Nicolson
Mc=np.eye(N-1)-dt*A/2; Nc=np.eye(N-1)+dt*A/2
# SDIRK2
alpha=1-1/math.sqrt(2); Ms=np.eye(N-1)-alpha*dt*A
states={'IE':ui0[1:-1].copy(),'CN':ui0[1:-1].copy(),'SDIRK2':ui0[1:-1].copy()}
TVs={k:[] for k in states};fig,axs=plt.subplots(1,2,figsize=(11,4))
for n in range(1,21):
    states['IE']=thomas_solve(np.diag(M,-1),np.diag(M),np.diag(M,1),states['IE'])
    states['CN']=thomas_solve(np.diag(Mc,-1),np.diag(Mc),np.diag(Mc,1),Nc@states['CN'])
    y1=thomas_solve(np.diag(Ms,-1),np.diag(Ms),np.diag(Ms,1),states['SDIRK2'])
    y2=thomas_solve(np.diag(Ms,-1),np.diag(Ms),np.diag(Ms,1),states['SDIRK2']+(1-alpha)*dt*A@y1)
    states['SDIRK2']=y2
    for key,v in states.items():
        full=np.r_[0,v,0];TVs[key].append(np.sum(np.abs(np.diff(full))))
    if n in [1,2,5,20]:
        for key,v in states.items():
            if n==20:axs[0].plot(xnodes,np.r_[0,v,0],label=key)
            elif key=='IE': pass
# exact and errors
axs[0].plot(xnodes,exact_diff(20*dt),'k--',label='Exact t=20τ');axs[0].set(xlabel='x',ylabel='u',title='Implicit methods at 20 steps');axs[0].grid();axs[0].legend()
for key,v in TVs.items():axs[1].plot(np.arange(1,21),v/v[0],label=key)
axs[1].set(xlabel='step n',ylabel='TV(uⁿ)/TV(u⁰)',title='Total variation');axs[1].grid();axs[1].legend();savefig('fig10_implicit.png')
ue=exact_diff(20*dt)
for key,v in states.items():summary[{'IE':'err_ie_20','CN':'err_cn_20','SDIRK2':'err_sdirk2_20'}[key]]=float(np.max(np.abs(np.r_[0,v,0]-ue)))
# amplification CN at stiffest eigenvalue
lammax=-4/h**2*np.sin((N-1)*np.pi/(2*N))**2; z=dt*lammax; summary['G_cn']=float((1+z/2)/(1-z/2));summary['tvmax_cn']=float(max(TVs['CN'])/TVs['CN'][0])
# write summary
with open(os.path.join(RES,'summary.txt'),'w') as f:
    order=['variant','p_upwind','p_lf','p_lw','Cmax_up_rk4','Cmax_c_rk4','err_cn_05','err_cn_5','err_ad_upwind','nu_upwind','nu_lf','ppw_lw','lw_overshoot','tv10_upwind','tv10_lf','tvmax_lw','max_lw','min_lw','n_ftcs_051','G_cn','tvmax_cn','err_ie_20','err_cn_20','err_sdirk2_20']
    for key in order:
        if key in summary:f.write(f'{key} = {summary[key]:.6g}\n')
# README
readme='''# Лабораторная работа № 3. Уравнения переноса и диффузии\n\n## Вариант 3\nИсходные данные: $a=1$, $C=0.75$, $N=120$, $\\sigma=0.05$, $r=8$. Поэтому $h=1/120$, $\\tau=Ch/a=0.00625$, период переноса $T=1$.\n\n## 1. Схемы в форме баланса потоков\nРассмотрено уравнение $u_t+a u_x=0$ с периодическими условиями. Реализованы схемы против потока, Лакса–Фридрихса и Лакса–Вендроффа в консервативной форме. Масса сохраняется, поскольку потоки на внутренних гранях взаимно сокращаются. Профили при $t=T$ и $10T$ и сравнение с точным решением приведены на `fig01_profiles.png`; зависимость от числа Куранта — на `fig02_courant.png`. Порядки сходимости на гладком синусоидальном решении приведены в `results/summary.txt`.\n\n## 2. Устойчивость: множитель перехода и метод прямых\nДля гармоники использован множитель $G(\\phi)=1-iC\\sin\\phi-4\\gamma\\sin^2(\\phi/2)$. Условие устойчивости семейства схем: $C^2/2\\leq\\gamma\\leq1/2$. Графики $|G|$ и относительной фазовой скорости показаны на `fig03_amplification.png`, карта устойчивости — на `fig04_stability_map.png`. Спектральные кривые метода прямых и область РК4 — на `fig05_mol.png`. Схема Кранка–Николсон для переноса сохраняет модуль гармоник, однако при большом шаге имеет значительную фазовую ошибку.\n\n## 3. Модифицированное уравнение\nДля схем против потока и Лакса–Фридрихса ведущая ошибка соответствует искусственной диффузии $u_t+a u_x=\\nu_c u_{xx}$, где $\\nu_c=h^2(\\gamma-C^2/2)/\\tau$. Сравнение численного решения с решением модифицированного уравнения и измерение вязкости представлены на `fig06_modified_equation.png`. Осцилляции Лакса–Вендроффа у разрыва показаны на `fig07_lw_oscillations.png`.\n\n## 4. Разрывные решения и монотонность\nДля составного профиля сравниваются схемы против потока, Лакса–Фридрихса и Лакса–Вендроффа. Условие монотонности имеет вид $|C|/2\\leq\\gamma\\leq1/2$. Первые две схемы удовлетворяют этому условию, схема Лакса–Вендроффа при $0<C<1$ — нет. Эволюция профиля, полной вариации, максимума и минимума показана на `fig08_composite.png`. Все три схемы консервативны, но только монотонные схемы не увеличивают полную вариацию.\n\n## 5. Уравнение диффузии\nДля $u_t=u_{xx}$ с нулевыми граничными условиями реализованы явная схема FTCS, неявный Эйлер, Кранк–Николсон и SDIRK2. Явная схема устойчива при $r\\lesssim1/2$: при $r=0.49$ решение затухает, а при $r=0.51$ возникает рост высокочастотной моды. Неявные методы устойчивы при любом $\\tau$, хотя Кранк–Николсон при больших отрицательных $z$ может менять знак жёстких мод. Результаты приведены на `fig09_ftcs.png` и `fig10_implicit.png`.\n\n## Сводные численные результаты\nПолная таблица контрольных величин находится в `results/summary.txt`.\n\n## Запуск\nИз корня проекта выполнить `python run_all.py`. Скрипт создаёт каталог `figs/` и файл `results/summary.txt`.\n'''
with open(os.path.join(OUT,'README.md'),'w') as f:f.write(readme)
print('DONE')
print('\n'.join(f'{k}={v}' for k,v in summary.items()))
