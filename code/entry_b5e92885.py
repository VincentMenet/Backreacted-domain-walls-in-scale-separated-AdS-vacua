
import numpy as np, sympy as sp, time, sys
from scipy.integrate import solve_bvp
from scipy.linalg import eigh
t0=time.time()
t1,t2,t3,u,b1,b2,b3,xi=syms=sp.symbols('t1 t2 t3 u b1 b2 b3 xi',real=True)
eps_s,lam_s=sp.symbols('eps lam',positive=True)
T1,T2,T3,U=sp.symbols('T1 T2 T3 U')
sub={T1:b1+sp.I*t1,T2:b2+sp.I*t2,T3:b3+sp.I*t3,U:xi+sp.I*u}
eK=1/(8*t1*t2*t3*u**4)
def abs2(z):
    z=sp.expand(z.subs(sub)); return sp.re(z)**2+sp.im(z)**2
def Vof(W):
    tt=[t1,t2,t3]; TT=[T1,T2,T3]
    s=0
    for ti,Ti in zip(tt,TT):
        s+=4*ti**2*abs2(sp.diff(W,Ti)+sp.I/(2*ti)*W)
    s+=u**2*abs2(sp.diff(W,U)+2*sp.I/u*W)
    s-=3*abs2(W)
    return eK*s
Wout=T1*T2*T3-sp.Rational(3,5)*(T1+T2+T3)-sp.Rational(8,5)*U
Win=Wout+eps_s*(lam_s+T2)*(1/lam_s+T3)
Vout_s=Vof(Wout); Vin_s=Vof(Win)
Tm_s=2*sp.sqrt(eK)*eps_s*sp.sqrt(((lam_s+b2)**2+t2**2)*((1/lam_s+b3)**2+t3**2))
Hn=np.sqrt(2)/5
Pn=np.array([1,1,1,1,0,0,0,0.])
def Gdiag(phi):
    return np.array([1/(2*phi[0]**2),1/(2*phi[1]**2),1/(2*phi[2]**2),2/phi[3]**2]*2)
Hs=sp.hessian(Vout_s,syms).subs(dict(zip(syms,[1,1,1,1,0,0,0,0])))
M=np.array(Hs.evalf(30),dtype=float)
GP=np.diag(Gdiag(Pn))
nu,E=eigh(M,GP)
mu=nu/Hn**2
print('V_out(P)=',float(Vout_s.subs(dict(zip(syms,[1,1,1,1,0,0,0,0])))),' -3H^2=',-3*Hn**2)
print('mu_k=',mu)
iT=[k for k in range(8) if mu[k]<0]; assert len(iT)==1
eT=E[:,iT[0]].copy()
if eT[4]>0: eT=-eT
print('e_T=',eT)
im=[k for k in range(8) if mu[k]>0]
Em=E[:,im]; Dp=1.5+np.sqrt(2.25+mu[im])
print('Dplus=',Dp)
PROJ=(Em.T@GP)
eTG=eT@GP

def make(lam,eps):
    sb={eps_s:sp.Float(eps),lam_s:sp.Float(lam)}
    Vin=Vin_s.subs(sb)
    f_out=sp.lambdify(syms,[Vout_s]+[sp.diff(Vout_s,s) for s in syms],'numpy',cse=True)
    f_in=sp.lambdify(syms,[Vin]+[sp.diff(Vin,s) for s in syms],'numpy',cse=True)
    Tm=Tm_s.subs(sb)
    f_T=sp.lambdify(syms,[Tm]+[sp.diff(Tm,s) for s in syms],'numpy',cse=True)
    return f_in,f_out,f_T
def ev(f,phi):
    r=f(*phi); shp=np.shape(phi[0])
    V=np.broadcast_to(r[0],shp); g=np.array([np.broadcast_to(x,shp) for x in r[1:]],dtype=float)
    return V,g
def region(phi,pi,a,f):
    V,g=ev(f,phi)
    G=Gdiag(phi)
    kin=0.5*np.sum(G*pi**2,axis=0)
    ap=np.sqrt(1+a**2*(kin-V)/3)
    fr=3*ap/a
    d=np.empty_like(pi)
    for i in range(3):
        ti=phi[i]
        d[i]=(pi[i]**2-pi[4+i]**2)/ti-fr*pi[i]+2*ti**2*g[i]
        d[4+i]=2*pi[i]*pi[4+i]/ti-fr*pi[4+i]+2*ti**2*g[4+i]
    uu=phi[3]
    d[3]=(pi[3]**2-pi[7]**2)/uu-fr*pi[3]+uu**2/2*g[3]
    d[7]=2*pi[3]*pi[7]/uu-fr*pi[7]+uu**2/2*g[7]
    return pi,d,ap
def apfun(phi,pi,a,f):
    V,g=ev(f,phi); G=Gdiag(phi)
    return np.sqrt(1+a**2*(0.5*np.sum(G*pi**2,axis=0)-V)/3)

def solve_family(lam,eps,rwH_list,tol=1e-8,max_nodes=100000):
    f_in,f_out,f_T=make(lam,eps)
    x2=1-5*eps/(3*lam); x3=1-5*eps*lam/3
    D=np.array([np.sqrt(x2*x3),np.sqrt(x3/x2),np.sqrt(x2/x3),np.sqrt(x2*x3),-eps,0,0,eps])
    VD,gD=ev(f_in,D); print('\n===== lam=%g eps=%g ====='%(lam,eps)); print('D=',D,' max|gradV_in(D)|=',np.abs(gD).max()); Hd=np.sqrt(-VD/3)
    print('Hd=',Hd,' H=',Hn)
    rho0=0.05
    psi0=np.arcsin(5*eps/7); c0,s0=np.cos(psi0),np.sin(psi0)
    phiw0=np.array([c0,c0,c0,c0,-s0,-s0,-s0,s0])
    dT=eTG@(D-Pn)
    cc=4*np.sqrt(14)*lam/(21*(1+lam**2))
    results=[]; prev=None
    for rwH in rwH_list:
        rw=rwH/Hn; rmax=rw+4.5/Hn; L1=rw-rho0; L2=rmax-rw
        def fun(s,y):
            p1,d1,ap1=region(y[0:8],y[8:16],y[16],f_in)
            p2,d2,ap2=region(y[17:25],y[25:33],y[33],f_out)
            return np.vstack([L1*p1,L1*d1,L1*ap1[None],L2*p2,L2*d2,L2*ap2[None]])
        def bc(ya,yb):
            phc,pic,ac=ya[0:8],ya[8:16],ya[16]
            phwi,piwi,awi=yb[0:8],yb[8:16],yb[16]
            phwe,piwe,awe=ya[17:25],ya[25:33],ya[33]
            pho,pio=yb[17:25],yb[25:33]
            Vc,gc=ev(f_in,phc)
            r1=pic-rho0/4*gc/Gdiag(phc)
            r2=ac-rho0*(1-Vc*rho0**2/18)
            r3=phwe-phwi
            Tw,gT=ev(f_T,phwi)
            r4=piwe-piwi-gT/Gdiag(phwi)
            r5=awe-awi
            r6=apfun(phwi,piwi,awi,f_in)-apfun(phwe,piwe,awe,f_out)-Tw/2*awi
            r7=PROJ@pio+Dp*Hn*(PROJ@(pho-Pn))
            return np.concatenate([r1,[r2],r3,r4,[r5],[r6],r7])
        if prev is None:
            N=400
            z=np.linspace(-1,1,N); k=2.5
            s=0.5*(1+np.tanh(k*z)/np.tanh(k)); s[0]=0; s[-1]=1
            y=np.zeros((34,N))
            r_in=rho0+L1*s; r_ex=rw+L2*s
            e1=np.exp(3*Hn*(r_in-rw)); e2=np.exp(-2*Hn*(r_ex-rw))
            y[0:8]=D[:,None]+(phiw0-D)[:,None]*e1
            y[8:16]=(phiw0-D)[:,None]*3*Hn*e1
            y[16]=np.sinh(Hd*r_in)/Hd
            aw=np.sinh(Hd*rw)/Hd
            y[17:25]=Pn[:,None]+(phiw0-Pn)[:,None]*e2
            y[25:33]=-(phiw0-Pn)[:,None]*2*Hn*e2
            y[33]=np.sinh(Hn*(r_ex-rw)+np.arcsinh(Hn*aw))/Hn
        else:
            s,y=prev   # same y(s) on the rescaled intervals
        tt=time.time()
        sol=solve_bvp(fun,bc,s,y,tol=tol,max_nodes=max_nodes,verbose=0)
        el=time.time()-tt
        rms=sol.rms_residuals.max()
        print(f'--- lam={lam} eps={eps} rho_w*H={rwH}: status={sol.status} ({sol.message}) niter={sol.niter} nodes={sol.x.size} max_rms={rms:.3e} time={el:.1f}s',flush=True)
        conv=(sol.status==0)
        res=dict(lam=lam,eps=eps,rwH=rwH,status=sol.status,rms=rms,nodes=sol.x.size,conv=conv)
        if conv:
            prev=(sol.x,sol.y)
            ya=sol.y[:,0]; yb=sol.y[:,-1]
            bcr=bc(ya,yb)
            phc=ya[0:8]; phw=yb[0:8]; aw=yb[16]
            X=Hn*aw
            GD=Gdiag(D)
            dc=phc-D
            res.update(X=X,phi_c=phc,dphi_c=dc,normD=np.sqrt(np.sum(GD*dc**2)),phi_w=phw,dT=dT,
              cTc=eTG@(phc-Pn),cTw=eTG@(phw-Pn))
            res['C']=res['cTc']-dT; res['gamma']=res['cTw']-dT
            res['israel']=bcr[26]; res['junc']=np.abs(bcr[9:26]).max(); res['centre']=np.abs(bcr[0:9]).max(); res['outer']=np.abs(bcr[27:]).max()
            sg=np.linspace(1/Hn/L2,3.5/Hn/L2,600)   # dense uniform rho grid in [rw+1/H, rw+3.5/H]
            yy=sol.sol(sg)
            x=Hn*yy[33]; cT=eTG@(yy[17:25]-Pn[:,None])
            sq=np.sqrt(1+x**2); F=np.vstack([2/(1+sq),2/(sq-1)]).T
            co,_,_,_=np.linalg.lstsq(F,cT,rcond=None)
            A,B=co; fr=np.sqrt(np.mean((F@co-cT)**2))
            mk=(sol.x>=sg[0])&(sol.x<=sg[-1])
            xm=Hn*sol.y[33,mk]; cm=eTG@(sol.y[17:25,mk]-Pn[:,None]); sm=np.sqrt(1+xm**2)
            Fm=np.vstack([2/(1+sm),2/(sm-1)]).T; com,_,_,_=np.linalg.lstsq(Fm,cm,rcond=None)
            res.update(A=A,B=B,alpha=2*(A+B),beta=2*(B-A),fitrms=fr,ratio=2*(B-A)/(2*(A+B))**2,
               alpha_m=2*(com[0]+com[1]),beta_m=2*(com[1]-com[0]),nfitnodes=int(mk.sum()),
               invX2=1/X**2,cgamma=cc*res['gamma'],
               alpha_lin=2*res['C']+2*dT*(np.sqrt(1+X**2)-X),
               beta_lin=2*dT*(X*np.sqrt(1+X**2)-X**2/2-1)-2*res['C'],
               relfit=fr/np.abs(cT).max())
            np.set_printoptions(precision=10,linewidth=200)
            print(' X=H a_w =',X)
            print(' phi(rho0)   =',phc)
            print(' phi(rho0)-D =',dc,' |.|_GD=',res['normD'])
            print(' phi_w       =',phw)
            print(f" dT={dT:.10f} cT_center={res['cTc']:.10f} cT_wall={res['cTw']:.10f} C_num={res['C']:.6e} gamma_num={res['gamma']:.6e}")
            print(f" Israel res={res['israel']:.2e} max junction res={res['junc']:.2e} centre bc res={res['centre']:.2e} outer bc res={res['outer']:.2e}")
            print(f" fit: A={A:.8e} B={B:.8e} alpha={res['alpha']:.8e} beta={res['beta']:.8e} fit_rms={fr:.2e} (rel {res['relfit']:.1e}) beta/alpha^2={res['ratio']:.6f}; mesh-node fit ({res['nfitnodes']} nodes): alpha={res['alpha_m']:.8e} beta={res['beta_m']:.8e}")
            print(f" compare: 1/X^2={res['invX2']:.6e} c*gamma={res['cgamma']:.6e} alpha_lin={res['alpha_lin']:.6e} beta_lin={res['beta_lin']:.6e}",flush=True)
        else:
            print('  NOT CONVERGED; keeping previous guess for next step')
        results.append(res)
    return results
def table(results):
    print('\nTABLE lam=%g eps=%g'%(results[0]['lam'],results[0]['eps']))
    print('%6s %3s %9s %9s %12s %12s %12s %12s %12s %12s %10s %12s %12s %12s %12s %9s'%('rwH','st','rms','X','C_num','gamma_num','alpha','beta','beta/a^2','fit_rms','1/X^2','c*gamma','alpha_lin','beta_lin','|dphi_c|_GD','Israel'))
    for r in results:
        if r['conv']:
            print('%6.2f %3d %9.2e %9.5f %12.5e %12.5e %12.5e %12.5e %12.5f %12.2e %10.5e %12.5e %12.5e %12.5e %12.5e %9.1e'%(r['rwH'],r['status'],r['rms'],r['X'],r['C'],r['gamma'],r['alpha'],r['beta'],r['ratio'],r['fitrms'],r['invX2'],r['cgamma'],r['alpha_lin'],r['beta_lin'],r['normD'],r['israel']))
        else:
            print('%6.2f %3d %9.2e  NOT CONVERGED'%(r['rwH'],r['status'],r['rms']))
    cv=[r for r in results if r['conv']]
    found=False
    for r1,r2 in zip(cv[:-1],cv[1:]):
        if r1['beta']*r2['beta']<0:
            X0=r1['X']-r1['beta']*(r2['X']-r1['X'])/(r2['beta']-r1['beta'])
            w0=r1['rwH']-r1['beta']*(r2['rwH']-r1['rwH'])/(r2['beta']-r1['beta'])
            print('beta changes sign between rho_w*H=%g (beta=%.4e, X=%.4f) and %g (beta=%.4e, X=%.4f): linear interp X(beta=0)=%.4f, rho_w*H=%.4f'%(r1['rwH'],r1['beta'],r1['X'],r2['rwH'],r2['beta'],r2['X'],X0,w0)); found=True
    if not found: print('no sign change of beta among converged solutions; betas:',[ (r['rwH'],r['beta']) for r in cv])
    if len(cv)>=3:
        Xs=np.array([r['X'] for r in cv]); bs=np.array([r['beta'] for r in cv])
        o=np.argsort(Xs)
        from scipy.interpolate import PchipInterpolator
        from scipy.optimize import brentq
        p=PchipInterpolator(Xs[o],bs[o])
        for i in range(len(o)-1):
            a_,b_=Xs[o][i],Xs[o][i+1]
            if p(a_)*p(b_)<0: print('  PCHIP interp root X(beta=0)=%.4f'%brentq(p,a_,b_))
print('setup time',time.time()-t0,flush=True)
R1=solve_family(1.0,0.02,[3.2,2.8,2.5,2.2,1.9,1.6,1.3])
R2=solve_family(2.0,0.04,[2.6,2.2,1.8])
table(R1)
table(R2)
print('total time',time.time()-t0)
