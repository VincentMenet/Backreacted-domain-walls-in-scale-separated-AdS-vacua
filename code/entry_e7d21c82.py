
import io, contextlib, sys, gc
script = r'''
import numpy as np, sympy as sp, time, sys, warnings, gc
from scipy.integrate import solve_bvp
from scipy.linalg import eigh
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
np.set_printoptions(linewidth=200)
t00=time.time()
EPS=0.02
lam=sp.Integer(1); eps=sp.Rational(1,50)
t1,t2,t3,u,b1,b2,b3,xi=sp.symbols('t1 t2 t3 u b1 b2 b3 xi',real=True)
q=[t1,t2,t3,u,b1,b2,b3,xi]
p=list(sp.symbols('p1:9',real=True)); a=sp.Symbol('a',positive=True)
T1s,T2s,T3s,Us=sp.symbols('T1s T2s T3s Us')
sub={T1s:b1+sp.I*t1,T2s:b2+sp.I*t2,T3s:b3+sp.I*t3,Us:xi+sp.I*u}
def abs2(z):
    re,im=sp.expand(z).as_real_imag(); return re**2+im**2
eK=1/(8*t1*t2*t3*u**4)
def Vof(W):
    Wv=W.subs(sub); tot=0
    for Ts,ti in zip([T1s,T2s,T3s],[t1,t2,t3]):
        tot+=abs2(2*ti*sp.diff(W,Ts).subs(sub)+sp.I*Wv)      # 4 t^2 |W_T + i W/(2t)|^2
    tot+=abs2(u*sp.diff(W,Us).subs(sub)+2*sp.I*Wv)             # u^2 |W_U + 2i W/u|^2
    tot-=3*abs2(Wv)
    return eK*tot
Wout=T1s*T2s*T3s-sp.Rational(3,5)*(T1s+T2s+T3s)-sp.Rational(8,5)*Us
Win=Wout+eps*(lam+T2s)*(1/lam+T3s)
Vout=Vof(Wout); Vin=Vof(Win)
Tm=2*sp.sqrt(eK)*eps*sp.sqrt(abs2((lam+T2s).subs(sub)))*sp.sqrt(abs2((1/lam+T3s).subs(sub)))
g=[1/(2*t1**2),1/(2*t2**2),1/(2*t3**2),2/u**2,1/(2*t1**2),1/(2*t2**2),1/(2*t3**2),2/u**2]
def rhs(V):   # Euler-Lagrange eqs of a^3(1/2 G phi' phi' + V); state (phi[8],phi'[8],a,Ia)
    K=sum(g[i]*p[i]**2 for i in range(8))/2
    ap=sp.sqrt(1+a**2/3*(K-V))
    f=list(p)
    for i in range(8):
        e=sp.diff(V,q[i])+sum(sp.diff(g[j],q[i])*p[j]**2 for j in range(8))/2-sum(sp.diff(g[i],q[k])*p[k]*p[i] for k in range(8))
        f.append(e/g[i]-3*ap/a*p[i])
    f.append(ap); f.append(a)
    return f
vars17=q+p+[a]
def build(V):
    f=rhs(V)
    F=sp.lambdify(vars17,f,modules='numpy',cse=True)
    ent=[];idx=[]
    for i in range(18):
        for j in range(17):
            d=sp.diff(f[i],vars17[j])
            if d!=0: ent.append(d); idx.append((i,j))
    J=sp.lambdify(vars17,ent,modules='numpy',cse=True)
    return F,J,idx
F_in,J_in,idx_in=build(Vin); F_out,J_out,idx_out=build(Vout)
Vin_f=sp.lambdify(q,Vin,'numpy',cse=True); Vout_f=sp.lambdify(q,Vout,'numpy',cse=True)
gVin_f=sp.lambdify(q,[sp.diff(Vin,x) for x in q],'numpy',cse=True)
HVin_f=sp.lambdify(q,sp.hessian(Vin,q),'numpy',cse=True)
HVout_f=sp.lambdify(q,sp.hessian(Vout,q),'numpy',cse=True)
Tm_f=sp.lambdify(q,Tm,'numpy',cse=True); dTm_f=sp.lambdify(q,[sp.diff(Tm,x) for x in q],'numpy',cse=True)
def Gd(phi):
    return np.array([1/(2*phi[0]**2),1/(2*phi[1]**2),1/(2*phi[2]**2),2/phi[3]**2,1/(2*phi[0]**2),1/(2*phi[1]**2),1/(2*phi[2]**2),2/phi[3]**2])
P=np.array([1.,1,1,1,0,0,0,0]); H=np.sqrt(2)/5
print('symbolic build time %.1fs'%(time.time()-t00))
print('V_out(P)=',Vout_f(*P))
D=P.copy()
for it in range(50):
    dx=np.linalg.solve(np.array(HVin_f(*D),float),-np.array(gVin_f(*D),float)); D=D+dx
    if np.max(np.abs(dx))<1e-15: break
Hd=np.sqrt(-Vin_f(*D)/3)
print('Daughter D=',D,' V_in(D)=',Vin_f(*D),' Hd=',Hd,' |grad|=',np.max(np.abs(gVin_f(*D))))
Gp=np.diag(Gd(P)); Mh=np.array(HVout_f(*P),float)
mu,ev=eigh(Mh,Gp); mu=mu/H**2
print('mu_k =',mu)
eT=np.array([0,0,0,0,-1,-1,-1,1.])/np.sqrt(3.5)
kT=int(np.argmin(mu)); print('tachyon eigvec overlap with e_T:',eT@Gp@ev[:,kT])
pos=[k for k in range(8) if mu[k]>0]; Epos=ev[:,pos].T@Gp; Dl=1.5+np.sqrt(2.25+mu[pos])
wT=eT@Gp; phiT_D=wT@(D-P); print('phiT(D)=',phiT_D)
print('--- AdS sanity check of s formula (a=sinh(H rho)/H, phi=P, M=0) ---')
for r in [4,6,8]:
    ac=np.sinh(r)/H; apc=np.sqrt(1+ac**2*H**2); E=1/(apc+H*ac); Ia=(np.cosh(r)-1)/H**2
    print('  H*rho_c=%d  s=%.6e  (expected -(3/2)exp(-r)=%.6e)'%(r,2*H**2*(-ac**2*E-Ia+3*ac/(2*H))-2,-1.5*np.exp(-r)))
rho0=1e-3
def out_quant(yo):
    ph=yo[0:8]; pp=yo[8:16]; ac=yo[16]; Ia=yo[17]; x=H*ac; sq=np.sqrt(1+x*x)
    fT=wT@(ph-P); fTp=wT@pp
    beta=-(x*x+2)*fT-sq*x*fTp/H; alpha=x*fTp/H+2*sq*fT
    hdiff=(0.5*np.sum(Gd(ph)*pp**2)-Vout_f(*ph))/3-H**2
    apc=np.sqrt(1+ac**2*(hdiff+H**2)); E=(1+ac**2*hdiff)/(apc+H*ac)
    s0=2*H**2*(-ac**2*E-Ia+3*ac/(2*H)+(H/4)*ac**3*fT**2)-2
    return x,alpha,beta,s0
# folded coordinate sig in [0,1]: inside rho=rho_w-sig*(rho_w-rho0), outside rho=rho_w+sig*L_out; wall at sig=0 for both regions
def make(Hrw,HL,family):
    rw=Hrw/H; Lin=rw-rho0; Lout=HL/H
    def fun(s,y):
        fi=np.array(np.broadcast_arrays(*F_in(*y[:17])));fo=np.array(np.broadcast_arrays(*F_out(*y[18:35])))
        return np.vstack([-Lin*fi,Lout*fo])
    def jac(s,y):
        m=y.shape[1]; Jm=np.zeros((36,36,m))
        for (i,j),v in zip(idx_in,J_in(*y[:17])): Jm[i,j]=-Lin*v
        for (i,j),v in zip(idx_out,J_out(*y[18:35])): Jm[18+i,18+j]=Lout*v
        return Jm
    def Mfun(ya):
        phw=ya[0:8]; pin=ya[8:16]; pout=ya[26:34]; aw=ya[16]
        api=np.sqrt(1+aw**2/3*(0.5*np.sum(Gd(phw)*pin**2)-Vin_f(*phw)))
        apo=np.sqrt(1+ya[34]**2/3*(0.5*np.sum(Gd(ya[18:26])*pout**2)-Vout_f(*ya[18:26])))
        return apo-api+Tm_f(*phw)/2*aw
    def bc(ya,yb):
        r=np.zeros(36); phw=ya[0:8]
        r[0:8]=ya[18:26]-ya[0:8]
        r[8:16]=Gd(phw)*(ya[26:34]-ya[8:16])-np.array(dTm_f(*phw))
        r[16]=ya[34]-ya[16]; r[17]=ya[35]-ya[17]
        phc=yb[0:8]
        r[18:26]=yb[8:16]-(rho0/4)*np.array(gVin_f(*phc))/Gd(phc)
        r[26]=yb[16]-rho0; r[27]=yb[17]-rho0**2/2
        r[28:35]=Epos@yb[26:34]+Dl*H*(Epos@(yb[18:26]-P))
        r[35]=Mfun(ya) if family=='A' else out_quant(yb[18:36])[2]
        return r
    return fun,jac,bc,Mfun
def guess(Hrw,HL,alg,s):
    rw=Hrw/H; Lin=rw-rho0; Lout=HL/H
    y=np.zeros((36,s.size))
    rho=rw-s*Lin; ai=np.sinh(Hd*rho)/Hd; api=np.cosh(Hd*rho); x=H*ai; sq=np.sqrt(1+x*x)
    y[0:8]=D[:,None]+eT[:,None]*alg/(sq+1)
    y[8:16]=eT[:,None]*(-alg*x*H*api/(sq*(sq+1)**2))
    y[16]=ai; y[17]=(np.cosh(Hd*rho)-1)/Hd**2
    aw=np.sinh(Hd*rw)/Hd; Iw=(np.cosh(Hd*rw)-1)/Hd**2
    arg0=np.arcsinh(H*aw); arg=H*s*Lout+arg0
    ao=np.sinh(arg)/H; apo=np.cosh(arg); x=H*ao; sq=np.sqrt(1+x*x)
    psiw=np.arcsin(5*EPS/7); psi=np.arctan(np.tan(psiw)*(aw/ao)**2); dpsi=-2*np.sin(psi)*np.cos(psi)*apo/ao
    tach=alg/(sq+1); dtach=-alg*x*H*apo/(sq*(sq+1)**2)
    for i in range(4): y[18+i]=np.cos(psi); y[26+i]=-np.sin(psi)*dpsi
    for i in range(4,7): y[18+i]=-np.sin(psi)+eT[i]*tach; y[26+i]=-np.cos(psi)*dpsi+eT[i]*dtach
    y[25]=np.sin(psi)+eT[7]*tach; y[33]=np.cos(psi)*dpsi+eT[7]*dtach
    y[34]=ao; y[35]=Iw+(np.cosh(arg)-np.cosh(arg0))/H**2
    return y
def mesh0():
    return np.unique(np.concatenate([[0],np.geomspace(2e-4,0.15,80),np.linspace(0.15,0.9,120)[1:],1-np.geomspace(0.1,1e-3,30)[1:],[1.0]]))
def transform(s,y,Hrw_old,Hrw_new):
    y=y.copy(); ro=Hrw_old/H; rn=Hrw_new/H
    rho_o=ro-s*(ro-rho0); rho_n=rn-s*(rn-rho0)
    fac=np.sinh(Hd*rho_n)/np.sinh(Hd*rho_o); r=fac[0]
    Iw_o=y[17,0]
    y[8:16]*=(ro-rho0)/(rn-rho0); y[16]*=fac; y[17]*=(np.cosh(Hd*rho_n)-1)/(np.cosh(Hd*rho_o)-1)
    y[34]*=r; y[35]=y[17,0]+(y[35]-Iw_o)*r
    return y
DEL=np.array([0,0.5,1.0,1.5,2.0])
def run(Hrw,family,s_init,y_init,HL=5.0,tols=(1e-4,1e-6,1e-8),verbose=True,label='',max_nodes=200000):
    fun,jac,bc,Mfun=make(Hrw,HL,family)
    s=s_init; y=y_init; sol=None; reached=None; last=None
    t0=time.time()
    for tol in tols:
        so=solve_bvp(fun,bc,s,y,fun_jac=jac,tol=tol,max_nodes=max_nodes,verbose=0)
        last=(tol,so.status,so.message)
        if so.status==0: sol=so; s=so.x; y=so.y; reached=tol
        else: break
    res=dict(Hrw=Hrw,family=family,HL=HL,converged=(sol is not None and reached==tols[-1]),tol=reached,last=last,sol=sol)
    if sol is None:
        if verbose: print('RUN %s family %s H*rho_w=%.3f: NOT CONVERGED: %s'%(label,family,Hrw,str(last)))
        return res
    ya=sol.y[:,0]; yb=sol.y[:,-1]
    aw=ya[16]; M=Mfun(ya); Tw=Tm_f(*ya[0:8])
    res.update(rms=sol.rms_residuals.max(),nodes=sol.x.size,bcres=np.max(np.abs(bc(ya,yb))),X=H*aw,
               dphiT_c=wT@(yb[0:8]-P)-phiT_D,phiT_w=wT@(ya[0:8]-P),M=M,Mratio=M/(Tw*aw/2),Tw=Tw)
    cut=[]
    for d in DEL:
        yc=sol.sol(1-d/HL)[18:36]; x,al,be,s0=out_quant(yc); cut.append((x,al,be,s0+2*H**2*aw**2*M))
    cut=np.array(cut); res['cut']=cut
    ix=1/cut[1:,0]
    ext=[np.polyfit(ix,cut[1:,k],1)[1] for k in (1,2,3)]
    ext2=[np.polyfit(ix[:2],cut[1:3,k],1)[1] for k in (1,2,3)]
    res.update(alpha=ext[0],beta=ext[1],s=ext[2],ext2=ext2)
    if verbose:
        print('RUN %s family %s  H*rho_w=%.3f  H*rho_max=%.3f : converged=%s (tol reached %s; last stage %s)  max rms resid=%.3e  nodes=%d  max|BC resid|=%.3e  time=%.1fs'%(label,family,Hrw,Hrw+HL,res['converged'],reached,str(last[:2]),res['rms'],res['nodes'],res['bcres'],time.time()-t0))
        print('    X=H*a_w=%.8f   phiT(centre)-phiT(D)=%.8f   phiT(wall)=%.8f   M=%.6e   M/(Tm*a_w/2)=%.6e   Tm(phi_w)=%.8f'%(res['X'],res['dphiT_c'],res['phiT_w'],M,res['Mratio'],Tw))
        for d,c in zip(DEL,cut): print('    cutoff H*rho_c=H*rho_max-%.1f: x_c=%11.4f  alpha=%.8f  beta=%.8f  s=%.8f'%(d,c[0],c[1],c[2],c[3]))
        print('    extrapolated 1/x_c->0 (LSQ line, 4 inner cutoffs): alpha=%.8f beta=%.8f s=%.8f | 2-pt (0.5,1.0): alpha=%.8f beta=%.8f s=%.8f'%(ext[0],ext[1],ext[2],ext2[0],ext2[1],ext2[2]))
        sys.stdout.flush()
    return res
def run_cont(Hrw,family,prev,label=''):
    tries=[]
    if prev is not None and prev.get('sol') is not None:
        tries.append(('continuation from H*rho_w=%.2f'%prev['Hrw'],prev['sol'].x,transform(prev['sol'].x,prev['sol'].y,prev['Hrw'],Hrw)))
    s=mesh0(); X0=H*np.sinh(Hd*Hrw/H)/Hd
    tries.append(('fresh analytic guess alpha=2.8/X',s,guess(Hrw,5.0,2.8/X0,s)))
    for name,s_i,y_i in tries:
        r=run(Hrw,family,s_i,y_i,verbose=False)
        if r['sol'] is not None and r['converged']:
            print('  [guess used: %s]'%name); return run(Hrw,family,r['sol'].x,r['sol'].y,tols=(1e-8,),label=label)
        print('  [guess %s failed: %s]'%(name,str(r['last'])))
    if prev is not None and prev.get('sol') is not None:
        cur=prev
        for h in np.linspace(prev['Hrw'],Hrw,7)[1:]:
            r=run(h,family,cur['sol'].x,transform(cur['sol'].x,cur['sol'].y,cur['Hrw'],h),tols=(1e-4,1e-6) if h!=Hrw else (1e-4,1e-6,1e-8),verbose=(h==Hrw),label=label+'(substepped)')
            if r['sol'] is None: print('  substep failed at',h); return r
            cur=r
        return cur
    return r
print(); print('================ FAMILY A (Israel M=0 imposed) ================')
A={}; prev=None
for Hrw in [3.2,2.8,2.6,2.45,2.3,2.15,2.0]:
    A[Hrw]=run_cont(Hrw,'A',prev)
    if A[Hrw]['sol'] is not None: prev=A[Hrw]
print(); print('================ FAMILY B (beta(rho_max)=0 imposed) ================')
B={}
r0=A[2.3]
B[2.3]=run(2.3,'B',r0['sol'].x,r0['sol'].y)
if not B[2.3]['converged']: print('  B at 2.3 from A solution failed')
prev=B[2.3]
for Hrw in [2.45,2.6]:
    B[Hrw]=run_cont(Hrw,'B',prev)
    if B[Hrw]['sol'] is not None: prev=B[Hrw]
prev=B[2.3]
for Hrw in [2.15,2.0]:
    B[Hrw]=run_cont(Hrw,'B',prev)
    if B[Hrw]['sol'] is not None: prev=B[Hrw]
ka=[k for k in [3.2,2.8,2.6,2.45,2.3,2.15,2.0] if A[k].get('sol') is not None and A[k]['converged']]
kb=[k for k in [2.6,2.45,2.3,2.15,2.0] if B[k].get('sol') is not None and B[k]['converged']]
print(); print('================ FINAL TABLE, FAMILY A (extrapolated values) ================')
print('%8s %11s %11s %12s %12s %12s %12s %11s %9s'%('H*rho_w','X','alpha','beta','alpha+beta','beta/alpha','beta/alpha^2','s','alpha*X'))
for k in ka:
    r=A[k]; print('%8.3f %11.6f %11.7f %12.7f %12.7f %12.6f %12.6f %11.7f %9.5f'%(k,r['X'],r['alpha'],r['beta'],r['alpha']+r['beta'],r['beta']/r['alpha'],r['beta']/r['alpha']**2,r['s'],r['alpha']*r['X']))
print(); print('================ FINAL TABLE, FAMILY B (alpha, s extrapolated; beta at rho_max and extrapolated) ================')
print('%8s %11s %11s %14s %13s %13s %13s %11s'%('H*rho_w','X','alpha','beta(rho_max)','beta(extrap)','M','M/(Tm a_w/2)','s'))
for k in kb:
    r=B[k]; print('%8.3f %11.6f %11.7f %14.3e %13.3e %13.6e %13.6e %11.7f'%(k,r['X'],r['alpha'],r['cut'][0,2],r['beta'],r['M'],r['Mratio'],r['s']))
print(); print('(i) family A: ds/dalpha between consecutive runs vs -(beta_i+beta_{i+1})/2; and Delta s vs -int beta dalpha (cubic spline of beta(alpha))')
al_s=np.array([A[k]['alpha'] for k in ka]); be_s=np.array([A[k]['beta'] for k in ka]); o=np.argsort(al_s)
cba=CubicSpline(al_s[o],be_s[o])
for i in range(len(ka)-1):
    r1=A[ka[i]]; r2=A[ka[i+1]]
    print('   H*rho_w %.2f->%.2f : ds/dalpha=%.6f   -(beta_i+beta_{i+1})/2=%.6f   | Delta s=%.7f   -int beta dalpha (spline)=%.7f'%(ka[i],ka[i+1],(r2['s']-r1['s'])/(r2['alpha']-r1['alpha']),-(r1['beta']+r2['beta'])/2,r2['s']-r1['s'],-cba.integrate(r1['alpha'],r2['alpha'])))
def splines(dct,keys,names):
    ks=sorted(keys); h=np.array(ks); out={n:CubicSpline(h,[dct[k][n] for k in ks]) for n in names}; return h,out
hA,SA=splines(A,ka,['X','alpha','beta','s'])
print(); print('(ii) family A, cubic-spline interpolation in H*rho_w:')
try:
    f=lambda z: SA['beta'](z)
    grid=np.linspace(hA[0],hA[-1],2001); sg=np.sign(f(grid)); iz=np.where(sg[:-1]*sg[1:]<0)[0]
    for i in iz:
        z=brentq(f,grid[i],grid[i+1]); print('   beta=0 at H*rho_w=%.5f : X=%.5f alpha=%.6f s=%.6f'%(z,SA['X'](z),SA['alpha'](z),SA['s'](z)))
    if len(iz)==0: print('   no sign change of beta in the range')
    rts=[z for z in SA['s'].derivative().roots(extrapolate=False) if SA['s'](z,2)>0]
    for z in rts: print('   s minimal along family A at H*rho_w=%.5f : X=%.5f alpha=%.6f s=%.6f beta=%.6f'%(z,SA['X'](z),SA['alpha'](z),SA['s'](z),SA['beta'](z)))
    if len(rts)==0: print('   no interior minimum of s found')
    Xs=np.array([A[k]['X'] for k in sorted(ka)]); cb=CubicSpline(Xs,[A[k]['beta'] for k in sorted(ka)]); cs=CubicSpline(Xs,[A[k]['s'] for k in sorted(ka)]); ca=CubicSpline(Xs,[A[k]['alpha'] for k in sorted(ka)])
    gx=np.linspace(Xs[0],Xs[-1],4001); sg=np.sign(cb(gx)); iz=np.where(sg[:-1]*sg[1:]<0)[0]
    for i in iz:
        z=brentq(cb,gx[i],gx[i+1]); print('   [cross-check, spline in X] beta=0 at X=%.5f alpha=%.6f s=%.6f'%(z,ca(z),cs(z)))
    for z in cs.derivative().roots(extrapolate=False):
        if cs(z,2)>0: print('   [cross-check, spline in X] s minimal at X=%.5f s=%.6f'%(z,cs(z)))
except Exception as e: print('   interpolation failed:',e)
print(); print('(iii) family B, cubic-spline interpolation in H*rho_w:')
try:
    hB,SB=splines(B,kb,['X','alpha','M','s'])
    grid=np.linspace(hB[0],hB[-1],2001); sg=np.sign(SB['M'](grid)); iz=np.where(sg[:-1]*sg[1:]<0)[0]
    for i in iz:
        z=brentq(SB['M'],grid[i],grid[i+1]); print('   M=0 at H*rho_w=%.5f : X=%.5f alpha=%.6f s=%.6f'%(z,SB['X'](z),SB['alpha'](z),SB['s'](z)))
    if len(iz)==0: print('   no sign change of M in the range')
    rts=[z for z in SB['s'].derivative().roots(extrapolate=False) if SB['s'](z,2)<0]
    for z in rts: print('   s maximal along family B at H*rho_w=%.5f : X=%.5f alpha=%.6f s=%.6f M=%.3e'%(z,SB['X'](z),SB['alpha'](z),SB['s'](z),SB['M'](z)))
    if len(rts)==0: print('   no interior maximum of s found')
except Exception as e: print('   interpolation failed:',e)
print(); print('(iv) s_B - s_A at the same rho_w:')
for k in kb:
    if k in ka: print('   H*rho_w=%.2f: s_A=%.7f s_B=%.7f s_B-s_A=%.7f   (X_A=%.5f X_B=%.5f, alpha_A=%.6f alpha_B=%.6f)'%(k,A[k]['s'],B[k]['s'],B[k]['s']-A[k]['s'],A[k]['X'],B[k]['X'],A[k]['alpha'],B[k]['alpha']))
print(); print('(v) family A power-law fits vs log X (runs with alpha+beta>0):')
kp=[k for k in ka if A[k]['alpha']+A[k]['beta']>0]
lX=np.log([A[k]['X'] for k in kp]); ab=np.array([A[k]['alpha']+A[k]['beta'] for k in kp]); al=np.array([A[k]['alpha'] for k in kp])
L=[np.log(ab),np.log(ab/al),np.log(ab/al**2)]; nm=['log(alpha+beta)','log((alpha+beta)/alpha)','log((alpha+beta)/alpha^2)']
for i in range(len(kp)-1):
    print('   local slopes H*rho_w %.2f->%.2f (X %.3f->%.3f): '%(kp[i],kp[i+1],np.exp(lX[i]),np.exp(lX[i+1]))+'  '.join('%s: %.4f'%(n,(l[i+1]-l[i])/(lX[i+1]-lX[i])) for n,l in zip(nm,L)))
if len(kp)>=3:
    print('   global LSQ slopes, three largest radii (H*rho_w=%s): '%str(kp[:3])+'  '.join('%s: %.4f'%(n,np.polyfit(lX[:3],l[:3],1)[0]) for n,l in zip(nm,L)))
print('   alpha*X per run: '+'  '.join('%.2f: %.5f'%(k,A[k]['alpha']*A[k]['X']) for k in ka))
fig,ax=plt.subplots(figsize=(7,5))
ax.plot([A[k]['X'] for k in ka],[A[k]['s'] for k in ka],'o-',label='family A (Israel M=0, beta free)')
ax.plot([B[k]['X'] for k in kb],[B[k]['s'] for k in kb],'s-',label='family B (beta=0, M free)')
ax.set_xlabel('X = H a_w'); ax.set_ylabel('s (renormalised action)'); ax.legend(); ax.grid(alpha=.3); ax.set_title('lam=1, eps=0.02')
fig.savefig('s_vs_X.png',dpi=130)
fig2,ax2=plt.subplots(figsize=(7,5))
m=[k for k in ka if A[k]['X']<8]
ax2.plot([A[k]['X'] for k in m],[A[k]['s'] for k in m],'o-',label='family A'); ax2.plot([B[k]['X'] for k in kb],[B[k]['s'] for k in kb],'s-',label='family B')
ax2.set_xlabel('X = H a_w'); ax2.set_ylabel('s'); ax2.legend(); ax2.grid(alpha=.3); ax2.set_title('zoom near the beta=0, M=0 bubble')
fig2.savefig('s_vs_X_zoom.png',dpi=130); plt.close('all')
print(); print('================ ACCURACY CHECKS (optional; guarded) ================')
for fam,dct in (('A',A),('B',B)):
    base=dct[2.3]
    for HL in (4.5,5.5):
        try:
            sI=base['sol'].x; yI=base['sol'].sol(np.minimum(sI*HL/5.0,1.0)) if HL<5 else base['sol'].y
            rt=run(2.3,fam,sI,yI,HL=HL,verbose=False)
            if rt['sol'] is not None and rt['converged']:
                print('family %s H*rho_w=2.3 with H*rho_max=H*rho_w+%.1f (nodes %d): dX=%.2e d alpha=%.2e d beta=%.2e d s=%.2e dM=%.2e'%(fam,HL,rt['nodes'],rt['X']-base['X'],rt['alpha']-base['alpha'],rt['beta']-base['beta'],rt['s']-base['s'],rt['M']-base['M']))
            else: print('family',fam,'HL',HL,'failed:',rt['last'])
        except Exception as e: print('family',fam,'HL',HL,'check raised',type(e).__name__)
    try:
        gc.collect()
        rt=run(2.3,fam,base['sol'].x,base['sol'].y,tols=(1e-10,),verbose=False,max_nodes=6000)
        if rt['sol'] is not None:
            print('family %s H*rho_w=2.3 tol 1e-10 (nodes %d, rms %.2e): dX=%.2e d alpha=%.2e d beta=%.2e d s=%.2e dM=%.2e'%(fam,rt['nodes'],rt['rms'],rt['X']-base['X'],rt['alpha']-base['alpha'],rt['beta']-base['beta'],rt['s']-base['s'],rt['M']-base['M']))
        else: print('family',fam,'tol 1e-10 not reached:',rt['last'])
    except Exception as e: print('family',fam,'tol 1e-10 check raised',type(e).__name__,'(memory limit of sandbox)')
print('total time %.1fs'%(time.time()-t00))
'''
buf=io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(script,{'__name__':'__main__'})
except BaseException as e:
    print('EXC',type(e).__name__,e)
out=buf.getvalue()
open('full_log.txt','w').write(out)
i=out.find('================ FINAL TABLE, FAMILY A')
print(out[i:])
