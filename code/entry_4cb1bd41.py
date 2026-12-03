import numpy as np, sympy as sp, time, os, subprocess, tempfile, ctypes
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
T0=time.time()
np.set_printoptions(linewidth=220, precision=10)
t1,t2,t3,u,b1,b2,b3,xi = X = sp.symbols('t1 t2 t3 u b1 b2 b3 xi', real=True)
a_,d_,l_,e_ = sp.symbols('a delta lam eps', real=True)
Tc = sp.symbols('T1 T2 T3 U'); I=sp.I
sub = {Tc[0]:b1+I*t1, Tc[1]:b2+I*t2, Tc[2]:b3+I*t3, Tc[3]:xi+I*u}
ts=[t1,t2,t3]; expK = 1/(8*t1*t2*t3*u**4)
def ab2(z):
    re,im = sp.expand(z).as_real_imag(); return re**2+im**2
def Vof(W):
    Wv = W.subs(sub); tot=0
    for i in range(3):
        tot += 4*ts[i]**2*ab2(sp.diff(W,Tc[i]).subs(sub)+I/(2*ts[i])*Wv)
    tot += u**2*ab2(sp.diff(W,Tc[3]).subs(sub)+2*I/u*Wv)
    tot -= 3*ab2(Wv)
    return expK*tot
Wout = Tc[0]*Tc[1]*Tc[2]+a_*(Tc[0]+Tc[1]+Tc[2])-sp.Rational(8,5)*Tc[3]
Win = Wout + d_*(l_+Tc[1])*(1/l_+Tc[2])          # V_out = V_in at delta=0
Vin_s = Vof(Win)
gin_s = [sp.diff(Vin_s,x) for x in X]
Hin_s = sp.Matrix(8,8,lambda i,j: sp.diff(gin_s[i],X[j]))
Tm_s = 2*sp.sqrt(expK)*e_*sp.sqrt(((l_+b2)**2+t2**2)*((1/l_+b3)**2+t3**2))
gT_s = [sp.diff(Tm_s,x) for x in X]
args = list(X)+[a_,d_,l_]
fV = sp.lambdify(args, Vin_s, 'numpy', cse=True)
fg = sp.lambdify(args, gin_s, 'numpy', cse=True)
fH = sp.lambdify(args, Hin_s, 'numpy', cse=True)
fT = sp.lambdify(list(X)+[e_,l_], Tm_s, 'numpy', cse=True)
fgT = sp.lambdify(list(X)+[e_,l_], gT_s, 'numpy', cse=True)
# ---- ODE right-hand side compiled to C from the sympy gradient (speed) ----
rep,red = sp.cse(gin_s+[Vin_s])
body="".join(f"double {sp.ccode(s_)}={sp.ccode(e)};\n" for s_,e in rep)+"".join(f"g[{i}]={sp.ccode(red[i])};\n" for i in range(8))+f"*V={sp.ccode(red[8])};\n"
csrc=r'''#include <math.h>
static void gradV(const double*p,double a,double delta,double lam,double*g,double*V){
double t1=p[0],t2=p[1],t3=p[2],u=p[3],b1=p[4],b2=p[5],b3=p[6],xi=p[7];
'''+body+r'''}
void rhs(int m,const double*y,double*dy,double a,double delta,double lam){
 for(int c=0;c<m;c++){ double p[8],q[8],g[8],G[8],dd[8],V,kin=0; int i;
  for(i=0;i<8;i++){p[i]=y[i*m+c];q[i]=y[(8+i)*m+c];}
  gradV(p,a,delta,lam,g,&V);
  for(i=0;i<3;i++){G[i]=1/(2*p[i]*p[i]);G[4+i]=G[i];} G[3]=2/(p[3]*p[3]);G[7]=G[3];
  for(i=0;i<8;i++)kin+=0.5*G[i]*q[i]*q[i];
  double hA=sqrt((kin-V)/3);
  for(i=0;i<3;i++){dd[i]=(q[i]*q[i]-q[4+i]*q[4+i])/p[i]-3*hA*q[i]+2*p[i]*p[i]*g[i];
                   dd[4+i]=2*q[i]*q[4+i]/p[i]-3*hA*q[4+i]+2*p[i]*p[i]*g[4+i];}
  dd[3]=(q[3]*q[3]-q[7]*q[7])/p[3]-3*hA*q[3]+0.5*p[3]*p[3]*g[3];
  dd[7]=2*q[3]*q[7]/p[3]-3*hA*q[7]+0.5*p[3]*p[3]*g[7];
  for(i=0;i<8;i++){dy[i*m+c]=q[i];dy[(8+i)*m+c]=dd[i];} } }
'''
wd=tempfile.mkdtemp(); open(os.path.join(wd,'r.c'),'w').write(csrc)
subprocess.run(['gcc','-O2','-shared','-fPIC',os.path.join(wd,'r.c'),'-o',os.path.join(wd,'r.so'),'-lm'],check=True)
lib=ctypes.CDLL(os.path.join(wd,'r.so')); dp=ctypes.POINTER(ctypes.c_double)
lib.rhs.argtypes=[ctypes.c_int,dp,dp,ctypes.c_double,ctypes.c_double,ctypes.c_double]; lib.rhs.restype=None
def Gd(p):
    g = np.array([1/(2*p[0]**2),1/(2*p[1]**2),1/(2*p[2]**2),2/p[3]**2]); return np.concatenate([g,g])
def arr(lst,ref): return np.array([x+0*ref for x in lst])
def run(case,r0fac=2.0,stages=(0.1,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0),brief=False):
    tc=time.time()
    s,lam,eps = case; a=3*s/5; delta=-s*eps; out=[]
    P = np.array([1,1,1,1,0,0,0,0.]); H=np.sqrt(2)/5
    x2=(5/3)*abs(a+delta/lam); x3=(5/3)*abs(a+delta*lam)
    D = np.array([np.sqrt(x2*x3),np.sqrt(x3/x2),np.sqrt(x2/x3),np.sqrt(x2*x3),-delta,0,0,(5/8)*delta*(1-a)])
    Vi = lambda p: fV(*p,a,delta,lam); Vo = lambda p: fV(*p,a,0.0,lam)
    gi = lambda p: arr(fg(*p,a,delta,lam),p[0]); go = lambda p: arr(fg(*p,a,0.0,lam),p[0])
    Hd = np.sqrt(-Vi(D)/3)
    out.append(f"=================== CASE s={s:+d} lam={lam} eps={eps}  (r0={r0fac}/Hd) ===================")
    def spec(M,p,Hv):
        nu,E = eigh(M,np.diag(Gd(p))); mu=nu/Hv**2
        return mu,E,1.5+np.sqrt(9/4+mu),1.5-np.sqrt(9/4+mu)
    muP,EP,DpP,DmP = spec(np.array(fH(*P,a,0.0,lam),float),P,H)
    muD,ED,DpD,DmD = spec(np.array(fH(*D,a,delta,lam),float),D,Hd)
    mD = np.where(muD>0)[0]; mP = np.where(muP>0)[0]; n=len(mD)
    if not brief:
        out.append(f"|gradV_out(P)|={np.abs(go(P)).max():.1e} |gradV_in(D)|={np.abs(gi(D)).max():.1e} V_out(P)={Vo(P):.12f} V_in(D)={Vi(D):.12f} H={H:.12f} Hd={Hd:.12f}")
        out.append("mu_k at P: "+np.array2string(muP,precision=8)); out.append("mu_k at D: "+np.array2string(muD,precision=8))
        out.append(f"#massive modes: D={len(mD)} P={len(mP)}")
    def rhs(r,y,dl):
        dy=np.empty_like(y); lib.rhs(y.size//16,y.ctypes.data_as(dp),dy.ctypes.data_as(dp),a,dl,lam); return dy
    r0=r0fac/Hd; R1=2/H; GP=Gd(P)
    kw=dict(method='DOP853',rtol=1e-12,atol=1e-15,max_step=0.1)
    EDm=ED[:,mD]; EPm=EP[:,mP]
    def left(At):
        At=np.atleast_2d(At.T).T; m=At.shape[1]
        C=eps*At*np.exp(DmD[mD]*Hd*r0)[:,None]
        p=D[:,None]+EDm@C; q=EDm@((-DmD[mD]*Hd)[:,None]*C)
        sL=solve_ivp(rhs,[-r0,0],np.ascontiguousarray(np.concatenate([p,q]).ravel()),args=(delta,),**kw)
        if sL.status!=0 or not np.all(np.isfinite(sL.y[:,-1])): raise RuntimeError("left integration failed")
        YL=sL.y[:,-1].reshape(16,m); pw=YL[:8]; qL=YL[8:]
        return pw,qL,qL+arr(fgT(*pw,eps,lam),pw[0])/Gd(pw)
    def shoot(At,r1,full=False,te=None):          # At shape (n,m): m trajectories integrated together
        pw,qL,qR=left(At); m=pw.shape[1]; te=[r1/4,r1/2,r1] if te is None else te
        sR=solve_ivp(rhs,[0,r1],np.ascontiguousarray(np.concatenate([pw,qR]).ravel()),args=(0.0,),t_eval=te,**kw)
        if sR.status!=0 or np.ndim(sR.y)!=2 or sR.y.shape[1]<len(te) or not np.all(np.isfinite(sR.y[:,-1])): raise RuntimeError("right integration failed")
        Ye=sR.y[:,-1].reshape(16,m); pe=Ye[:8]; qe=Ye[8:]
        res=(EPm.T@(GP[:,None]*qe)+(DpP[mP]*H)[:,None]*(EPm.T@(GP[:,None]*(pe-P[:,None]))))*np.exp(DmP[mP]*H*r1)[:,None]/eps
        if full: return res[:,0],pw[:,0],qL[:,0],qR[:,0],sR
        return res
    def newton(At,r1,Jst,log,tol=1e-9):
        # central-FD Jacobian with step shrunk with r1 (perturbed shots must stay in the linear regime);
        # once that step would drop below 1e-6 (FD dominated by round-off) the last Jacobian is frozen (chord iteration)
        h=min(1e-4,0.03*np.exp(0.5*(3*DmP[mP].min()-DmP[mP].max())*H*r1)/eps); fresh=(h>=1e-6) or (Jst is None)
        mk=lambda A: np.column_stack([A]+[A+h*np.eye(n)[:,j] for j in range(n)]+[A-h*np.eye(n)[:,j] for j in range(n)])
        best=None; it=0
        while True:
            try: R=shoot(mk(At) if fresh else At[:,None],r1)
            except RuntimeError:
                if best is None: raise
                break
            res=R[:,0]; mr=np.abs(res).max()
            if log: out.append(f"   [r1={r1*H:.2f}/H, {'central-FD h=%.1e'%h if fresh else 'frozen J'}] after {it} Newton its: max|Res|={mr:.3e}")
            if best is not None and mr>=best[0]:
                if best[0]<1e-5 or it>=8: break          # at the round-off floor: keep best iterate
            else:
                best=(mr,At.copy(),it)
            if fresh: Jst=(R[:,1:n+1]-R[:,n+1:])/(2*h)
            if mr<tol or it>=8: break
            At=At-np.linalg.lstsq(Jst,res,rcond=None)[0]; it+=1
        return best[1],best[2],best[0],Jst,fresh
    def Fof(pw,qL,qR):
        g=Gd(pw); Tw=fT(*pw,eps,lam)
        hL=np.sqrt((0.5*np.dot(qL*g,qL)-Vi(pw))/3); hR=np.sqrt((0.5*np.dot(qR*g,qR)-Vo(pw))/3)
        return hL-hR-Tw/2,hL,hR,Tw
    kT=np.where(muP<0)[0]
    if len(kT):
        eT=EP[:,kT[0]].copy()
        if eT[4]>0: eT=-eT
    def tach(sR,j):
        r=sR.t[j]; cT=eT@(GP*(sR.y[:8,j]-P)); cTd=eT@(GP*sR.y[8:,j])
        return (2*cT+cTd/H)*np.exp(H*r)/eps, -(cT+cTd/H)*np.exp(2*H*r)/eps
    F0=Fof(D,np.zeros(8),np.array(fgT(*D,eps,lam))/Gd(D))[0]
    At=np.zeros(n); Jst=None; last=None; hist=[]
    if not brief:
        out.append(f"diagnostic: F at At=0 (wall at D, phi'_L=0) = {F0:.3e}")
        out.append(" continuation in r1 (a shot from At=0 straight to r1=2/H leaves the field domain):")
    for f in stages:
        try: At2,it,mr,Jst,fresh=newton(At,f/H,Jst,(f==2.0 and not brief))
        except RuntimeError as e:
            out.append(f"   r1={f}/H: FAILED at first shot ({e}); keeping the r1={last}/H solution"); break
        At=At2; last=f
        line=f"   r1={f}/H: its={it} ({'FD-J' if fresh else 'frozen-J'}) max|Res|={mr:.2e}"
        if f>=0.75:
            _,pw,qL,qR,sR=shoot(At,f/H,True); Fs=Fof(pw,qL,qR)[0]
            line+=f"  F={Fs:+.4e} F/eps^3={Fs/eps**3:+.3e}"
            if len(kT): line+="  a1(r1/2)=%+.8f a2(r1/2)=%.8f"%tach(sR,1)
        if not brief: out.append(line)
    r1=last/H; te=[R1/4,R1/2,r1] if last>1.0 else None
    res,pw,qL,qR,sR=shoot(At,r1,True,te)
    out.append(f"FINAL at r1={last}/H: max|Res|={np.abs(res).max():.3e}  (Newton its at this stage: {it})")
    F,hL,hR,Tw=Fof(pw,qL,qR)
    out.append(f"hL={hL:.14f} hR={hR:.14f} Tm(phi_w)/2={Tw/2:.14f}")
    out.append(f"F={F:.6e}   F/eps^3={F/eps**3:.6e}   (F/eps^2={F/eps**2:.3e})")
    if brief: return "\n".join(out)
    if len(kT):
        for j,lab in [(1,'(2/H)/2=1/H'),(2,f'{last}/H')]:
            a1,a2=tach(sR,j); out.append(f"tachyon at r={lab}: a1={a1:+.10f}  a2={a2:.10f}   (ref 5/sqrt(14)={5/np.sqrt(14):.10f})")
    out.append("At = "+np.array2string(At,precision=12))
    pwB,qLB,qRB=left(np.column_stack([At+0.01*np.eye(n)[:,j] for j in range(n)]))
    dF=np.array([(Fof(pwB[:,j],qLB[:,j],qRB[:,j])[0]-F)/0.01 for j in range(n)])
    out.append("diagnostic: sensitivity dF/dAt_k (FD, dAt=0.01, left integration only) = "+np.array2string(dF,precision=3))
    out.append("phi_w (t1,t2,t3,u,b1,b2,b3,xi) = "+np.array2string(pw,precision=12))
    out.append("(b1,b2,b3,xi)/eps at wall = "+np.array2string(pw[4:]/eps,precision=10))
    inv=lambda p: p[:4]**2+p[4:]**2
    out.append("[t1^2+b1^2,t2^2+b2^2,t3^2+b3^2,u^2+xi^2] at wall      : "+np.array2string(inv(pw),precision=13)+"  (-1: "+np.array2string(inv(pw)-1,precision=4)+")")
    for j,lab in enumerate(['r=(2/H)/4','r=(2/H)/2']):
        pp=sR.y[:8,j]
        out.append(f"[t1^2+b1^2,t2^2+b2^2,t3^2+b3^2,u^2+xi^2] at {lab}: "+np.array2string(inv(pp),precision=13)+"  (-1: "+np.array2string(inv(pp)-1,precision=4)+")")
    if len(kT): out.append("e_T = "+np.array2string(eT,precision=8)+f"  mu_T={muP[kT[0]]:.10f}")
    out.append(f"case time {time.time()-tc:.1f}s")
    return "\n".join(out)
full=(0.1,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0); short=(0.1,0.25,0.5,0.75,1.0)
jobs=[((-1,1,0.02),2.0,full,False),((-1,1,0.08),2.0,full,False),((-1,2,0.04),2.0,full,False),((-1,0.5,0.04),2.0,full,False),((1,1,0.04),2.0,full,False),
      ((-1,1,0.08),1.5,short,True),((-1,1,0.08),2.5,short,True),((-1,1,0.02),1.5,short,True),((-1,1,0.02),2.5,short,True),((1,1,0.04),1.5,short,True)]
for case,r0f,st,br in jobs:
    if time.time()-T0>185: print("TIME GUARD: skipped",case,r0f); continue
    if br: print("--- extra diagnostic (not requested): finite-r0 systematic, shooting only to r1=1/H ---")
    try: print(run(case,r0f,st,br),flush=True)
    except Exception as e:
        import traceback; print("FAILED",case,e,traceback.format_exc()[-600:],flush=True)
    print()
print("elapsed",time.time()-T0)
