
import numpy as np, sympy as sp, math, time, os, json
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from multiprocessing import Pool

T_GLOBAL0 = time.time()
DEADLINE = 195.0

t1,t2,t3,u = sp.symbols('t1 t2 t3 u', positive=True)
b1,b2,b3,xi = sp.symbols('b1 b2 b3 xi', real=True)
a_s, d_s, l_s, e_s = sp.symbols('a delta lam eps', real=True)
phis = [t1,t2,t3,u,b1,b2,b3,xi]
T1,T2,T3,U = sp.symbols('T1 T2 T3 U')
sub = {T1:b1+sp.I*t1, T2:b2+sp.I*t2, T3:b3+sp.I*t3, U:xi+sp.I*u}
eK = 1/(8*t1*t2*t3*u**4)
def abs2(z):
    z = sp.expand(z)
    return sp.re(z)**2 + sp.im(z)**2
def Vof(W):
    Wv = W.subs(sub)
    tot = 0
    for Ti,ti in zip([T1,T2,T3],[t1,t2,t3]):
        D = sp.diff(W,Ti).subs(sub) + sp.I/(2*ti)*Wv
        tot += 4*ti**2*abs2(D)
    D = sp.diff(W,U).subs(sub) + 2*sp.I/u*Wv
    tot += u**2*abs2(D)
    tot -= 3*abs2(Wv)
    return eK*tot
W_out = T1*T2*T3 + a_s*(T1+T2+T3) - sp.Rational(8,5)*U
W_in = W_out + d_s*(l_s+T2)*(1/l_s+T3)
V_out = Vof(W_out); V_in = Vof(W_in)
Tm = 2*sp.sqrt(eK)*e_s*sp.sqrt(((l_s+b2)**2+t2**2)*((1/l_s+b3)**2+t3**2))
def mk(expr, extra):
    g = [sp.diff(expr,p) for p in phis]
    f_vg = sp.lambdify(phis+extra, [expr]+g, modules='math', cse=True)
    f_v = sp.lambdify(phis+extra, expr, modules='math', cse=True)
    Hs = sp.hessian(expr, phis)
    f_h = sp.lambdify(phis+extra, Hs, modules='numpy', cse=True)
    return f_vg, f_h, f_v
fout_vg, fout_h, fout_v = mk(V_out,[a_s])
fin_vg, fin_h, fin_v = mk(V_in,[a_s,d_s,l_s])
fT = sp.lambdify(phis+[e_s,l_s], [Tm]+[sp.diff(Tm,p) for p in phis], modules='math', cse=True)

def Gdiag(p):
    return np.array([1/(2*p[0]**2),1/(2*p[1]**2),1/(2*p[2]**2),2/p[3]**2,1/(2*p[0]**2),1/(2*p[1]**2),1/(2*p[2]**2),2/p[3]**2])
sqrt=math.sqrt; log=math.log
def make_rhs(vg, extra, C):
    # state y = (phi - C, phi'), C = vacuum: the prescribed ODE system written in a shifted variable
    C0,C1,C2,C3,C4,C5,C6,C7 = [float(c) for c in C]
    def rhs(r,y):
        t1=C0+y[0]; t2=C1+y[1]; t3=C2+y[2]; u=C3+y[3]; b1=C4+y[4]; b2=C5+y[5]; b3=C6+y[6]; xi=C7+y[7]
        dt1,dt2,dt3,du,db1,db2,db3,dxi = y[8:]
        if t1<=1e-6 or t2<=1e-6 or t3<=1e-6 or u<=1e-6: raise ValueError('neg')
        res = vg(t1,t2,t3,u,b1,b2,b3,xi,*extra)
        V=res[0]
        kin = 0.5*((dt1*dt1+db1*db1)/(2*t1*t1)+(dt2*dt2+db2*db2)/(2*t2*t2)+(dt3*dt3+db3*db3)/(2*t3*t3)+2*(du*du+dxi*dxi)/(u*u))
        h3 = 3*sqrt((kin-V)/3)
        return [dt1,dt2,dt3,du,db1,db2,db3,dxi,
                (dt1*dt1-db1*db1)/t1 - h3*dt1 + 2*t1*t1*res[1],
                (dt2*dt2-db2*db2)/t2 - h3*dt2 + 2*t2*t2*res[2],
                (dt3*dt3-db3*db3)/t3 - h3*dt3 + 2*t3*t3*res[3],
                (du*du-dxi*dxi)/u - h3*du + 0.5*u*u*res[4],
                2*dt1*db1/t1 - h3*db1 + 2*t1*t1*res[5],
                2*dt2*db2/t2 - h3*db2 + 2*t2*t2*res[6],
                2*dt3*db3/t3 - h3*db3 + 2*t3*t3*res[7],
                2*du*dxi/u - h3*dxi + 0.5*u*u*res[8]]
    return rhs
def devP(d):
    return max(abs(log(1+d[0])),abs(log(1+d[1])),abs(log(1+d[2])),abs(log(1+d[3])),abs(d[4]),abs(d[5]),abs(d[6]),abs(d[7]))
KW=dict(method='DOP853',rtol=1e-13,atol=1e-16)

def run(args, guess=None, full=True):
    tstart=time.time()
    s, lam, eps, c0, c1 = args
    out = dict(s=s, lam=lam, eps=eps, c0=c0, c1=c1)
    a = 3*s/5; delta = -s*eps
    P = np.array([1,1,1,1,0,0,0,0.]); H = sqrt(2)/5
    x2 = (5/3)*abs(a+delta/lam); x3=(5/3)*abs(a+delta*lam)
    D = np.array([sqrt(x2*x3), sqrt(x3/x2), sqrt(x2/x3), sqrt(x2*x3), -delta, 0, 0, (5/8)*delta*(1-a)])
    rP = fout_vg(*P, a); rD = fin_vg(*D, a, delta, lam)
    out['gradP']=float(np.max(np.abs(rP[1:]))); out['gradD']=float(np.max(np.abs(rD[1:])))
    out['VP']=float(rP[0]); out['VD']=float(rD[0])
    Hd = sqrt(-rD[0]/3); out['Hd']=Hd
    MP = np.array(fout_h(*P,a),dtype=float); MD=np.array(fin_h(*D,a,delta,lam),dtype=float)
    MP=0.5*(MP+MP.T); MD=0.5*(MD+MD.T)
    gPv=Gdiag(P); gDv=Gdiag(D)
    nuP, eP = eigh(MP,np.diag(gPv)); nuD, eD = eigh(MD,np.diag(gDv))
    muP = nuP/H**2; muD = nuD/Hd**2
    out['muP']=muP.tolist(); out['muD']=muD.tolist()
    mP = np.where(muP>0)[0]; mD=np.where(muD>0)[0]; tP = np.where(muP<0)[0]
    nP=len(mP); n=len(mD); tach=(len(tP)==1)
    out['n_mP']=nP; out['n_mD']=n
    DpP = 1.5+np.sqrt(2.25+muP[mP]); DmP = 1.5-np.sqrt(2.25+muP[mP])
    DmD = 1.5-np.sqrt(2.25+muD[mD])
    r0 = c0/Hd; r1=c1/H
    rhsL = make_rhs(fin_vg,(a,delta,lam),D); rhsR = make_rhs(fout_vg,(a,),P)
    EP = eP[:,mP]; ED = eD[:,mD]
    if tach:
        eT = eP[:,tP[0]].copy()
        if eT[4]>0: eT=-eT
    nB = nP+(2 if tach else 0)
    cnt=[0,0]
    def left(At):
        cnt[0]+=1
        amp = eps*At*np.exp(DmD*Hd*r0)
        try:
            sl = solve_ivp(rhsL,[-r0,0],np.concatenate([ED@amp, ED@(-DmD*Hd*amp)]),**KW)
        except Exception: return None
        if not sl.success: return None
        yw=sl.y[:,-1]; pw=D+yw[:8]; dL=yw[8:]
        if np.min(pw[:4])<=1e-3: return None
        Tr=fT(*pw,eps,lam); Gw=Gdiag(pw)
        dR=dL+np.array(Tr[1:])/Gw          # junction: phi'_R = phi'_L + G^{-1} grad Tm
        return dict(pw=pw,dL=dL,dR=dR,Tw=float(Tr[0]),Gw=Gw)
    def fwd(At, rm):
        L=left(At)
        if L is None: return None
        y0=np.concatenate([L['pw']-P,L['dR']])
        if rm<=0: return y0,L
        try:
            sol=solve_ivp(rhsR,[0,rm],y0,**KW)
        except Exception: return None
        if not sol.success: return None
        return sol.y[:,-1],L
    def bwd(B, r1x, rm, te=None):
        # start on the linear stable subspace of P at r1x (Dplus modes + both tachyon falloffs), integrate inwards
        cnt[1]+=1
        Bt=B[:nP]; am=eps*Bt*np.exp(-DpP*H*r1x)
        d=EP@am; v=EP@(-DpP*H*am)
        if tach:
            al,be=B[nP:]
            d=d+eT*eps*(al*math.exp(-H*r1x)+be*math.exp(-2*H*r1x))
            v=v+eT*eps*(-H*al*math.exp(-H*r1x)-2*H*be*math.exp(-2*H*r1x))
        y0=np.concatenate([d,v])
        if r1x<=rm: return y0,None
        try:
            sol=solve_ivp(rhsR,[r1x,rm],y0,t_eval=te,**KW)
        except Exception: return None
        if not sol.success: return None
        return sol.y[:,-1],sol
    def projB(y,R):
        c=EP.T@(gPv*y[:8]); B=list(c*np.exp(DpP*H*R)/eps)
        if tach:
            cT=eT@(gPv*y[:8]); cTd=eT@(gPv*y[8:])
            B+=[(2*cT+cTd/H)*math.exp(H*R)/eps, -(cT+cTd/H)*math.exp(2*H*R)/eps]
        return np.array(B)
    def packB(g):
        B=np.zeros(nB); B[:nP]=EP.T@(gPv*np.asarray(g['wR']))
        if tach: B[nP:]=g['ab']
        return B
    def unpackB(B): return dict(wR=(EP@B[:nP]).tolist(), ab=(B[nP:].tolist() if tach else None))
    scale=np.concatenate([np.ones(8),np.ones(8)/H])/eps
    def Mfun(z,rm,r1x):
        f=fwd(z[:n],rm)
        if f is None: return None
        b=bwd(z[n:],r1x,rm)
        if b is None: return None
        return (f[0]-b[0])*scale, f[0], b[0]
    def jacM(z,f0,b0,rm,r1x,h,hB):
        J=np.zeros((16,n+nB))
        for j in range(n):
            e=np.zeros(n); e[j]=h
            f=fwd(z[:n]+e,rm)
            if f is None: return None
            J[:,j]=(f[0]-f0)*scale/h
        for j in range(nB):
            e=np.zeros(nB); e[j]=hB*max(1.0,abs(z[n+j]))
            b=bwd(z[n:]+e,r1x,rm)
            if b is None: return None
            J[:,n+j]=-(b[0]-b0)*scale/e[j]
        return J
    def newton(z,rm,r1x,h,hB,tol,maxJ,maxit):
        r=Mfun(z,rm,r1x)
        if r is None: return z,np.inf,['init fail']
        M,f0,b0=r; nr=float(np.max(np.abs(M))); lg=['%.0e'%nr]
        J=None; fresh=False; nJ=0
        for it in range(maxit):
            if nr<tol: break
            if time.time()-T_GLOBAL0>DEADLINE+25: lg.append('TIME'); break
            if J is None:
                J=jacM(z,f0,b0,rm,r1x,h,hB); nJ+=1; fresh=True
                if J is None: lg.append('jacfail'); break
            dz=-np.linalg.solve(J,M)
            fac=1.0; ok=False
            for k in range(6):
                rr=Mfun(z+fac*dz,rm,r1x)
                if rr is not None:
                    nn=float(np.max(np.abs(rr[0])))
                    if nn<nr: ok=True; break
                if nr<1e-3: break
                fac*=0.5
            if not ok:
                if fresh or nJ>=maxJ: lg.append('stop'); break
                J=None; continue
            ratio=nn/nr
            z=z+fac*dz; M,f0,b0=rr; nr=nn; fresh=False; lg.append('%.0e'%nr)
            if (ratio>0.2 or fac<1) and nJ<maxJ and nr>30*tol: J=None
        return z,nr,lg
    # ---- stage A: match at the wall, outer boundary at min(r1,1/H) (robust: all integrations follow growing modes)
    z=np.concatenate([0.01*np.ones(n),0.01*np.ones(nB)])
    if guess is not None and guess.get('A') is not None:
        z[:n]=ED.T@(gDv*np.asarray(guess['A']['wL'])); z[n:]=packB(guess['A'])
    z,nA,lgA=newton(z,0.0,min(1.0,c1)/H,1e-3,1e-3,1e-5,4,20)
    out['logA']=lgA
    if not (nA<1e-3):
        out['fail']='stage A failed'; return out
    gA=unpackB(z[n:]); gA['wL']=(ED@z[:n]).tolist(); out['gA']=gA; out['gC']=None
    out['conv']=True
    if not full: return out
    # ---- stage C: the prescribed problem (r0, r1) with a fitting point r_m inside the right region
    rm=min(1.0,0.5*c1)/H; lgC=[]
    Rl=[min(c1,2.0)/H]+([r1] if c1>2.0+1e-9 else [])
    for k,R in enumerate(Rl):
        if k==0:
            if guess is not None and guess.get('C') is not None:   # pick the better outer-data guess
                zc=np.concatenate([z[:n],packB(guess['C'])])
                ra=Mfun(z,rm,R); rc=Mfun(zc,rm,R)
                na=np.inf if ra is None else np.max(np.abs(ra[0])); nc=np.inf if rc is None else np.max(np.abs(rc[0]))
                if nc<na: z=zc
        else:     # extend the outer radius: carry the outer data forward and re-project on the stable subspace
            ya=bwd(z[n:],Rl[k-1],Rl[k-1])[0]
            yb=solve_ivp(rhsR,[Rl[k-1],R],ya,**KW).y[:,-1]
            z=np.concatenate([z[:n],projB(yb,R)]); lgC.append('|')
        z,nC,lg=newton(z,rm,R,1e-3,1e-3,2e-5,2,7); lgC+=lg
        if k==0 and nC<1e-2: out['gC']=unpackB(z[n:])
    out['matchRes']=nC; out['logC']=lgC
    At=z[:n]; B=z[n:]
    out['At']=At.tolist()
    if tach: out['ab']=B[nP:].tolist()
    fr=[f for f in (0.5,1.0,1.5,2.0,2.5) if f<=c1+1e-9]
    L=left(At)
    pw=L['pw']; dL=L['dL']; dR=L['dR']; Gw=L['Gw']; Tw=L['Tw']
    hL = sqrt((0.5*np.sum(Gw*dL*dL) - fin_v(*pw,a,delta,lam))/3)
    hR = sqrt((0.5*np.sum(Gw*dR*dR) - fout_v(*pw,a))/3)
    out.update(F=float(hL-hR-Tw/2),hL=hL,hR=hR,Tw=Tw,phiw=((pw-P)/eps).tolist())
    def proj(yy,r):
        cT=eT@(gPv*yy[:8]); cTd=eT@(gPv*yy[8:])
        return float((2*cT+cTd/H)*math.exp(H*r)), float(-(cT+cTd/H)*math.exp(2*H*r))
    y0=np.concatenate([pw-P,dR])
    if tach:
        try:
            pts={}
            teF=[f_/H for f_ in fr if f_/H<=rm*(1+1e-12)]
            sF=solve_ivp(rhsR,[0,rm],y0,t_eval=[min(t_,rm) for t_ in teF],**KW)
            for k,t_ in enumerate(sF.t): pts[round(t_*H,6)]=sF.y[:,k]
            teB=[f_/H for f_ in fr if rm*(1+1e-12)<f_/H<r1*(1-1e-12)][::-1]
            if teB:
                sB=bwd(B,r1,teB[-1],te=teB)[1]
                for k,t_ in enumerate(sB.t): pts[round(t_*H,6)]=sB.y[:,k]
            pts[round(c1,6)]=bwd(B,r1,r1)[0]
            aa=[proj(pts[round(f_,6)],f_/H) for f_ in fr]
            out['a1']=[x[0] for x in aa]; out['a2']=[x[1] for x in aa]; out['fr']=fr; out['eT']=eT.tolist()
        except Exception as ex: out['a_err']=repr(ex)
    # ---- prescribed single-shooting residual: forward integration wall -> r1
    thr=devP(pw-P)+0.7
    def ev(r,y): return thr-devP(y)
    ev.terminal=True
    out['fwdRes']=float('nan'); out['fwd_a']=None
    try:
        sr=solve_ivp(rhsR,[0,r1],y0,t_eval=[f_/H for f_ in fr],events=[ev],**KW)
        if sr.status==0 and isinstance(sr.y,np.ndarray) and sr.y.shape[1]==len(fr):
            y1=sr.y[:,-1]
            c=EP.T@(gPv*y1[:8]); cd=EP.T@(gPv*y1[8:])
            out['fwdRes']=float(np.max(np.abs((cd+DpP*H*c)*np.exp(DmP*H*r1)/eps)))
            if tach: out['fwd_a']=[proj(sr.y[:,k],f_/H) for k,f_ in enumerate(fr)]
    except Exception: pass
    out['cnt']=cnt; out['time']=time.time()-tstart
    return out

def chain(arg):
    jobs, use_guess = arg     # jobs: list of (jobtuple, full)
    outs=[]; hA=[]; hC=[]
    def do(jb,g,full=True):
        try: return run(jb,g,full)
        except Exception:
            import traceback
            return dict(fail='EXC', args=jb, err=traceback.format_exc()[-600:])
    def extrap(hist,e):
        if not hist: return None
        if len(hist)==1: return hist[-1][1]
        (e1,g1),(e2,g2)=hist[-2],hist[-1]; w=(e-e2)/(e2-e1); g={}
        for k in g2:
            g[k]=None if g2[k] is None else (np.array(g2[k])+w*(np.array(g2[k])-np.array(g1[k]))).tolist()
        return g
    def mkguess(e):
        if not use_guess: return None
        return dict(A=extrap(hA,e),C=extrap(hC,e))
    def record(e,o):
        hA.append((e,o['gA']))
        if o.get('gC') is not None: hC.append((e,o['gC']))
    for jb,full in jobs:
        if time.time()-T_GLOBAL0 > DEADLINE:
            if full: outs.append(dict(skipped=True,args=jb))
            continue
        o=do(jb,mkguess(jb[2]),full)
        if not o.get('conv') and use_guess and hA and time.time()-T_GLOBAL0 < DEADLINE:
            em=0.5*(hA[-1][0]+jb[2])
            mid=do((jb[0],jb[1],em,jb[3],jb[4]),mkguess(em),False)
            if mid.get('conv'):
                record(em,mid); o=do(jb,mkguess(jb[2]),full); o['via_mid']=True
        if full: outs.append(o)
        if o.get('conv'): record(jb[2],o)
    return outs

def sh(v,fmt='%.7g'): return '['+' '.join(fmt%z for z in v)+']'
def report(o):
    if 'F' not in o:
        print('## FAILED/SKIPPED',{k:o[k] for k in o if k in('s','lam','eps','c0','c1','fail','args','skipped','err','logA','logC')},flush=True); return
    e=o['eps']; F=o['F']
    print(f"## s={o['s']:+d} lam={o['lam']} eps={e} r0={o['c0']}/Hd r1={o['c1']}/H Hd={o['Hd']:.10f} gradP={o['gradP']:.1e} gradD={o['gradD']:.1e} nm(P,D)=({o['n_mP']},{o['n_mD']}) max|muD-muP|={np.max(np.abs(np.array(o['muD'])-np.array(o['muP']))):.0e} matchRes={o['matchRes']:.1e} fwdRes(spec)={o['fwdRes']:.1e} shoots={o['cnt']} t={o['time']:.0f}s mid={o.get('via_mid',False)}")
    print(f" F={F:.6e} F/e2={F/e**2:.6e} F/e3={F/e**3:.6e} F/e4={F/e**4:.6e} Tm/eps={o['Tw']/e:.9f} hL={o['hL']:.11f} hR={o['hR']:.11f}")
    print(' (phiw-P)/eps='+sh(o['phiw'],'%.8f'))
    if 'a1' in o:
        print(' r*H:'+sh(o['fr'],'%.1f')+' a1/eps='+sh([z/e for z in o['a1']],'%.4e')+' a1/eps2='+sh([z/e**2 for z in o['a1']],'%.4e')+' a2/eps='+sh([z/e for z in o['a2']],'%.8f'))
    if 'a_err' in o: print(' a_err',o['a_err'])
    if not (o['fwdRes']<1e-4): print(' logA='+' '.join(o['logA'])+' | logC='+' '.join(o['logC']))
    print(end='',flush=True)

if __name__=='__main__':
    E=[(0.01,True),(0.02,True),(0.04,True),(0.08,True),(0.12,False),(0.16,True)]
    chains=[([((-1,lam,e,2.0,2.0),f) for e,f in E],True) for lam in [1,2,0.5,3]]
    chains.append(([((-1,1,0.04,1.5,1.5),True),((-1,1,0.04,2.0,2.5),True),((-1,1,0.04,2.5,2.0),True)],False))
    chains.append(([((1,1,0.02,2.0,2.0),True),((1,1,0.08,2.0,2.0),True)],True))
    chains.append(([((1,2,0.02,2.0,2.0),True),((1,2,0.08,2.0,2.0),True)],True))
    print('build',time.time()-T_GLOBAL0,flush=True)
    allres=[]
    with Pool(5) as p:
        for outs in p.imap_unordered(chain, chains, chunksize=1):
            for o in outs: allres.append(o); report(o)
    print('run time',time.time()-T_GLOBAL0)
    json.dump(allres, open('results_final.json','w'), default=lambda x: None)
    for sgn in (-1,1):
        for o in allres:
            if 'F' in o and o['s']==sgn:
                print('spectrum s=%+d: mu_P='%sgn+sh(o['muP'],'%.6f')+' mu_D='+sh(o['muD'],'%.6f')); break
    print('SLOPES d log|F|/d log eps (s=-1, r0=2/Hd, r1=2/H)')
    for lam in [1,2,0.5,3]:
        rr=[o for o in allres if 'F' in o and o['s']==-1 and o['lam']==lam and o['c0']==2.0 and o['c1']==2.0]
        rr.sort(key=lambda o:o['eps'])
        print(' lam=%g: '%lam+' '.join('F(%g)=%.4e'%(o['eps'],o['F']) for o in rr))
        print('   '+' '.join(f"[{A['eps']}->{B['eps']}]: {math.log(abs(B['F']/A['F']))/math.log(B['eps']/A['eps']):.3f}" for A,B in zip(rr[:-1],rr[1:]))+'  signs: '+''.join('+' if o['F']>0 else '-' for o in rr))
