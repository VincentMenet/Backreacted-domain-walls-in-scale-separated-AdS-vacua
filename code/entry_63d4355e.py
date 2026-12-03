
import time, math
T0=time.time()
from flint import arb, arb_series, ctx
import mpmath as mp, sympy as sp
PREC=600; NORD=150; TOL_EXP=-155; BUDGET=210
LAMq=(2,1); EPSq=(1,25)
STATE=None
ctx.prec=PREC; ctx.cap=NORD+2; mp.mp.dps=175; ND=178
lam=arb(LAMq[0])/LAMq[1]; eps=arb(EPSq[0])/EPSq[1]
H=arb(2).sqrt()/5
c35=arb(3)/5; c85=arb(8)/5
def rhs(p):
    t1,t2,t3,u,b1,b2,b3,xi=p
    P23r=b2*b3-t2*t3; P23i=b2*t3+t2*b3
    A2r=b1*b3+t1*t3; A2i=b1*t3-t1*b3
    A3r=b1*b2+t1*t2; A3i=b1*t2-t1*b2
    Cr=b1*P23r+t1*P23i; Ci=b1*P23i-t1*P23r
    Zr=Cr-c35*(b1+b2+b3)-c85*xi+eps*(P23r+lam*b3+b2/lam+1)
    Zi=Ci-c35*(t1+t2+t3)+c85*u+eps*(P23i+lam*t3+t2/lam)
    A2r=A2r-c35+eps*(1/lam+b3); A2i=A2i+eps*t3
    A3r=A3r-c35+eps*(lam+b2); A3i=A3i+eps*t2
    N=Zr*Zr+Zi*Zi; u2=u*u
    Win=(N/(8*t1*t2*t3*u2*u2)).sqrt(); WN=Win/N
    Qb1=Zr*(P23r-c35)+Zi*P23i; Qt1=Zr*P23i-Zi*(P23r+c35)
    Qb2=Zr*A2r+Zi*A2i; Qt2=Zi*A2r-Zr*A2i
    Qb3=Zr*A3r+Zi*A3i; Qt3=Zi*A3r-Zr*A3i
    s1=4*t1*t1*WN; s2=4*t2*t2*WN; s3=4*t3*t3*WN; su=u2*WN
    return [2*t1*Win-s1*Qt1,2*t2*Win-s2*Qt2,2*t3*Win-s3*Qt3,2*u*Win-su*c85*Zi,-s1*Qb1,-s2*Qb2,-s3*Qb3,su*c85*Zr]
def taylor(p0,n):
    ser=[arb_series([c],prec=1) for c in p0]
    for k in range(1,n+1):
        F=rhs(ser)
        ser=[arb_series([p0[i]]+[(-c).mid() for c in F[i].integral().coeffs()[1:]],prec=k+1) for i in range(8)]
    return [s.coeffs() for s in ser]
def horner(cs,s):
    acc=arb(0)
    for c in reversed(cs): acc=acc*s+c
    return acc.mid()
sw=5*eps/7; cw=(1-sw*sw).sqrt(); phiw=[cw,cw,cw,cw,-sw,-sw,-sw,sw]
x2=1-5*eps/(3*lam); x3=1-5*eps*lam/3; sq=(x2*x3).sqrt()
Dp=[sq,(x3/x2).sqrt(),(x2/x3).sqrt(),sq,-eps,arb(0),arb(0),eps]
GD=[1/(2*Dp[0]**2),1/(2*Dp[1]**2),1/(2*Dp[2]**2),2/Dp[3]**2]*2
outs=[arb(x)/H for x in [0.5,1,2,4,8,12]]; outlab=[-0.5,-1,-2,-4,-8,-12]
if STATE is None: s_now=arb(0); p=[x.mid() for x in phiw]
else: s_now=arb(STATE[0]); p=[arb(x) for x in STATE[1]]
recs={}
LN10=math.log(10); nsteps=0; send=arb(12)/H
while (s_now<send) and time.time()-T0<BUDGET:
    cs=taylor(p,NORD)
    mn=max(abs(cs[i][NORD]).mid() for i in range(8)); mn1=max(abs(cs[i][NORD-1]).mid() for i in range(8))
    h=0.9*min(math.exp((TOL_EXP*LN10-float(mn.log()))/NORD),math.exp((TOL_EXP*LN10-float(mn1.log()))/(NORD-1)))
    h=arb(h)
    for lab,so in zip(outlab,outs):
        if (so>s_now) and (so<=s_now+h or (so-s_now-h)<arb(10)**-100):
            recs[lab]=[horner(cs[i],so-s_now) for i in range(8)]
    s_now=(s_now+h).mid(); p=[horner(cs[i],h) for i in range(8)]; nsteps+=1
    if min(float(x) for x in p[:4])<0.05 or max(float(x) for x in p[:4])>20: print('EVENT: left box at rH=',-float(s_now*H)); break
print('lam,eps=',LAMq,EPSq,' steps',nsteps,' last h',float(h),' reached rH=',-float(s_now*H),' time',time.time()-T0)
if s_now<send: print('STATE=',repr((s_now.str(ND,radius=False),[x.str(ND,radius=False) for x in p])))
for lab in recs:
    d=[recs[lab][i]-Dp[i] for i in range(8)]
    dist=sum((GD[i]*d[i]*d[i] for i in range(8)),arb(0)).sqrt()
    print('rH=%6.2f  Gdist=%s   t1-u=%s  b1+xi=%s'%(lab,dist.str(12,radius=False),(recs[lab][0]-recs[lab][3]).str(6,radius=False),(recs[lab][4]+recs[lab][7]).str(6,radius=False)))
    print('     phi-D=',[float(x) for x in d])
t1,t2,t3,u,b1,b2,b3,xi=sp.symbols('t1 t2 t3 u b1 b2 b3 xi',real=True)
X=[t1,t2,t3,u,b1,b2,b3,xi]; I=sp.I; le=sp.Rational(*LAMq); ee=sp.Rational(*EPSq)
T1s,T2s,T3s,Us=sp.symbols('T1 T2 T3 U'); sub={T1s:b1+I*t1,T2s:b2+I*t2,T3s:b3+I*t3,Us:xi+I*u}
eK=1/(8*t1*t2*t3*u**4); ts=[t1,t2,t3]; Ts=[T1s,T2s,T3s]
def abs2(e):
    e=sp.expand(e.subs(sub)); return sp.re(e)**2+sp.im(e)**2
Wi=T1s*T2s*T3s-sp.Rational(3,5)*(T1s+T2s+T3s)-sp.Rational(8,5)*Us+ee*(le+T2s)*(1/le+T3s)
Vin=eK*(sum(4*ti**2*abs2(sp.diff(Wi,Ti)+I/(2*ti)*Wi) for ti,Ti in zip(ts,Ts))+u**2*abs2(sp.diff(Wi,Us)+2*I/u*Wi)-3*abs2(Wi))
Zi=sp.expand(((b1-I*t1)*T2s*T3s-sp.Rational(3,5)*(T1s+T2s+T3s)+ee*(le+T2s)*(1/le+T3s)).subs(sub)-sp.Rational(8,5)*(xi-I*u))
Win=sp.sqrt(eK)*sp.sqrt(sp.re(Zi)**2+sp.im(Zi)**2)
Ginv=sp.diag(2*t1**2,2*t2**2,2*t3**2,u**2/2,2*t1**2,2*t2**2,2*t3**2,u**2/2)
grad=lambda f: sp.Matrix([sp.diff(f,x) for x in X])
gW=grad(Win); Rin=2*(gW.T*Ginv*gW)[0]-3*Win**2-Vin; Fs=-2*Ginv*gW
Lm=lambda e: sp.lambdify(X,e,'mpmath',cse=True)
f_Win=Lm(Win); f_F=Lm(Fs); f_R=Lm(Rin); f_gR=Lm(grad(Rin)); f_gV=Lm(grad(Vin)); f_J=Lm(Fs.jacobian(X))
def analyse(pm):
    Fv=f_F(*pm); J=f_J(*pm); pp=J*Fv; hA=f_Win(*pm); gV=f_gV(*pm); res=[]
    for i in range(3):
        ti=pm[i]
        res.append(pp[i]-((Fv[i]**2-Fv[4+i]**2)/ti-3*hA*Fv[i]+2*ti**2*gV[i]))
        res.append(pp[4+i]-(2*Fv[i]*Fv[4+i]/ti-3*hA*Fv[4+i]+2*ti**2*gV[4+i]))
    uu=pm[3]
    res.append(pp[3]-((Fv[3]**2-Fv[7]**2)/uu-3*hA*Fv[3]+uu**2/2*gV[3]))
    res.append(pp[7]-(2*Fv[3]*Fv[7]/uu-3*hA*Fv[7]+uu**2/2*gV[7]))
    return f_R(*pm), mp.norm(f_gR(*pm)), max(abs(x) for x in res), hA
Dm=[mp.mpf(x.str(ND,radius=False)) for x in Dp]
print('Win(D)=',mp.nstr(f_Win(*Dm),20))
for lab in recs:
    pm=[mp.mpf(x.str(ND,radius=False)) for x in recs[lab]]
    R,gRn,er,hA=analyse(pm)
    print('rH=%6.2f  R_in=%s  |grad R_in|=%s  max|EOM res|=%s  Win-Win(D)=%s'%(lab,mp.nstr(R,5),mp.nstr(gRn,5),mp.nstr(er,5),mp.nstr(hA-f_Win(*Dm),8)))
print('total time',time.time()-T0)
