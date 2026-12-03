
import sympy as sp
from sympy import Rational as R, sqrt, I
t1,t2,t3,u=sp.symbols('t1 t2 t3 u',positive=True)
b1,b2,b3,xi=sp.symbols('b1 b2 b3 xi',real=True)
lam,mu,eps=sp.symbols('lam mu eps',positive=True)
phi=[t1,t2,t3,u,b1,b2,b3,xi]
T1c,T2c,T3c,Uc=sp.symbols('T1c T2c T3c Uc')
Ts=[T1c,T2c,T3c]; ts=[t1,t2,t3]
csub={T1c:b1+I*t1,T2c:b2+I*t2,T3c:b3+I*t3,Uc:xi+I*u}
eK=1/(8*t1*t2*t3*u**4)
def abs2(z):
    re,im=sp.expand(z).as_real_imag(); return sp.expand(re**2+im**2)
def Vof(W):
    tot=0
    for Tc,t in zip(Ts,ts):
        tot+=4*t**2*abs2((sp.diff(W,Tc)+I/(2*t)*W).subs(csub))
    tot+=u**2*abs2((sp.diff(W,Uc)+2*I/u*W).subs(csub))
    tot-=3*abs2(W.subs(csub))
    return eK*sp.expand(tot)
X2,X3=sp.symbols('X2 X3',positive=True)
for s in (-1,1):
    a=R(3,5)*s; delta=-s*eps
    Wout=T1c*T2c*T3c+a*(T1c+T2c+T3c)-R(8,5)*Uc
    Win=Wout+delta*(lam+T2c)*(1/lam+T3c)
    Vin=Vof(Win)
    # eps small: |a+delta*mu| = 3/5 - eps/lam, |a+delta*lam| = 3/5 - eps*lam ; parametrize eps, lam through X2, X3 implicitly:
    # X2 = 1 - 5 eps/(3 lam), X3 = 1 - 5 eps lam/3  -> eps/lam = 3(1-X2)/5, eps*lam = 3(1-X3)/5
    pt={b1:-delta,b2:0,b3:0,xi:R(5,8)*delta*(1-a),t1:sqrt(X2*X3),t2:sqrt(X3/X2),t3:sqrt(X2/X3),u:sqrt(X2*X3)}
    x2=1-5*eps/(3*lam); x3=1-5*eps*lam/3
    val=Vin.subs(pt)
    diff=sp.simplify(sp.simplify(sp.expand(val*(X2*X3)**R(3,2))).subs({X2:x2,X3:x3})+R(6,25))
    grads=[sp.simplify(sp.simplify(sp.diff(Vin,p).subs(pt)).subs({X2:x2,X3:x3})) for p in phi]
    print("s =",s,"symbolic grad:",grads,"; V_in*(x2 x3)^(3/2)+6/25 =",diff)
