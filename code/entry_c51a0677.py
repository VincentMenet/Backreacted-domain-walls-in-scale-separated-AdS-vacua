
import sympy as sp
H,rho,X,x,c,lam,eps=sp.symbols('H rho X x c lambda epsilon',positive=True)
d,C=sp.symbols('d C',real=True)
# (1)
xr=sp.sinh(H*rho); a=xr/H
f1=lambda x:2/(1+sp.sqrt(1+x**2)); f2=lambda x:2/(sp.sqrt(1+x**2)-1)
for name,f in (('f1',f1),('f2',f2)):
    ph=f(xr)
    ode=sp.diff(ph,rho,2)+3*sp.diff(a,rho)/a*sp.diff(ph,rho)+2*H**2*ph
    print(name,'numeric ODE check:',[sp.N(ode.subs({H:sp.Rational(7,5),rho:v}),30) for v in (sp.Rational(1,3),2)])
    ph2=f(xr).subs(sp.sqrt(1+xr**2),sp.cosh(H*rho))
    ode2=sp.diff(ph2,rho,2)+3*sp.diff(a,rho)/a*sp.diff(ph2,rho)+2*H**2*ph2
    print(name,'ODE residual (sqrt(1+sinh^2)=cosh):',sp.simplify(ode2.rewrite(sp.exp)))
    print(name,'series at rho=0:',sp.series(ph2,rho,0,3))
for name,f in (('f1',f1),('f2',f2)):
    g=f(x)
    print(name,'x-form residual:',sp.simplify((1+x**2)*sp.diff(g,x,2)+x*sp.diff(g,x)+3*(1+x**2)/x*sp.diff(g,x)+2*g))
# (2)
print('f1 large x:',sp.series(f1(x),x,sp.oo,5))
print('f2 large x:',sp.series(f2(x),x,sp.oo,5))
# (3)
E,B=sp.symbols('E B')
s=sp.sqrt(1+X**2)
j=-2*H*d
sol=sp.solve([E*f1(X)+B*f2(X)-d,(E*sp.diff(f1(x),x).subs(x,X)+B*sp.diff(f2(x),x).subs(x,X))*H*s-j],[E,B],dict=True)[0]
Es=sp.simplify(sol[E]); Bs=sp.simplify(sol[B])
print('E=',Es,' B=',Bs)
BpE=sp.simplify(Bs+Es); BmE=sp.simplify(Bs-Es)
print('B+E=',BpE,' B-E=',BmE)
print('B+E - d(s-X):',sp.simplify(BpE-d*(s-X)))
print('B-E - d(sX-X^2/2-1):',sp.simplify(BmE-d*(s*X-X**2/2-1)))
print('B+E series:',sp.series(BpE,X,sp.oo,4),' B-E series:',sp.series(BmE,X,sp.oo,3))
# (4)
alpha=sp.simplify(2*(BpE+C)); beta=sp.simplify(2*(BmE-C))
print('alpha=',alpha,' beta=',beta)
print('alpha - (2C+2d(s-X)):',sp.simplify(alpha-(2*C+2*d*(s-X))),' beta-(2d(sX-X^2/2-1)-2C):',sp.simplify(beta-(2*d*(s*X-X**2/2-1)-2*C)))
Calt=sp.simplify(sp.solve(beta,C)[0]); Cstd=sp.simplify(sp.solve(alpha,C)[0])
print('C_alt=',Calt,' series:',sp.series(Calt,X,sp.oo,3))
print('C_std=',Cstd,' series:',sp.series(Cstd,X,sp.oo,4))
# sign: sX - X^2/2 -1 >0?  (sX)^2-(X^2/2+1)^2 = X^4+X^2 - X^4/4 - X^2 -1 = 3X^4/4-1
g=s*X-X**2/2-1
print('root of C_alt/d:',sp.solve(sp.Eq(3*X**4/4-1,0),X), [sp.N(g.subs(X,v)) for v in (sp.Rational(1,2),1,sp.sqrt(2)/3**sp.Rational(1,4),2,10)])
# (5)
L=sp.simplify(sp.diff(f1(x),x)*H*sp.sqrt(1+x**2)/f1(x)).subs(x,X)
print('L=',L,' check vs -H*X/(1+s):',sp.simplify(L+H*X/(1+s)),' vs -H(s-1)/X:',sp.simplify(L+H*(s-1)/X))
print('L series:',sp.series(L,X,sp.oo,3))
# (6)
gamma=C*f1(X)
# leading: gamma ~ 2C/X, 1/X^2 = c*gamma => C = 1/(2 c X)
Cl=sp.solve(sp.Eq(1/X**2,c*2*C/X),C)[0]
print('C leading=',Cl)
al_full=alpha.subs(C,Cl); be_full=beta.subs(C,Cl)
al_lead=sp.series(al_full,X,sp.oo,2).removeO(); be_ser=sp.series(be_full,X,sp.oo,1)
print('alpha(X) series:',sp.series(al_full,X,sp.oo,3))
print('beta(X) series:',be_ser)
be_lead=d*X**2-1/(c*X)
print('beta leading - check:',sp.simplify(be_ser.removeO()-be_lead))
Xalt3=sp.solve(sp.Eq(d*X**3-1/c,0),X**3) if False else 1/(c*d)
print('X_alt^3 = 1/(c d)')
cv=4*sp.sqrt(14)*lam/(21*(1+lam**2)); dv=eps*5/sp.sqrt(14)
X3=sp.simplify(1/(cv*dv)); print('X_alt^3=',X3)
# also exact-C (using gamma=C f1 exactly, 1/X^2=c gamma) variant for comparison
for (l,e) in ((1,sp.Rational(2,100)),(1,sp.Rational(1,100)),(2,sp.Rational(4,100))):
    v=X3.subs({lam:l,eps:e}); Xa=sp.root(v,3)
    # refined: solve exact beta=0 with C = (1+s)/(2 c X^2)
    cc=cv.subs(lam,l); dd=dv.subs(eps,e)
    Xs=sp.Symbol('Xs',positive=True); ss=sp.sqrt(1+Xs**2)
    ref=sp.nsolve(2*dd*(ss*Xs-Xs**2/2-1)-2*(1+ss)/(2*cc*Xs**2),Xs,float(Xa))
    print((l,float(e)),'X_alt^3=',v,' X_alt=',sp.N(Xa,12),' alpha_lead at X_alt=',sp.N((1/(cc*Xa)+dd/Xa),10),' [refined exact-linear root:',ref,']')
