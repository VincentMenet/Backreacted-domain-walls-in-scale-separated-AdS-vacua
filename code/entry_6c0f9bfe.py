
import sympy as sp, mpmath as mp
rho=sp.symbols('rho',positive=True)
al,be,g=sp.symbols('alpha beta g',real=True)
d,c=sp.symbols('d c',positive=True)
Y,t,u=sp.symbols('Y t u',positive=True)
# ---------- PART 1
s=sp.cosh(rho);x=sp.sinh(rho)
pin=d+g*(s-1)/x**2; pout=(al*s+be)/x**2
print('1a',sp.simplify((sp.diff(pin,rho,2)+3*sp.coth(rho)*sp.diff(pin,rho)+2*pin-2*d).rewrite(sp.exp)),
      sp.simplify((sp.diff(pout,rho,2)+3*sp.coth(rho)*sp.diff(pout,rho)+2*pout).rewrite(sp.exp)),sp.limit(pin,rho,0))
xx=sp.symbols('x',positive=True)
print('1b',sp.series((al*sp.sqrt(1+xx**2)+be)/xx**2,xx,sp.oo,4))
st=(t+1/t)/2; xt=(t-1/t)/2
Dt=lambda f: sp.together(t*sp.diff(f,t))
pin_t=d+g*(st-1)/xt**2; pout_t=(al*st+be)/xt**2
sol=sp.solve([sp.together((pout_t-pin_t).subs(t,Y)), sp.together((Dt(pout_t)-Dt(pin_t)+2*d).subs(t,Y))],[g,be],dict=True)[0]
print('1c g=',sp.collect(sp.expand(sol[g]),[al,d],sp.factor),' beta=',sp.collect(sp.expand(sol[be]),[al,d],sp.factor))
Dfull=sp.factor(al+sol[be]); print('D=',Dfull)
XY=(Y-1/Y)/2; SY=(Y+1/Y)/2
Dh=(Y-1)**3*(Y+3)/(4*Y**2); D=d*Dh
print('D checks',sp.simplify(Dfull-D),sp.simplify(Dh-(2*(XY+1)*(SY-1)-XY**2)))
# ---------- PART 2
Iin=sp.integrate(sp.apart(sp.together(xt**3*(Dt(pin_t)**2/2-(pin_t-d)**2)/t),t),(t,1,Y))
Fout=sp.integrate(sp.apart(sp.together(xt**3*(Dt(pout_t)**2/2-pout_t**2)/t),t),t)
lim=sp.limit(sp.together(Fout+sp.Rational(1,2)*xt**3*pout_t**2),t,sp.oo); print('finite limit:',sp.simplify(lim))
I=sp.simplify((Iin+lim-Fout.subs(t,Y)-2*d*XY**3*pin_t.subs(t,Y)).subs(sol))
R=sp.factor(sp.simplify((I-al**2/2+al*D)/d**2)); print('R=',R,R.free_symbols)
dr=lambda f: Y*sp.diff(f,Y)
P=sp.factor(sp.together(XY**3-SY**3+3*SY-2)); print('P=',P)
s0=al**2/2-al*D+sp.Rational(4,3)*d/c*P
print('2a',sp.simplify(sp.diff(s0,al)+(D-al)))
ds=sp.factor(dr(s0)); afam=sp.factor(sp.solve(ds,al)[0]); bfam=D-afam
print('alpha_fam=',afam,' XS check',sp.simplify(afam-2*(SY+1)/(c*(XY+SY)*(2*SY-XY+1))))
gfam=afam-2*d/Y; print('gamma_fam=',sp.collect(sp.expand(sp.factor(gfam*(SY-1)/XY**2)),[d,c],sp.factor))
G=sp.symbols('G'); pinG=d+G*(st-1)/xt**2
gam=(pinG-d).subs(t,Y); gamP=(t*sp.diff(pinG,t)).subs(t,Y)
res=d/3*(gamP+gam*(3*SY/XY-1))-(2*d/(3*c))*(SY-XY)/XY
print('2c g_Israel-alpha_fam',sp.simplify(sp.solve(sp.together(res),G)[0]-afam),' ds0/drho + 6X^3*res(g->alpha) =',sp.simplify(ds+6*XY**3*res.subs(G,al)))
Yu=(1+sp.sqrt(1+u**2))/u
ser=lambda e,n=4: sp.series(sp.simplify(e.subs(Y,Yu)),u,0,n)
print('2d',ser(afam*c*XY),'|',ser(Dh/XY**2),'|',ser(P/XY),'|',ser(Dh/(afam*c)/XY**3))
# ---------- PART 3
eq3a=sp.factor(sp.simplify(afam*c/Dh)); print('3a c*d=',eq3a,' d/drho:',sp.factor(dr(eq3a)))
sar=sp.factor(dr(sp.diff(s0,al))); srr=sp.factor(sp.simplify(dr(dr(s0)).subs(al,afam))); det=sp.factor(sp.simplify(srr-sar**2))
print('s_ar',sar,'s_rr',srr,'det',det)
num=sp.fraction(sp.together(det))[0]
big=[f for f,m in sp.factor_list(num)[1] if sp.degree(f,Y)==8][0]
print('det poly coeffs in Y-1:',sp.Poly(sp.expand(big.subs(Y,1+u)),u).all_coeffs())
Gam=sp.simplify(s0.subs(al,afam)); sval=sp.simplify(s0.subs(al,D))
print('3c',sp.simplify(dr(Gam)+bfam*dr(afam)),sp.simplify(dr(sval)+bfam*dr(D)))
dafam=sp.factor(dr(afam)); dD=sp.factor(dr(D)); dbfam=sp.simplify(dr(bfam))
print('dafam',dafam,'dD',dD,'det+dbfam*dD',sp.simplify(det+dbfam*dD),'srr-dafam*dD',sp.simplify(srr-dafam*dD))
a,y,Xv=sp.symbols('a y X',positive=True)
X0=(c*d)**sp.Rational(-1,3); A0=1/(c*X0)
print('3d',sp.expand(sp.simplify((al**2/2-al*d*Xv**2+2*d*Xv/c).subs({al:a*A0,Xv:y*X0})/A0**2)), sp.Matrix([[1,-2],[-2,-2]]).eigenvals())
mp.mp.dps=30
def nums(cv,dv,table=False):
    cd=mp.mpf(sp.N(cv*dv,30)); f=sp.lambdify(Y,eq3a,'mpmath')
    Ys=mp.findroot(lambda z:f(z)-cd, 2*cd**(-mp.mpf(1)/3)); Xs=(Ys-1/Ys)/2
    sub={c:cv,d:dv}
    ev=lambda e,**k: sp.N(e.subs(sub).subs(Y,Ys),12)
    A=ev(afam); sv=sp.N(s0.subs(sub).subs({al:afam.subs(sub)}).subs(Y,Ys),12)
    h12=ev(sar); h22=ev(srr); tr=1+h22; dt=h22-h12**2; rt=sp.sqrt(tr**2/4-dt)
    X0v=sp.N(X0.subs(sub),12); A0v=sp.N(A0.subs(sub),12)
    print('c',sp.N(cv,12),'d',sp.N(dv,12),'Y*',mp.nstr(Ys,12),'X*',mp.nstr(Xs,12),'alpha*',A,'D*',ev(D),'s0*',sv)
    print(' s_ar',h12,'s_rr',h22,'det',dt,'eig',tr/2+rt,tr/2-rt)
    print(' X0',X0v,'A0',A0v,'1.5A0^2',1.5*A0v**2,'X*/X0',sp.N(Xs/X0v,8),'alpha*/A0',sp.N(A/A0v,8),'s0*/(1.5A0^2)',sp.N(sv/(1.5*A0v**2),8))
    if table:
        for Xn in ['13.77','9.04','6.59','4.80','3.49','2.52','1.79']:
            Xq=sp.Rational(Xn); Yn=Xq+sp.sqrt(1+Xq**2)
            print(' ',Xn,[sp.N(e.subs(sub).subs(Y,Yn),8) for e in [afam,bfam,D,Gam,sval]])
nums(4*sp.sqrt(14)/42, 5*sp.Rational(2,100)/sp.sqrt(14), True)
nums(4*sp.sqrt(14)/21*sp.Rational(2,5), 5*sp.Rational(4,100)/sp.sqrt(14))
