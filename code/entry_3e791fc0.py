
import sympy as sp
t1,t2,t3,u=sp.symbols('t1 t2 t3 u',positive=True)
b1,b2,b3,xi=sp.symbols('b1 b2 b3 xi',real=True)
psi=sp.symbols('psi',positive=True)
lam=sp.symbols('lam',positive=True)
I=sp.I
T1,T2,T3,U=b1+I*t1,b2+I*t2,b3+I*t3,xi+I*u
X1,X2,X3,XU=sp.symbols('X1 X2 X3 XU')
Wx=X1*X2*X3-sp.Rational(3,5)*(X1+X2+X3)-sp.Rational(8,5)*XU
sub={X1:T1,X2:T2,X3:T3,XU:U}
W=Wx.subs(sub)
eK=1/(8*t1*t2*t3*u**4)
def abs2(z):
    z=sp.expand(z); return sp.expand(sp.re(z)**2+sp.im(z)**2)
ts=[t1,t2,t3]; Xs=[X1,X2,X3]
V=0
for ti,Xi in zip(ts,Xs):
    D=sp.diff(Wx,Xi).subs(sub)+I/(2*ti)*W
    V+=4*ti**2*abs2(D)
DU=sp.diff(Wx,XU).subs(sub)+2*I/u*W
V+=u**2*abs2(DU)
V-=3*abs2(W)
V=sp.simplify(eK*sp.expand(V))
phi=[t1,t2,t3,u,b1,b2,b3,xi]
G=sp.diag(1/(2*t1**2),1/(2*t2**2),1/(2*t3**2),2/u**2,1/(2*t1**2),1/(2*t2**2),1/(2*t3**2),2/u**2)
H=sp.sqrt(2)/5
c,s=sp.cos(psi),sp.sin(psi)
curve={t1:c,t2:c,t3:c,u:c,b1:-s,b2:-s,b3:-s,xi:s}
phic=[curve[f] for f in phi]
dpsi=-2*H*s*c**sp.Rational(-5,2)
ddpsi=sp.diff(dpsi,psi)*dpsi
hA=H*c**sp.Rational(-7,2)
# (1)
Vc=sp.simplify(V.subs(curve))
print('V on curve:',Vc)
print('V - target:',sp.simplify(Vc-(1-7*sp.cos(2*psi))/(25*c**7)))
# vacuum check
print('V at psi=0:',Vc.subs(psi,0),' -3H^2=',-3*H**2)
dV=[sp.diff(V,f).subs(curve) for f in phi]
print('dV on curve:',[sp.simplify(x) for x in dV])
p1=[sp.diff(f,psi)*dpsi for f in phic]
p2=[sp.diff(f,psi,2)*dpsi**2+sp.diff(f,psi)*ddpsi for f in phic]
res=[]
names=[]
for i in range(3):
    ti,bi=phic[i],phic[4+i]
    r=p2[i]-((p1[i]**2-p1[4+i]**2)/ti-3*hA*p1[i]+2*ti**2*dV[i]); res.append(r); names.append('t%d'%(i+1))
r=p2[3]-((p1[3]**2-p1[7]**2)/phic[3]-3*hA*p1[3]+phic[3]**2/2*dV[3]); res.append(r); names.append('u')
for i in range(3):
    ti=phic[i]
    r=p2[4+i]-(2*p1[i]*p1[4+i]/ti-3*hA*p1[4+i]+2*ti**2*dV[4+i]); res.append(r); names.append('b%d'%(i+1))
r=p2[7]-(2*p1[3]*p1[7]/phic[3]-3*hA*p1[7]+phic[3]**2/2*dV[7]); res.append(r); names.append('xi')
Gc=G.subs(curve)
p1v=sp.Matrix(p1)
kin=sp.simplify((p1v.T*Gc*p1v)[0])
print('phi\'G phi\':',kin)
res.append(3*hA**2-(kin/2-Vc)); names.append('constraint')
res.append(sp.diff(hA,psi)*dpsi+kin/2); names.append('hAprime')
allzero=True
for n,r in zip(names,res):
    rs=sp.simplify(sp.trigsimp(sp.simplify(r)))
    nums=[sp.N(r.subs(psi,v),20) for v in (sp.Rational(1,10),sp.Rational(1,2),1)]
    print(n,'residual:',rs,' numeric:',nums)
    if rs!=0: allzero=False
print('ALL RESIDUALS ZERO:',allzero)
# (3)
ratio=sp.simplify(dpsi/hA)
print('dpsi/dA =',ratio,' check vs -sin(2psi):',sp.simplify(ratio+sp.sin(2*psi)))
A=sp.symbols('A',real=True); C=sp.symbols('C',positive=True)
# integral of dpsi/(-sin 2psi) = A + const
integ=sp.integrate(1/(-sp.sin(2*psi)),psi)
print('int dpsi/(-sin2psi) =',sp.simplify(integ), ' check d/dpsi[-(1/2)log tan psi]:',sp.simplify(sp.diff(-sp.log(sp.tan(psi))/2,psi)+1/sp.sin(2*psi)))
sol=sp.atan(C*sp.exp(-2*A))
print('check psi=atan(C e^{-2A}):',sp.simplify(sp.diff(sol,A)+sp.sin(2*sol)))
x=sp.symbols('x')
print('series psi in x=e^{-A}:',sp.series(sp.atan(C*x**2),x,0,16))
# (4)
Wf=H*c**sp.Rational(-7,2)
dphi=sp.Matrix([sp.diff(f,psi) for f in phic])
Gpp=sp.simplify((dphi.T*Gc*dphi)[0])
print('Gpp =',Gpp)
print('hA-Wf:',sp.simplify(hA-Wf),' psi\' + (2/Gpp) dWf/dpsi:',sp.simplify(dpsi+2/Gpp*sp.diff(Wf,psi)))
# also check V = (2/Gpp) Wf'^2 - 3 Wf^2 along curve
print('V - (2/Gpp Wf_psi^2 - 3Wf^2):',sp.simplify(Vc-(2/Gpp*sp.diff(Wf,psi)**2-3*Wf**2)))
# compare with |e^{K/2}W| on curve
Wc=sp.simplify(W.subs(curve)); eKc=sp.simplify(eK.subs(curve))
print('W on curve:',sp.simplify(sp.expand(Wc)),' |W|^2:',sp.simplify(abs2(Wc)),' e^K|W|^2:',sp.simplify(eKc*abs2(Wc)),' Wf^2:',sp.simplify(Wf**2))
# (5)
eKh=sp.sqrt(eKc); print('exp(K/2) =',sp.simplify(eKh))
inner=sp.factor(sp.simplify(sp.expand(((lam+curve[b2])**2+curve[t2]**2)*((1/lam+curve[b3])**2+curve[t3]**2))))
print('product under sqrt:',inner)
diff_=sp.simplify(sp.expand(((lam+curve[b2])**2+curve[t2]**2)*((1/lam+curve[b3])**2+curve[t3]**2)-(lam+1/lam-2*s)**2))
print('product - (lam+1/lam-2 sin)^2 =',diff_)
Tm=sp.simplify(2*eKh*(lam+1/lam-2*s))
print('Tm/eps =',Tm)
