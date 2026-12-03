
import sympy as sp
t1,t2,t3,u=sp.symbols('t1 t2 t3 u',positive=True)
b1,b2,b3,xi=sp.symbols('b1 b2 b3 xi',real=True)
a=sp.Symbol('a',real=True)
ts=[t1,t2,t3]; bs=[b1,b2,b3]
T=[bs[i]+sp.I*ts[i] for i in range(3)]; U=xi+sp.I*u
Tc=sp.symbols('Tc1 Tc2 Tc3'); Uc=sp.Symbol('Uc')
W_h=Tc[0]*Tc[1]*Tc[2]+a*(Tc[0]+Tc[1]+Tc[2])-sp.Rational(8,5)*Uc
sub={Tc[i]:T[i] for i in range(3)}; sub[Uc]=U
W=sp.expand(W_h.subs(sub))
DW=[sp.expand(sp.diff(W_h,Tc[i]).subs(sub)+sp.I/(2*ts[i])*W) for i in range(3)]
DU=sp.expand(sp.diff(W_h,Uc).subs(sub)+2*sp.I/u*W)
def m2(z):
    z=sp.expand(z); r,i=z.as_real_imag(); return sp.expand(r**2+i**2)
Vg=(sum(4*ts[i]**2*m2(DW[i]) for i in range(3))+u**2*m2(DU)-3*m2(W))/(8*t1*t2*t3*u**4)
Vg=sp.together(sp.expand(Vg))
phi=[t1,t2,t3,u,b1,b2,b3,xi]
P={t1:1,t2:1,t3:1,u:1,b1:0,b2:0,b3:0,xi:0}
G0=sp.diag(sp.Rational(1,2),sp.Rational(1,2),sp.Rational(1,2),2,sp.Rational(1,2),sp.Rational(1,2),sp.Rational(1,2),2)
for av in [sp.Rational(3,5),-sp.Rational(3,5)]:
    print('=========== a =',av)
    V=Vg.subs(a,av)
    grad=[sp.nsimplify(sp.diff(V,p).subs(P)) for p in phi]
    V0=sp.nsimplify(V.subs(P))
    print('grad',grad,'vanishes:',all(g==0 for g in grad))
    print('V(P)',V0)
    print('D_iW',[sp.simplify(d.subs(a,av).subs(P)) for d in DW],'D_UW',sp.simplify(DU.subs(a,av).subs(P)),'W',sp.simplify(W.subs(a,av).subs(P)))
    M=sp.Matrix(8,8,lambda i,j: sp.nsimplify(sp.diff(V,phi[i],phi[j]).subs(P)))
    print('M',M.tolist())
    print('offdiag block zero:',M[:4,4:]==sp.zeros(4,4), 'symmetric', M==M.T)
    L2=-3/V0
    print('L2',L2)
    N=sp.simplify(L2*G0.inv()*M)
    print('N',N.tolist())
    for name,blk in [('saxion',N[:4,:4]),('axion',N[4:,4:])]:
        print(name,'block',blk.tolist())
        for ev,mult,vecs in blk.eigenvects():
            s=sp.sqrt(sp.Rational(9,4)+ev)
            print('  mu=',ev,'mult',mult,'vecs',[list(v) for v in vecs],'Delta+',sp.nsimplify(sp.Rational(3,2)+s),'Delta-',sp.nsimplify(sp.Rational(3,2)-s))
    print('full eigenvalues',N.eigenvals())
# (4)
Vs=sp.factor(sp.simplify(Vg.subs({b1:0,b2:0,b3:0,xi:0})))
print('V saxion general a:',Vs)
print('expanded:',sp.expand(Vs))
print('invariant a->-a:',sp.simplify(Vs-Vs.subs(a,-a))==0)
print('full V diff a->-a:',sp.factor(sp.simplify(Vg-Vg.subs(a,-a))))
