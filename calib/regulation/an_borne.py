import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lectures
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); N=100; dt=0.1; zone=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)>0.3; T0=200.0
def chaine2(A,F,t,pas_min,birth=20.0,tau_s=2.0,tau_l=40.0):
    """present lisse sur une periode propre, jamais moins de pas_min pas ; renvoie x = A_l/p - 1 et x_s = 2 (A_l - p)/(A_l + p)."""
    n,Nn=A.shape; X=np.full((n,Nn),np.nan); XS=np.full((n,Nn),np.nan); born=False
    for i in range(n):
        if t[i]<birth: continue
        a=A[i]/max(A[i].mean(),1e-12)
        if not born: p=a.copy(); As=a.copy(); Al=a.copy(); born=True
        k=np.clip(dt*np.abs(F[i]),0,1)
        if pas_min: k=np.minimum(k,1.0/pas_min)
        p=p+k*(a-p); As=As+(dt/tau_s)*(p-As); Al=Al+(dt/tau_l)*(As-Al)
        X[i]=Al/np.maximum(p,1e-9)-1; XS[i]=2*(Al-p)/np.maximum(Al+p,1e-9)
    return X,XS
def charge(k):
    d=np.load(D+f'/long_{k}.npz',allow_pickle=True); n=min(len(d['A']),len(d['F']),len(d['t'])); return d['A'][:n],d['F'][:n],d['t'][:n]
print(f"{'lecture':34s} | REPOS rapides/lentes | max |.| au repos | part |.|>1 | TROUBLE pendant/repos | EPUISANT zone/dehors | signe : moyenne signee dans la zone epuisante")
for pm in (0,3,5):
    res={}
    for sfx in ('','_s7'):
        A,F,t=charge('trouble'+sfx); X,XS=chaine2(A,F,t,pm); r=(t>=150)&(t<T0); p=(t>=205)&(t<260); fb=F[r].mean(0); lent=fb<3.5; rap=fb>=5
        Ae,Fe,te=charge('epuisant'+sfx); Xe,XSe=chaine2(Ae,Fe,te,pm); pe=(te>=205)&(te<260)
        for nom,V,Ve in (('x = A_l/p - 1',X,Xe),('x_s = 2(A_l-p)/(A_l+p)',XS,XSe)):
            Va=np.abs(V); Vea=np.abs(Ve)
            res.setdefault(nom,[]).append((np.nanmean(Va[r][:,rap])/np.nanmean(Va[r][:,lent]), np.nanmax(Va[r]), 100*np.mean(Va[r]>1), np.nanmean(Va[p])/np.nanmean(Va[r]), np.nanmean(Vea[pe][:,zone])/np.nanmean(Vea[pe][:,~zone]), np.nanmean(Ve[pe][:,zone])))
    for nom,L in res.items():
        f=lambda j,fmt: ' / '.join(fmt.format(v[j]) for v in L)
        print(f"{('actuel' if pm==0 else f'au moins {pm} pas')+' , '+nom:34s} |   {f(0,'x{:.2f}')}    | {f(1,'{:.1f}')} | {f(2,'{:.2f} %')} | {f(3,'x{:.2f}')} | {f(4,'x{:.2f}')} | {f(5,'{:+.3f}')}")
