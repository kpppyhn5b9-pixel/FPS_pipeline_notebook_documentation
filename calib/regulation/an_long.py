import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lectures import chaine
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); N=100; dt=0.1; zone=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)>0.3; T0=200.0
def habitude(X,t,tau=40.0,t_init=(60.0,100.0)):
    Xa=np.abs(X); H=np.full(X.shape,np.nan); i0,i1=np.argmax(t>=t_init[0]),np.argmax(t>=t_init[1]); h=np.nanmean(Xa[i0:i1],0)
    for i in range(i1,len(t)):
        H[i]=h; h=h+(dt/tau)*(np.minimum(Xa[i],5*h)-h)
    return X/np.maximum(H,1e-6)
def charge(k):
    d=np.load(D+f'/long_{k}.npz',allow_pickle=True); n=min(len(d['A']),len(d['F']),len(d['t'])); return d['A'][:n],d['F'][:n],d['t'][:n]
def delai(serie,t):
    r=(t>=150)&(t<T0); mu,sd=np.nanmean(serie[r]),np.nanstd(serie[r]); ex=(serie>mu+3*sd)&(t>=T0); run=np.convolve(ex.astype(int),np.ones(5,dtype=int),mode='valid'); i=np.where(run==5)[0]
    return round(float(t[i[0]]-T0),1) if len(i) else None
LEC=[('actuel : une periode propre',('periode',)),('plancher 0.3 u.t.',('plancher',0.3)),('plancher 0.5 u.t.',('plancher',0.5)),('plancher 0.7 u.t.',('plancher',0.7)),('plancher 1 u.t.',('plancher',1.0))]
print("Memoire mure (repos 150-200), trouble de 200 a 260. Deux graines : 12345 / 7.")
print(f"{'lecture':40s} | REPOS rapides/lentes | TROUBLE GLOBAL pendant/repos : tout ; lentes ; rapides | delai || FOYER EPUISANT zone/dehors | delai zone | part |x|>1 au repos")
for nom,lec in LEC:
    for lab,fn in ((nom,lambda X,t: X),(nom+' + habitude',lambda X,t: habitude(X,t))):
        if 'habitude' in lab and not ('actuel' in nom or '0.5' in nom): continue
        a=[];b=[];c=[];dl=[];e=[];fz=[];dz=[];ex=[]
        for sfx in ('','_s7'):
            A,F,t=charge('trouble'+sfx); Xr=chaine(A,F,t,dt,lec); V=np.abs(fn(Xr,t)); r=(t>=150)&(t<T0); p=(t>=205)&(t<260); fb=F[r].mean(0); lent=fb<3.5; rap=fb>=5
            a.append(np.nanmean(V[r][:,rap])/np.nanmean(V[r][:,lent])); b.append(np.nanmean(V[p])/np.nanmean(V[r])); c.append(np.nanmean(V[p][:,lent])/np.nanmean(V[r][:,lent])); e.append(np.nanmean(V[p][:,rap])/np.nanmean(V[r][:,rap])); dl.append(delai(np.nanmean(V,1),t)); ex.append(100*np.mean(np.abs(Xr[r])>1))
            A,F,t=charge('epuisant'+sfx); V=np.abs(fn(chaine(A,F,t,dt,lec),t)); p=(t>=205)&(t<260); fz.append(np.nanmean(V[p][:,zone])/np.nanmean(V[p][:,~zone])); dz.append(delai(np.nanmean(V[:,zone],1),t))
        f2=lambda L: ' / '.join(f'x{v:.2f}' for v in L)
        print(f"{lab:40s} |    {f2(a)}     | {f2(b)} ; {f2(c)} ; {f2(e)} | {dl[0]} / {dl[1]} ||   {f2(fz)}   | {dz[0]} / {dz[1]} | {ex[0]:.2f} % / {ex[1]:.2f} %")
