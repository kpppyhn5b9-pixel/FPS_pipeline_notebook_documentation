import sys, os, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); dt=0.1; N=100
def xs(A,F,t,pas=5,birth=20.0,tau_s=2.0,tau_l=40.0):
    X=np.full(A.shape,np.nan); born=False
    for i in range(len(A)):
        if t[i]<birth: continue
        a=A[i]/max(A[i].mean(),1e-12)
        if not born: p=a.copy(); pm=a.copy(); As=a.copy(); Al=a.copy(); born=True
        k=np.clip(dt*np.abs(F[i]),0,1); pm=pm+k*(a-pm); As=As+(dt/tau_s)*(pm-As); Al=Al+(dt/tau_l)*(As-Al); p=p+np.minimum(k,1.0/pas)*(a-p); X[i]=2*(Al-p)/np.maximum(Al+p,1e-9)
    return X
print(f"{'tolerance de l enveloppe':26s} | ondulation de l'amplitude | enveloppe moyenne (A / son max) | part des pas sous la moitie | au plancher | amplitude moy. | cloche | surprise x_s | erreur abs. | erreur relative par voix | fluidite | mu_Rloc | activite")
for k,lab in [('k15','relative, k = 1.5 (livree)'),('k3','relative, k = 3'),('k6','relative, k = 6'),('statique','fixe 0.2 (avant juillet)')]:
    d=np.load(D+f'/ond_{k}.npz'); A,O,E,F,t=d['A'],d['O'],d['E'],d['F'],d['t']; n=min(len(A),len(O),len(E),len(F),len(t)); A,O,E,F,t=A[:n],O[:n],E[:n],F[:n],t[:n]; m=(t>=90)
    a=A[m]/A[m].mean(1,keepdims=True); ond=(a.std(0)/a.mean(0)).mean(); env=A[m]/np.percentile(A[m],99.5,axis=0)
    X=np.abs(xs(A,F,t))[m]; er=(np.abs(E-O)/np.maximum(np.abs(A),1e-9))[m]
    print(f"{lab:26s} |          {ond:.3f}            |             {np.clip(env,0,1).mean():.3f}              |          {100*(env<0.5).mean():4.1f} %            |   {100*(A[m]<1e-5).mean():.2f} %   |    {A[m].mean():.4f}    | {np.nanmean(d['disp'][:n][m]):.4f} |    {np.nanmean(X):.3f}     |   {np.nanmean(d['err'][:n][m]):.4f}    |          {np.median(er):.3f}           |  {np.nanmean(d['fluid'][:n][m]):.3f}   |  {np.nanmean(d['mu'][:n][m]):.3f}  |  {np.nanmean(d['act'][:n][m]):.2f}")
