import os, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); dt=0.1; W=200
def niveau(e):
    L=np.full(len(e),np.nan)
    for i in range(W,len(e)+1): L[i-1]=np.nanmedian(e[i-W:i])
    return L
def ref_figee(t,e,L):                       # actuelle : mediane de l'effort sur [40, 60], figee
    r=np.nanmedian(e[(t>=40)&(t<=60)]); R=np.full(len(t),np.nan); R[t>=60]=r; return R
def ref_stable(t,e,L,tol=0.10,t_min=40.0):   # attend que le niveau soit stable sur deux respirations, puis se fige
    R=np.full(len(t),np.nan); r=None
    for i in range(len(t)):
        if r is None and t[i]>=t_min+2*W*dt and i>=2*W and np.isfinite(L[i]) and np.isfinite(L[i-W]) and np.isfinite(L[i-2*W]):
            a,b,c=L[i],L[i-W],L[i-2*W]
            if abs(a-b)<=tol*b and abs(b-c)<=tol*c: r=np.nanmedian(e[i-2*W:i+1])
        if r is not None: R[i]=r
    return R
def ref_quantile(t,e,L,q=20,fen=100.0,t_min=40.0):  # le plus calme des 100 dernieres u.t.
    R=np.full(len(t),np.nan); n=int(fen/dt)
    for i in range(len(t)):
        if t[i]>=t_min+W*dt:
            v=L[max(0,i-n):i+1]; v=v[np.isfinite(v)]
            if len(v)>W: R[i]=np.percentile(v,q)
    return R
def ref_lente(t,e,L,tau=100.0,plafond=1.3,t_min=40.0):  # suit lentement, sans courir apres les pointes ; descend librement
    R=np.full(len(t),np.nan); r=None
    for i in range(len(t)):
        if t[i]<t_min+W*dt or not np.isfinite(L[i]): continue
        if r is None: r=L[i]
        elif L[i]<r: r=r+(dt/(tau/5))*(L[i]-r)
        elif L[i]<=plafond*r: r=r+(dt/tau)*(L[i]-r)
        R[i]=r
    return R
CAND=[('figee 40-60 (actuelle)',ref_figee),('attend la stabilite',ref_stable),('le plus calme recent',ref_quantile),('suit lentement',ref_lente)]
print("Activite relative (niveau / reference). Cible : ~1 au repos avant le foyer ; plus haut pendant ; ~1 apres ; un foyer epuisant plus haut qu'un foyer calme.")
for k in ('k15','k3','k6'):
    print(f"\n=== tolerance {k} ===")
    print(f"{'reference':26s} | prete a t = | repos 120-150 | FOYER CALME 160-210 (bien-etre) | apres 245-280 || repos 120-150 | FOYER EPUISANT 160-210 (bien-etre) | apres 245-280")
    S={}
    for cond in ('calme','ep'):
        d=np.load(D+f'/ref_{cond}_{k}.npz'); t=d['t']; e=d['effort']; n=min(len(t),len(e)); t,e=t[:n],e[:n]; S[cond]=(t,e,niveau(e))
    for nom,fn in CAND:
        out=[]
        for cond in ('calme','ep'):
            t,e,L=S[cond]; R=fn(t,e,L); rel=L/R; q=lambda a,b: np.nanmean(rel[(t>=a)&(t<b)]); w=np.nanmean(np.clip(2-rel[(t>=160)&(t<210)],0,1))
            pr=t[np.argmax(np.isfinite(R))] if np.isfinite(R).any() else float('nan'); out.append((pr,q(120,150),q(160,210),w,q(245,280)))
        a,b=out
        print(f"{nom:26s} |   {a[0]:5.0f}    |     {a[1]:.2f}      |          {a[2]:.2f} ({a[3]:.2f})            |     {a[4]:.2f}      ||     {b[1]:.2f}      |           {b[2]:.2f} ({b[3]:.2f})             |     {b[4]:.2f}")
