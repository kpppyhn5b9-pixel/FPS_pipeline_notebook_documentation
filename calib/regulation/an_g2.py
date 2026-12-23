import sys, os, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import dynamics, metrics
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); N=100; dt=0.1; T0,T1=150.0,210.0
zone=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)>0.3; ile=np.arange(44,57); sig=2*np.pi*(np.arange(N)%5)/5
def L(k):
    d=np.load(D+f'/g2_{k}.npz',allow_pickle=True); n=min(len(d['A']),len(d['F']),len(d['t'])); return d,n
def xs(A,F,t,pas=5,birth=20.0,tau_s=2.0,tau_l=40.0):
    X=np.full(A.shape,np.nan); born=False
    for i in range(len(A)):
        if t[i]<birth: continue
        a=A[i]/max(A[i].mean(),1e-12)
        if not born: p=a.copy(); pm=a.copy(); As=a.copy(); Al=a.copy(); born=True
        k=np.clip(dt*np.abs(F[i]),0,1); pm=pm+k*(a-pm); As=As+(dt/tau_s)*(pm-As); Al=Al+(dt/tau_l)*(As-Al)     # memoire du pipeline
        p=p+np.minimum(k,1.0/pas)*(a-p); X[i]=2*(Al-p)/np.maximum(Al+p,1e-9)                                      # lecture propre
    return X
def base(k):
    d,n=L(k); A,O,E,F,t=d['A'][:n],d['O'][:n],d['E'][:n],d['F'][:n],d['t'][:n]; X=np.abs(xs(A,F,t)); r=(t>=110)&(t<T0); p=(t>=155)&(t<T1); ap=(t>=215)&(t<250)
    er=np.abs(E-O)/np.maximum(np.abs(A),1e-9); a=A/A.mean(1,keepdims=True)
    W=50; fl=[];ef=[];tw=[]
    for i in range(W,n,10):
        fl.append(np.mean([metrics.compute_fluidity(F[i-W:i,j]) for j in range(N)])); ef.append(dynamics.compute_perception_deficit('effort',O[i-W:i],A[i-W:i],F[i-W:i],dt).mean()); tw.append(t[i-1])
    fl,ef,tw=np.array(fl),np.array(ef),np.array(tw); wr=(tw>=115)&(tw<T0); wp=(tw>=160)&(tw<T1)
    mx=np.nanmean(X,1); sm=np.convolve(np.nan_to_num(mx),np.ones(10)/10,mode='same'); seuil=np.nanmean(mx[r])+np.nanstd(sm[r]); i=np.where((t>=T1)&(sm<seuil))[0]
    u,c=np.unique(d['Garch'][:n][p],return_counts=True)
    return dict(xr=np.nanmean(X[r]),xp=np.nanmean(X[p]),xz=np.nanmean(X[p][:,zone]),xh=np.nanmean(X[p][:,~zone]),er=er[r].mean(),ep=er[p].mean(),ez=er[p][:,zone].mean(),flr=fl[wr].mean(),flp=fl[wp].mean(),efr=ef[wr].mean(),efp=ef[wp].mean(),
                cl_r=np.nanmean(d['disp'][:n][r]),cl_p=np.nanmean(d['disp'][:n][p]),ac_p=np.nanmean(d['act'][:n][p]),ac_r=np.nanmean(d['act'][:n][r]),Ar=A[r].mean(),Ap=A[p].mean(),ond=(a[r].std(0)/a[r].mean(0)).mean(),
                retour=round(float(t[i[0]]-T1),1) if len(i) else None, mmax=np.nanmax(d['m_max'][:n][(t>=T1-5)&(t<T1)]), G=u[c.argmax()]+f' {100*c.max()/c.sum():.0f}%')
def attention(k):
    d,n=L(k); F,t=d['F'][:n],d['t'][:n]; th=2*np.pi*np.cumsum(F*dt,0)+sig; z=np.exp(1j*th); R=np.ones(th.shape)
    for q in range(99): R[:,q]=np.abs(0.5*(z[:,(q-1)%100]+z[:,q+1]))
    hors=np.r_[np.arange(5,35),np.arange(65,95)]; w=(t>=160)&(t<T1); sil=d['silence'][:n]; rap=d['rappel'][:n]
    ts=t[np.argmax((sil>0)&(t>T1))] if ((sil>0)&(t>T1)).any() else None; okr=np.isfinite(rap)&(t>T1); tr=t[np.argmax(okr)] if okr.any() else None; rr=okr&(t>=(tr or 1e9))
    return dict(Ri=R[w][:,ile].mean(),Rh=R[w][:,hors].mean(),Rr=(R[rr][:,ile].mean() if rr.any() else float('nan')),m=np.nanmax(d['m_max'][:n][(t>=T1-5)&(t<T1)]),ts=(round(float(ts-T1),1) if ts else None),lieu=(float(np.nanmedian(rap[rr])) if rr.any() else None),
                porte=(np.nanmean(d['porte'][:n][rr]) if rr.any() else float('nan')),garde=np.nanmin(d['garde'][:n]),act=np.nanmean(d['act'][:n][w]),cl=np.nanmean(d['disp'][:n][w]),w=np.nanmean(np.clip(2-d['act'][:n][w],0,1)))
if __name__=='__main__':
    bras=sys.argv[1:] or ['ref','G0','Gs1','Gs3','Gs3p3']
    for cond,titre in (('trouble','TROUBLE GLOBAL (150-210)'),('epuisant','FOYER EPUISANT (150-210)')):
        print(f"\n=== {titre} ===  PAN COMPOSANTES DE BASE")
        print(f"{'bras':14s} | surprise x_s repos > pendant (rapport) | zone / dehors | erreur rel. repos > pendant | fluidite par voix repos > pendant | effort par voix (rapport) | cloche repos > pendant | activite | amplitude repos > pendant | ondulation au repos | retour (u.t.) | m appris | G pendant")
        for b in bras:
            if not os.path.exists(D+f'/g2_{cond}_{b}.npz'): continue
            x=base(f'{cond}_{b}')
            print(f"{b:14s} |      {x['xr']:.3f} > {x['xp']:.3f} (x{x['xp']/x['xr']:.2f})       |  {x['xz']:.3f} / {x['xh']:.3f}  |      {x['er']:.3f} > {x['ep']:.3f}        |          {x['flr']:.3f} > {x['flp']:.3f}           |        x{x['efp']/x['efr']:.2f}        |    {x['cl_r']:.4f} > {x['cl_p']:.4f}    | {x['ac_p']:.2f}  |    {x['Ar']:.4f} > {x['Ap']:.4f}    |      {x['ond']:.3f}       |   {x['retour']}   |  {x['mmax']:.2f}  | {x['G']}")
    print("\n=== FOYER CALME (150-210) puis silence ===  PAN ATTENTION")
    print(f"{'bras':14s} | Rloc ilot | dehors | Rloc ilot au rappel | m appris | silence apres (u.t.) | lieu rappele | porte | garde min | activite | bien-etre | cloche")
    for b in bras:
        if not os.path.exists(D+f'/g2_calme_{b}.npz'): continue
        x=attention(f'calme_{b}')
        print(f"{b:14s} |   {x['Ri']:.3f}   | {x['Rh']:.3f}  |        {x['Rr']:.3f}        |   {x['m']:.2f}   |        {x['ts']}          |    {x['lieu']}     | {x['porte']:.2f}  |   {x['garde']:.2f}    |   {x['act']:.2f}   |   {x['w']:.2f}    | {x['cl']:.4f}")
