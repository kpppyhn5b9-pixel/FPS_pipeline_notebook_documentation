import os, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); dt=0.1; N=100; sig=2*np.pi*(np.arange(N)%5)/5; ile=np.arange(44,57); hors=np.r_[np.arange(5,35),np.arange(65,95)]; zone=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)>0.3
def lire(k):
    d=np.load(D+f'/att_{k}.npz'); F=d['F']; A=d['A']; n=min(len(F),len(d['t'])); F,A,t=F[:n],A[:n],d['t'][:n]
    th=2*np.pi*np.cumsum(F*dt,0)+sig; z=np.exp(1j*th); R=np.ones(th.shape)
    for q in range(99): R[:,q]=np.abs(0.5*(z[:,(q-1)%100]+z[:,q+1]))
    w=(t>=70)&(t<130); sil=d['silence'][:n]; rap=d['rappel'][:n]; ts=t[np.argmax((sil>0)&(t>130))] if ((sil>0)&(t>130)).any() else None
    okr=np.isfinite(rap)&(t>130); tr=t[np.argmax(okr)] if okr.any() else None; rr=okr&(t>=(tr or 1e9)); a=A/A.mean(1,keepdims=True)
    # correlation des creux d'amplitude entre voisines, au repos (30-60)
    r=(t>=30)&(t<60); ar=a[r]; c=np.mean([np.corrcoef(ar[:,j],ar[:,j+1])[0,1] for j in range(5,94)])
    return dict(Ri=R[w][:,ile].mean(),Rh=R[w][:,hors].mean(),Rr=(R[rr][:,ile].mean() if rr.any() else float('nan')),m=np.nanmax(d['m_max'][:n][(t>=125)&(t<130)]),ts=(round(float(ts-130),1) if ts else None),lieu=(float(np.nanmedian(rap[rr])) if rr.any() else None),
                porte=(np.nanmean(d['porte'][:n][rr]) if rr.any() else float('nan')),garde=np.nanmin(d['garde'][:n]),act=np.nanmean(d['act'][:n][w]),w=np.nanmean(np.clip(2-d['act'][:n][w],0,1)),cl=np.nanmean(d['disp'][:n][w]),
                part=np.nanmean(d['part'][:n][w]),surp_r=np.nanmean(d['surp'][:n][(t>=35)&(t<60)]),surp_p=np.nanmean(d['surp'][:n][w]),aud=np.nanmean(d['audib'][:n][w]),corr=c,ond=(ar.std(0)/ar.mean(0)).mean())
for cond,titre in (('calme','FOYER CALME'),('ep','FOYER EPUISANT')):
    print(f"\n=== {titre} en 50 (60-130), puis silence ===")
    print(f"{'tolerance':18s} | ondulation repos | ilot | dehors | part saillante | m appris | bien-etre | silence apres | lieu rappele | ilot au rappel | porte | garde min | cloche | surprise du choeur repos > presence | audibilite")
    for k,lab in (('k15','relative 1.5 (livree)'),('k3','relative 3'),('k6','relative 6'),('stat','fixe')):
        x=lire(f'{cond}_{k}')
        print(f"{lab:18s} |      {x['ond']:.2f}       | {x['Ri']:.3f} | {x['Rh']:.3f} |     {x['part']:.3f}      |   {x['m']:.2f}   |   {x['w']:.2f}    |     {x['ts']}      |    {x['lieu']}     |     {x['Rr']:.3f}      | {x['porte']:.2f}  |   {x['garde']:.2f}    | {x['cl']:.4f} |          {x['surp_r']:.3f} > {x['surp_p']:.3f}          |   {x['aud']:.2f}")
x=lire('calme_k15'); print(f"\ncorrelation des variations d'amplitude entre voisines au repos (livree) : {x['corr']:+.3f}")
