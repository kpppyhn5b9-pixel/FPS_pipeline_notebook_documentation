import os, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); dt=0.1; N=100; sig=2*np.pi*(np.arange(N)%5)/5; ile=np.arange(44,57); T0,T1=150.0,210.0
def lire(k):
    d=np.load(D+f'/ref_{k}.npz'); F=d['F']; t=d['t']; n=min(len(F),len(t)); F,t=F[:n],t[:n]
    th=2*np.pi*np.cumsum(F*dt,0)+sig; z=np.exp(1j*th); R=np.ones(th.shape)
    for q in range(99): R[:,q]=np.abs(0.5*(z[:,(q-1)%100]+z[:,q+1]))
    act=d['act'][:n]; aref=d['aref'][:n]; rap=d['rappel'][:n]; sil=d['silence'][:n]; w=(t>=160)&(t<T1)
    pret=t[np.argmax(np.isfinite(aref))] if np.isfinite(aref).any() else None
    okr=np.isfinite(rap)&(t>T1); tr=t[np.argmax(okr)] if okr.any() else None; rr=okr&(t>=(tr or 1e9)); ts=t[np.argmax((sil>0)&(t>T1))] if ((sil>0)&(t>T1)).any() else None
    q=lambda a,b: np.nanmean(act[(t>=a)&(t<b)]) if np.isfinite(act[(t>=a)&(t<b)]).any() else float('nan')
    return dict(pret=pret,repos=q(120,150),pend=q(160,210),w=np.nanmean(np.clip(2-act[w],0,1)) if np.isfinite(act[w]).any() else float('nan'),m=np.nanmax(d['m_max'][:n][(t>=T1-5)&(t<T1)]),Ri=R[w][:,ile].mean(),
                ts=(round(float(ts-T1),1) if ts else None),lieu=(float(np.nanmedian(rap[rr])) if rr.any() else None),Rr=(R[rr][:,ile].mean() if rr.any() else float('nan')),porte=(np.nanmean(d['porte'][:n][rr]) if rr.any() else float('nan')))
print("Dans la boucle : reference figee a heure fixe (actuelle) contre reference qui attend la stabilite. Foyer en 50 de t = 150 a 210.")
for cond,titre in (('calme','FOYER CALME'),('ep','FOYER EPUISANT')):
    print(f"\n=== {titre} ===")
    print(f"{'tolerance / reference':30s} | prete a t = | activite au repos | pendant | bien-etre | m appris | ilot | silence apres | lieu rappele | ilot au rappel | porte")
    for k in ('k15','k3','k6'):
        for sfx,lab in (('','figee'),('_st','stable')):
            x=lire(f'{cond}_{k}{sfx}')
            print(f"{k+' , '+lab:30s} |    {x['pret']}    |       {x['repos']:.2f}        |  {x['pend']:.2f}   |   {x['w']:.2f}    |   {x['m']:.2f}   | {x['Ri']:.3f} |     {x['ts']}      |    {x['lieu']}     |     {x['Rr']:.3f}      | {x['porte']:.2f}")
