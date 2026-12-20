import numpy as np, importlib.util, sys
import os; _d=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(_d,'an3.py')).read().split('print("TROUBLE')[0]; exec(src)
# 1) ou vit |x| au repos ? par tranche de frequence
d,n=load('t_ref'); t=d['t'][:n]; A=d['A'][:n]; F=d['F'][:n]; X=np.abs(xenv(A,F,t)); m=(t>=40)&(t<80)
fb=F[m].mean(0); xb=np.nanmean(X[m],0)
for lo,hi in [(0,1),(1,2),(2,3.5),(3.5,5),(5,9)]:
    s=(fb>=lo)&(fb<hi); print(f"repos, strates f in [{lo},{hi}) Hz : n={s.sum():3d}  |x| moyen = {xb[s].mean():.3f}   (A relatif : ecart-type temporel moyen {np.mean((A[m][:,s]/A[m].mean(1,keepdims=True)).std(0)/(A[m][:,s]/A[m].mean(1,keepdims=True)).mean(0)):.3f})")
# 2) attention et memoire sous Gx
sig=2*np.pi*(np.arange(100)%5)/5; ile=np.arange(44,57); dehors=np.r_[np.arange(5,35),np.arange(65,95)]
print("\nFOYER en 50 (60-130), puis silence et rappel")
print("bras      | Rloc ilot 70-130 | dehors | Rloc ilot au rappel | m_max fin presence | debut silence | debut rappel | lieu rappele | porte moy. | garde min | dispersion 70-130 | fluidite | |x| ilot 70-130 / dehors")
for k in ['f_ref','f_g10','f_K2','f_ref_s7','f_g10_s7','f_K2_s7']:
    d,n=load(k); t=d['t'][:n]; F=d['F'][:n]; A=d['A'][:n]
    th=2*np.pi*np.cumsum(F*dt,0)+sig; z=np.exp(1j*th); R=np.ones(th.shape)
    for q in range(99): R[:,q]=np.abs(0.5*(z[:,(q-1)%100]+z[:,q+1]))
    w=(t>=70)&(t<130); sil=d['attention_silence'][:n]; rap=d['attention_rappel'][:n]
    ts=t[np.argmax((sil>0)&(t>130))] if ((sil>0)&(t>130)).any() else None
    okr=np.isfinite(rap)&(t>130); tr=t[np.argmax(okr)] if okr.any() else None
    rr=(t>=(tr or 999))&okr; X=np.abs(xenv(A,F,t))
    print(f"{k:9s} |      {R[w][:,ile].mean():.3f}       | {R[w][:,dehors].mean():.3f}  |       {(R[rr][:,ile].mean() if rr.any() else float('nan')):.3f}         |       {d['attention_m_max'][:n][(t>=125)&(t<130)].mean():.3f}        |     {ts}     |    {tr}     |    {(np.nanmedian(rap[rr]) if rr.any() else None)}      |   {np.nanmean(d['attention_porte'][:n][rr]) if rr.any() else float('nan'):.3f}    |   {d['attention_garde'][:n].min():.2f}    |      {np.nanmean(d['dispersion_norm'][:n][w]):.4f}       |  {np.nanmean(d['fluidity'][:n][w]):.3f}   | {np.nanmean(X[w][:,ile]):.3f} / {np.nanmean(X[w][:,dehors]):.3f}")
