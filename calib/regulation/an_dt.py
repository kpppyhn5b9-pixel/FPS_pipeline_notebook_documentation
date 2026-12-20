import numpy as np, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lectures import chaine
bandes=[(0,2),(2,3.5),(3.5,5),(5,9)]
LEC=[('actuel : une periode propre',('periode',)),('plancher 0.3 u.t.',('plancher',0.3)),('plancher 0.4 u.t.',('plancher',0.4)),('plancher 0.5 u.t.',('plancher',0.5)),('plancher 0.7 u.t.',('plancher',0.7))]
for k,dt in [('d010',0.1),('d005',0.05)]:
    d=np.load(f'dt_{k}.npz'); A,F,t=d['A'],d['F'],d['t']; n=min(len(A),len(F),len(t)); A,F,t=A[:n],F[:n],t[:n]; m=(t>=90); fb=F[m].mean(0)
    a=A[m]/A[m].mean(1,keepdims=True)
    print(f"\n=== dt = {dt} (repos, t = 90 a 150) === f moyenne {F[m].mean():.2f} Hz ; voix au-dessus de Nyquist ({0.5/dt:.0f} Hz) : {int((fb>0.5/dt).sum())} ; cloche {np.nanmean(d['disp'][:n][m]):.4f} ; mu_Rloc {np.nanmean(d['mu'][:n][m]):.3f} ; fluidite {np.nanmean(d['fluid'][:n][m]):.3f} ; erreur {np.nanmean(d['err'][:n][m]):.4f}")
    print("ondulation de l'amplitude relative (ecart-type / moyenne) par bande :", [round(float((a.std(0)/a.mean(0))[(fb>=lo)&(fb<hi)].mean()),3) for lo,hi in bandes], "| au plancher :", [round(float(100*(A[m]<1e-5).mean(0)[(fb>=lo)&(fb<hi)].mean()),2) for lo,hi in bandes], "%")
    print(f"{'lecture':30s} | " + " | ".join(f"{lo}-{hi} Hz (n={int(((fb>=lo)&(fb<hi)).sum())})" for lo,hi in bandes) + " | rapides/lentes | part |x|>1")
    for nom,lec in LEC:
        X=np.abs(chaine(A,F,t,dt,lec))[m]; xb=np.nanmean(X,0); v=[xb[(fb>=lo)&(fb<hi)].mean() for lo,hi in bandes]
        print(f"{nom:30s} | " + " | ".join(f"     {x:.3f}     " for x in v) + f" |     x{v[3]/np.mean(v[:2]):.1f}       | {100*np.mean(X>1):.2f} %")
