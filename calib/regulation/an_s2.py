import sys, numpy as np
import os; sys.path.insert(0, os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))); import metrics, dynamics
W=50; STEP=10; N=100
zone=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)>0.3   # voix tenues par le foyer (approximation de la saillance)
hors=~zone
print("voix dans la zone :", int(zone.sum()))
print(f"{'condition':22s} | activite : tout le choeur -> hors ilot | fluidite : tout -> hors ilot | erreur : tout | erreur dans l'ilot / hors ilot")
for k,lab in [('calme','foyer calme'),('epuisant','foyer epuisant g12345'),('epuisant_s7','foyer epuisant g7'),('trouble','trouble global')]:
    d=np.load(f's1_{k}.npz',allow_pickle=True); A,O,E,F,t=d['A'],d['O'],d['E'],d['F'],d['t']; n=min(len(A),len(O),len(E),len(F),len(t)); R=[]
    for i in range(W,n,STEP):
        a,o,e,f=A[i-W:i],O[i-W:i],E[i-W:i],F[i-W:i]
        er=(np.abs(e-o)/np.maximum(np.abs(a),1e-9)).mean(0); ef=dynamics.compute_perception_deficit('effort',o,a,f,0.1); fl=np.array([metrics.compute_fluidity(f[:,j]) for j in range(N)])
        R.append((t[i-1],ef.mean(),ef[hors].mean(),fl.mean(),fl[hors].mean(),er.mean(),er[zone].mean(),er[hors].mean()))
    R=np.array(R); T=R[:,0]; r=(T>=35)&(T<60); p=(T>=65)&(T<130); q=lambda j: R[p,j].mean()/R[r,j].mean()
    print(f"{lab:22s} |        x{q(1):.2f} -> x{q(2):.2f}               |   {R[p,3].mean():.2f} -> {R[p,4].mean():.2f}  (repos {R[r,3].mean():.2f})   |  x{q(5):.2f}      |   x{q(6):.2f} / x{q(7):.2f}")
