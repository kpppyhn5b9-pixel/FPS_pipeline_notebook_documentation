"""Temoin de reste.py : la fonction du moteur, nourrie seule par le flux de tokens, redonne-t-elle le contexte des bancs\ncomplets run_k.py (source modele, graine 12345), voix par voix et pas par pas ?\nusage: reste_verif.py   (apres K=<k> NTOK=<2400/k> run_k.py k<k>d_s12345 12345)"""
import numpy as np, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import reste
print('parametres lus dans la config :', reste.P)
I=reste.source(reste.SOURCES['modele'][0]); ok=[]
for k in (4,9,12,20,32):
    f=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/k_k{k}d_s12345.npz'
    if not os.path.exists(f): continue
    d=np.load(f,allow_pickle=True); t=d['t']; tok=d['tok']; ref=np.nan_to_num(d['ctx'].astype(float))>0.5
    e=reste.Ecoute(); out=np.zeros_like(ref)
    for j in range(len(t)): out[j]=e.pas(I[tok[j]] if tok[j]>=0 else np.zeros(100))
    tx=(t>=140)&(t<340); ident=bool(np.array_equal(out,ref)); ok.append(ident)
    print(f"  k = {k:2d} : {len(t)} pas ; hors boucle identique au moteur, voix par voix et pas par pas : {ident} (ecarts : {int((out!=ref).sum())}) ; quelque chose reste {100*np.mean(out[tx].sum(1)>0):.1f} % (moteur {100*np.mean(ref[tx].sum(1)>0):.1f} %)")
print('TOUT IDENTIQUE' if all(ok) else 'ECARTS')
