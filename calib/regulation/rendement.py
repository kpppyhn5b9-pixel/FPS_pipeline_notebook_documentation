"""Un repere sans niveau declare ? Ce qui reste (R, part du temps) monte quand elle ralentit ; le texte qu'elle traverse
(1/k tokens par pas) descend. Leur produit R/k a-t-il un sommet, et ou, pour chaque source ? Hors boucle (reste.py).
usage: rendement.py"""
import sys, os, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import reste, reste_courbes as courbes
KS=(4,6,8,10,12,14,16,18,20,22,24,28,32,36,40,48,56,64,80)
T={s:reste.source(*reste.SOURCES[s]) for s in reste.SOURCES}
print("Ce qui reste (R, % du temps) et le produit R / k (ce qui reste x le texte traverse), passages de 240 u.t.")
print("   k  | "+' | '.join(f"{s:17s}" for s in T)); Y={s:[] for s in T}
for k in KS:
    L=[]
    for s in T:
        R=courbes.passages(T[s],k,240.0)
        if len(R)==0:                                   # texte trop court pour un passage entier a ce tempo : on lit tout le texte
            e=reste.Ecoute(); e.repos(200); c,_=e.lire(T[s],0,k,len(T[s])*k*reste.DT); R=np.array([100*np.mean(c.sum(1)>0)])
        Y[s].append(R.mean()/k); L.append(f"{R.mean():5.1f} %  {R.mean()/k:5.2f}  ")
    print(f"  {k:3d} | "+' | '.join(L))
print("\nLe sommet de R / k, et la plage de tempos a moins de 5 % du sommet :")
for s in T:
    y=np.array(Y[s]); i=int(np.argmax(y)); pl=[KS[j] for j in range(len(KS)) if y[j]>=0.95*y[i]]
    print(f"  {s:7s} : sommet a k = {KS[i]} (R/k = {y[i]:.2f}){' (bord de la grille)' if i==len(KS)-1 else ''} ; plage {min(pl)} a {max(pl)} ; a k = 12 : {100*y[KS.index(12)]/y[i]:.0f} % du sommet")
