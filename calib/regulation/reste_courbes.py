"""Ce qui reste selon le tempo, pour chaque source, hors boucle (reste.py) : moyenne et dispersion d'un passage a l'autre.
usage: courbes.py [duree du passage en u.t., defaut 240]"""
import sys, os, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import reste
D=float(sys.argv[1]) if len(sys.argv)>1 else 240.0; KS=(4,6,8,9,10,11,12,14,16,20,24,28,32,40)
def passages(I, k, D):
    e=reste.Ecoute(); e.repos(200); ptr=0; R=[]
    while True:
        c,ptr2=e.lire(I,ptr,k,D)
        if len(c)<int(round(D/reste.DT)): break
        R.append(100*np.mean(c.sum(1)>0)); ptr=ptr2
    return np.array(R)
if __name__=='__main__':
    print(f"Part du temps ou quelque chose reste (%), par passage de {D:.0f} u.t. lu a la suite : moyenne (ecart-type d'un passage a l'autre ; nombre de passages)")
    print("   k  | "+' | '.join(f"{s:22s}" for s in reste.SOURCES))
    T={s:reste.source(*reste.SOURCES[s]) for s in reste.SOURCES}; M={}
    for k in KS:
        L=[]
        for s in reste.SOURCES:
            R=passages(T[s],k,D); M[(s,k)]=R; L.append(f"{R.mean():5.1f} ({R.std():4.1f} ; {len(R):2d})      " if len(R) else "   -                   ")
        print(f"  {k:3d} | "+' | '.join(L))
    print("\nLe tempo ou chaque source laisse autant que la source modele a k = 12 (interpolation) :")
    cible=M[('modele',12)].mean()
    for s in reste.SOURCES:
        m=[(k,M[(s,k)].mean()) for k in KS if len(M[(s,k)])]; kc=None
        for (k0,a),(k1,b) in zip(m[:-1],m[1:]):
            if (a-cible)*(b-cible)<=0 and a!=b: kc=k0+(cible-a)/(b-a)*(k1-k0); break
        print(f"  {s:7s} : "+(f"k = {kc:.1f}" if kc else "hors de la grille")+f"   (cible {cible:.1f} %)")
