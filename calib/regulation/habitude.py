"""γ garde son habitude : hors boucle (reste.py), le tempo suit « ce qui reste pendant le texte », relatif a elle-meme.
  - elle lit des passages de D u.t. a la suite ; R = part du temps du passage ou quelque chose reste ;
  - son habitude = moyenne de R sur ses NH premiers passages, au tempo de depart (figee ensuite, pour ce premier essai) ;
  - a chaque passage : « moins » si R < (1 - b) x habitude, « plus » si R > (1 + b) x habitude, sinon « pareil » ;
  - elle ne bouge que si deux passages de suite sont d'accord (depuis son dernier mouvement) :
      deux « moins » -> plus lentement ; deux « plus » -> plus vite ; d'un pas (ou de PAS_REL x k).
Quand le texte d'une source est fini il est relu depuis le debut (permis ici : R ne depend pas de la memoire).
usage: habitude.py"""
import sys, os, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import reste
T={s:reste.source(*reste.SOURCES[s]) for s in reste.SOURCES}
def essai(plan, k0, D=240.0, NH=3, b=0.10, pas_rel=0.0, kmin=2, kmax=60, accord=2):
    """plan : liste de (source, nombre de passages). Renvoie le chemin [(source, k, R, verdict)], l'habitude."""
    e=reste.Ecoute(); e.repos(200); k=k0; hab=None; Rs=[]; verd=[]; chemin=[]; n_pass=int(round(D/reste.DT))
    for src,n in plan:
        I=T[src]; ptr=0
        for _ in range(n):
            c,ptr2=e.lire(I,ptr,k,D)
            while len(c)<n_pass:                                  # texte fini : on le relit depuis le debut
                c2,ptr2=e.lire(I,0,k,D-len(c)*reste.DT); c=np.concatenate([c,c2]) if len(c) else c2
            ptr=ptr2; R=100*float(np.mean(c.sum(1)>0)); Rs.append(R)
            if hab is None:
                v='(habitude)'
                if len(Rs)==NH: hab=float(np.mean(Rs))
            else:
                v='moins' if R<(1-b)*hab else ('plus' if R>(1+b)*hab else 'pareil'); verd.append(v)
            chemin.append((src,k,R,v))
            if hab is not None and len(verd)>=accord and all(x==verd[-1] for x in verd[-accord:]) and verd[-1]!='pareil':
                d=max(1,int(round(pas_rel*k))) if pas_rel>0 else 1
                k=min(kmax,k+d) if verd[-1]=='moins' else max(kmin,k-d); verd=[]
    return chemin, hab
def resume(titre, chemin, hab, change=None):
    ks=[c[1] for c in chemin]; print(f"\n{titre}\n  habitude : {hab:.1f} % du temps ; tempos : {' '.join(map(str,ks))}")
    if change is not None:
        apres=chemin[change:]; fin=apres[-12:]
        print(f"  apres le changement de source : de k = {apres[0][1]} a k = {apres[-1][1]} en {len(apres)} passages ; sur les 12 derniers : k moyen {np.mean([c[1] for c in fin]):.1f} (de {min(c[1] for c in fin)} a {max(c[1] for c in fin)}), ce qui reste {np.mean([c[2] for c in fin]):.1f} % (habitude {hab:.1f} %)")
    else:
        print(f"  k moyen {np.mean(ks):.1f}, de {min(ks)} a {max(ks)} ; ce qui reste en moyenne {np.mean([c[2] for c in chemin]):.1f} %")
if __name__=='__main__':
    print("=== A. TEMOIN DE LA REGLE : la meme source tout du long (modele, depart k = 12). Elle ne devrait pas bouger. ===")
    for b in (0.10,0.25,0.50):
        ch,h=essai([('modele',60)],12,b=b); resume(f"bande +/- {int(100*b)} %, un pas a la fois", ch, h)
    print("\n=== B. CHANGEMENT DE SUBSTRAT : 4 passages sur la source modele a k = 12, puis une autre source ===")
    for src,n in (('tenu',40),('vierge',60),('temoin',80)):
        for b,pr in ((0.25,0.0),(0.25,0.2)):
            ch,h=essai([('modele',4),(src,n)],12,b=b,pas_rel=pr); resume(f"modele -> {src} ; bande +/- {int(100*b)} %, {'un pas a la fois' if pr==0 else 'pas de 20 % de k'}", ch, h, change=4)
    print("\n=== C. DANS L'AUTRE SENS : 4 passages sur la source temoin a k = 32, puis la source modele ===")
    for b,pr in ((0.25,0.0),(0.25,0.2)):
        ch,h=essai([('temoin',4),('modele',60)],32,b=b,pas_rel=pr); resume(f"temoin -> modele ; bande +/- {int(100*b)} %, {'un pas a la fois' if pr==0 else 'pas de 20 % de k'}", ch, h, change=4)
    print("\n=== D. L'HABITUDE DEPEND DU DEPART : source modele tout du long, departs differents ===")
    for k0 in (6,9,12,20):
        ch,h=essai([('modele',40)],k0,b=0.25); resume(f"depart k = {k0}, bande +/- 25 %", ch, h)
