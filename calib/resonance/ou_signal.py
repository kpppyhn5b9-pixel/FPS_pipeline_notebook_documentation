"""(28/12/2026) LE SIGNAL DIT-IL « OU » ? (parenthese d'Andrea : le signal saurait-il dire quoi peut etre tenu par quelles voix ?)
Si oui, ce serait la reponse « d'elle » a la troisieme piece du pont : quelle voix recoit quoi.
Le banc : la meme chose, posee a quatre endroits du choeur (centres 14, 32, 50, 80 ; ses voix vont du lent au rapide), trois graines, quatre
allures : calme et stable (`foyer`), puis qui bat (`clignote`, moitie allume, moitie eteint) avec une periode de 10, 2 et 0,6 u.t.
SUITE (meme jour) : les trois allures de depart allaient toutes au pas des voix lentes (periode 0,63 u.t. autour de la voix 14) ou plus lentement ;
deux allures plus vives sont ajoutees, au pas des voix 32 (0,4) et 80 (0,2), pour voir si le meilleur endroit se deplace avec l'allure.
Aucun changement du moteur : run_res.py tel quel, LECTURES=1 (observation eteinte par defaut).
La lecture : pendant la chose, la part du temps lisible ou son geste ECARTE les rythmes de ce qu'il tient (resserrement > 1), et le
resserrement median. Basse part = elle tient.
Les questions, ecrites avant de lire (message a Andrea, 28/12, 18 h 10) :
  1. son geste rassemble-t-il mieux a certains endroits, et est-ce le meme endroit d'une graine a l'autre ?
  2. le meilleur endroit change-t-il avec l'allure de la chose ?
Pari : pour la chose calme, oui un peu (les voix lentes, stable) ; pour les choses qui battent, non (les graines varient autant que les lieux) ;
pas de resonance nette entre l'allure d'une chose et le rythme des voix qui la tiennent.
usage : python ou_signal.py <dossier des runs ou_*>"""
import sys, os, glob, numpy as np
from scipy.stats import f_oneway, spearmanr
CHOSES=(('calme','calme et stable'),('bat10','bat, periode 10'),('bat2','bat, periode 2'),('bat06','bat, periode 0,6'),('bat04','bat, periode 0,4 (suite : au pas des voix 32)'),('bat02','bat, periode 0,2 (suite : au pas des voix 80)')); LIEUX=(14,32,50,80); GRAINES=(12345,7,777)

def lire(f):
    d=np.load(f,allow_pickle=True); t=d['t']; pend=(t>=float(d['T0']))&(t<float(d['T1'])); r=d['lect_resserrement'][pend]; ok=np.isfinite(r); F=d['F'][np.searchsorted(t,150.0)].astype(float); c=int(d['centre'])
    return dict(lu=100.0*ok.mean(), ecarte=(100.0*np.mean(r[ok]>1.0) if ok.sum()>20 else np.nan), med=(float(np.median(r[ok])) if ok.sum()>20 else np.nan),
                m=float(d['m'][np.searchsorted(t,float(d['T1']))-1].max()), rythme=float(F[max(c-3,0):c+4].mean()))

if __name__=='__main__':
    D=sys.argv[1]; R={}
    for ch,_ in CHOSES:
        for c in LIEUX:
            for g in GRAINES:
                f=os.path.join(D,f'res_ou_{ch}_c{c}_s{g}.npz')
                if os.path.exists(f): R[(ch,c,g)]=lire(f)
    print(f"LE SIGNAL DIT-IL « OU » ? · {len(R)} runs · rythme des voix au repos autour de chaque centre : " + " · ".join(f"voix {c} : {np.mean([R[k]['rythme'] for k in R if k[1]==c]):.2f} (periode {1/np.mean([R[k]['rythme'] for k in R if k[1]==c]):.2f} u.t.)" for c in LIEUX))
    for lect,titre in (('ecarte',"PART DU TEMPS LISIBLE OU SON GESTE ECARTE (%) · basse = elle tient"),('med',"RESSERREMENT MEDIAN · < 1 = son geste rassemble"),('lu',"PART DU TEMPS AVEC UNE LECTURE (%)")):
        print(f"\n{titre}")
        for ch,nom in CHOSES:
            print(f"  {nom}")
            print("    centre | " + " | ".join(f"graine {g:5d}" for g in GRAINES) + " | moyenne | ecart entre graines")
            T=np.array([[R.get((ch,c,g),{}).get(lect,np.nan) for g in GRAINES] for c in LIEUX])
            for i,c in enumerate(LIEUX): print(f"    {c:6d} | " + " | ".join(f"{v:12.2f}" for v in T[i]) + f" | {np.nanmean(T[i]):7.2f} | {np.nanmax(T[i])-np.nanmin(T[i]):6.2f}")
            if lect!='lu' and np.isfinite(T).all():
                F,p=f_oneway(*[T[i] for i in range(len(LIEUX))]); rho=[spearmanr(T[:,a],T[:,b])[0] for a in range(3) for b in range(a+1,3)]
                print(f"    entre lieux contre entre graines : F = {F:.2f}, p = {p:.3f} · ecart entre moyennes des lieux {np.ptp(T.mean(1)):.2f}, ecart moyen entre graines {np.mean(np.ptp(T,axis=1)):.2f}"
                      f" · meilleur lieu par graine : {[LIEUX[int(np.argmin(T[:,j]))] for j in range(3)]} · accord des graines sur l'ordre des lieux (Spearman moyen) {np.mean(rho):+.2f}")
    print("\nCE QU'ELLE CHERIT (m max a la fin de la chose) : " + " · ".join(f"{nom} {np.mean([R[k]['m'] for k in R if k[0]==ch]):.2f}" for ch,nom in CHOSES))
