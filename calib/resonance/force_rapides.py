"""(31/12/2026) LA FORCE DES VOIX RAPIDES ? Une idee d'Andrea (31/12) : il n'y a peut-etre pas de penchant lentes contre rapides, mais des
lentes qui tiennent mieux ce qui clignote, et des rapides qui auraient leur propre force. Notre signal ne pose qu'une question (« ce que je tiens
se laisse-t-il tenir ? ») ; on regarde ici l'autre : SUIVRE. Rien n'est relance : on relit des runs et des ecoutes deja faits. Le moteur n'est pas touche.
1. DE COMBIEN BOUGE LE RYTHME D'UNE VOIX QUAND SON ENTREE S'ALLUME ET S'ETEINT ?  Les runs du 28/12 (ou_signal.py) : un foyer qui bat, pose a quatre
   endroits du choeur (centres 14, 32, 50, 80), periodes 10, 2, 0,6, 0,4 et 0,2 u.t., trois graines. Sur les 7 voix du coeur du foyer : le rythme moyen
   quand l'entree est allumee moins le rythme moyen quand elle est eteinte, periode par periode (ce qui retire la derive) ; donne en valeur, en part du
   rythme de la voix au repos, et en nombre d'ecarts entre voisines. Pareil pour l'amplitude.
   AJOUTE APRES LECTURE : une colonne « derive du rythme pendant le foyer » ne lisait que le souffle commun des rythmes (periode 20 u.t.) ; elle est
   remplacee par l'agitation propre du rythme, ce souffle retire voix par voix ; et, au repos, le pas de temps du moteur vu depuis chaque voix.
   TEMOIN : le foyer calme (aucun battement), lu avec le meme calendrier allume/eteint : ce que la mesure rend quand rien ne bat.
2. CE QU'UNE VOIX DIT PENDANT UN MOT DIT-IL LE MOT ?  Les ecoutes de texte du 27/12 avec le pont d'aujourd'hui, mot a mot, a 12, 16, 24 et 48 pas par
   mot. Pour chaque voix : correlation de rang, sur les mots, entre l'entree que la voix recoit pour ce mot et la force de ce qu'elle dit pendant
   ce mot (moyenne de |O|). Par quart du choeur, des voix lentes aux rapides.
   TEMOIN : les memes mots melanges (200 tirages) : ce que la mesure rend quand l'entree ne correspond pas au mot.
Paris ecrits avant (message a Andrea, 31/12, vers 22 h 10) : 1. chaque voix bouge de la meme part d'elle-meme, donc dix fois plus en valeur pour les
rapides ; en ecarts entre voisines, moins de 1 pour les lentes, beaucoup plus pour les rapides. 2. a 12 pas par mot les rapides disent mieux le mot
que les lentes ; quand le tempo ralentit, les lentes rattrapent. (Le 2 est en partie attendu par construction : il faut a peu pres un tour a une voix
pour dire son amplitude.) Correction annoncee en meme temps : l'amplitude suit l'entree tout de suite (A = A0 · sigma(I) · enveloppe), l'idee « la
voix lente moyenne ce qui clignote » ne tient pas a cet endroit.
usage : python force_rapides.py <dossier des runs du 28/12> <dossier carte27> <dossier txt27>"""
import sys, os, glob, numpy as np
from scipy.stats import spearmanr, f_oneway
CENTRES=(14,32,50,80); GRAINES=(12345,7,777); COEUR=3
CHOSES=(('bat10',10.0),('bat2',2.0),('bat06',0.6),('bat04',0.4),('bat02',0.2))

def lire_run(f, periode=None):
    """Rend, pour les 7 voix du coeur : ecart allume-eteint du rythme et de l'amplitude (moyenne des periodes), rythme au repos, ecart entre voisines, derive."""
    d=np.load(f,allow_pickle=True); t=d['t']; dt=float(d['dt']); T0,T1=float(d['T0']),float(d['T1']); c=int(d['centre']); P=float(d['periode']) if periode is None else periode
    v=np.arange(c-COEUR,c+COEUR+1); i0=np.searchsorted(t,150.0); f0=d['F'][i0,v].astype(float); pas=float(np.mean(np.diff(d['F'][i0,c-COEUR:c+COEUR+1].astype(float))))
    pend=np.nonzero((t>=T0)&(t<T1))[0]; F=d['F'][pend][:,v].astype(float); A=d['A'][pend][:,v].astype(float); n=int(round(P/dt)); h=n//2; k=len(pend)//n
    Fp=F[:k*n].reshape(k,n,len(v)); Ap=A[:k*n].reshape(k,n,len(v))
    dF=(Fp[:,:h].mean(1)-Fp[:,h:].mean(1)); dA=(Ap[:,:h].mean(1)-Ap[:,h:].mean(1))                    # periode par periode : allume moins eteint
    res=propre(d,v); ag=res[pend].std(0); ag0=res[(t>=100.0)&(t<200.0)].std(0)       # AJOUTE APRES LECTURE : l'agitation propre du rythme, le souffle commun retire
    return dict(c=c, f0=f0.mean(), pas=pas, dF=float(dF.mean()), dA_rel=float(dA.mean()/max(A.mean(),1e-12)), ag=float(ag.mean()), ag0=float(ag0.mean()), ag_pas=float((ag*f0).mean()/pas), ag0_pas=float((ag0*f0).mean()/pas),
                In_on=float(d['In'][pend][:,c].max()), In_off=float(d['In'][pend][:,c].min()))

SOUFFLE=20.0
def propre(d, v):
    """AJOUTE APRES LECTURE. Tous les rythmes du choeur respirent ensemble (periode 20 u.t., de -19 % a +31 % : le rapport spirale du moteur). Ce souffle n'est pas une
    reponse a l'entree. On le retire voix par voix : le gabarit est le rythme de la voix au meme moment du souffle, moyenne sur les cinq souffles du repos (t 100 a 200).
    Rend (pas, voix) : rythme / rythme au repos, moins le gabarit. Son ecart-type est l'agitation propre de la voix."""
    t=d['t']; dt=float(d['dt']); i0=np.searchsorted(t,150.0); X=d['F'][:,v].astype(float)/d['F'][i0,v].astype(float); n=int(round(SOUFFLE/dt)); ph=np.round(t/dt).astype(int)%n
    rep=(t>=100.0)&(t<200.0); gab=np.array([X[rep&(ph==j)].mean(0) for j in range(n)]); return X-gab[ph]

def dire(f, tirages=200, graine=0):
    """Pour chaque voix : correlation de rang, sur les mots, entre l'entree du mot et la moyenne de |O| pendant le mot. Et le temoin des mots melanges."""
    d=np.load(f,allow_pickle=True); te=d['passe']==1; k=int(d['k']); tok=d['tok'][te].astype(int); O=np.abs(d['O'][te].astype(float)); I=d['I_tok'].astype(float); L=len(I)
    S=np.array([O[tok==i].mean(0) if (tok==i).any() else np.full(O.shape[1],np.nan) for i in range(L)]); ok=np.isfinite(S[:,0]); S=S[ok]; I=I[ok]
    rg=lambda X: np.argsort(np.argsort(X,axis=0),axis=0).astype(float); rs=rg(S); ri=rg(I); z=lambda X:(X-X.mean(0))/(X.std(0)+1e-12); zs=z(rs); zi=z(ri)
    r=(zs*zi).mean(0); rng=np.random.default_rng(graine); nul=np.array([(zs*zi[rng.permutation(len(zi))]).mean(0) for _ in range(tirages)])
    return dict(k=k, r=r, nul95=np.quantile(np.abs(nul),0.95,axis=0), mots=int(ok.sum()), f_tours=None)

if __name__=='__main__':
    D28,DC,DT=sys.argv[1:4]
    # ------------------------------------------------------------------ 1. le rythme
    R={}
    for nom,P in CHOSES:
        for c in CENTRES:
            for g in GRAINES:
                f=os.path.join(D28,f'res_ou_{nom}_c{c}_s{g}.npz')
                if os.path.exists(f): R[(nom,c,g)]=lire_run(f)
    T={(P,c,g):lire_run(os.path.join(D28,f'res_ou_calme_c{c}_s{g}.npz'),periode=P) for _,P in CHOSES for c in CENTRES for g in GRAINES if os.path.exists(os.path.join(D28,f'res_ou_calme_c{c}_s{g}.npz'))}
    x=next(iter(R.values())); print(f"1. DE COMBIEN BOUGE LE RYTHME D'UNE VOIX QUAND SON ENTREE S'ALLUME ET S'ETEINT ?  {len(R)} runs qui battent, {len(T)//len(CHOSES)} runs calmes (temoin) · entree allumee {x['In_on']:.2f}, eteinte {x['In_off']:.2f}")
    m=lambda nom,c,ch,src=None: np.array([(src or R)[(nom,c,g)][ch] for g in GRAINES if (nom,c,g) in (src or R)])
    print("   les lieux, du lent au rapide : centre · rythme au repos · periode de la voix (u.t.) · ecart entre voisines")
    print("   " + " | ".join(f"voix {c} · {m('bat2',c,'f0').mean():.2f} · {1/m('bat2',c,'f0').mean():.2f} · {m('bat2',c,'pas').mean():.3f}" for c in CENTRES))
    for nom,P in CHOSES:
        print(f"\n   LE FOYER BAT, PERIODE {P:g} u.t.   (moyenne des trois graines ; entre parentheses le temoin : le foyer calme lu avec le meme calendrier)")
        print("     centre | rythme allume moins eteint : en valeur · en part du rythme de la voix · en ecarts entre voisines | amplitude allumee moins eteinte, en part de l'amplitude moyenne | (ajoute apres lecture) agitation propre du rythme pendant le foyer : en part du rythme · en ecarts entre voisines [foyer calme]")
        for c in CENTRES:
            if not len(m(nom,c,'dF')): continue
            dF=m(nom,c,'dF'); f0=m(nom,c,'f0'); pas=m(nom,c,'pas'); tm=np.array([T[(P,c,g)]['dF'] for g in GRAINES if (P,c,g) in T]); tc=[T[(P,c,g)] for g in GRAINES if (P,c,g) in T]
            print(f"     {c:6d} | {dF.mean():+.3f} ({tm.mean():+.3f}) · {100*(dF/f0).mean():+5.1f} % · {(dF/pas).mean():+5.1f} | {100*m(nom,c,'dA_rel').mean():+6.1f} % | {100*m(nom,c,'ag').mean():4.1f} % · {m(nom,c,'ag_pas').mean():4.1f}  [{100*np.mean([x_['ag'] for x_ in tc]):4.1f} % · {np.mean([x_['ag_pas'] for x_ in tc]):4.1f}]")
        a=[np.abs(m(nom,c,'dF')/m(nom,c,'f0')) for c in CENTRES if len(m(nom,c,'dF'))>1]
        if len(a)==4: F_,p_=f_oneway(*a); print(f"     la part d'elle-meme dont chaque voix bouge differe-t-elle d'un lieu a l'autre ?  F = {F_:.1f}, p = {p_:.3f}")
    # --- AJOUTE APRES LECTURE : le pas de temps du moteur, vu depuis chaque voix ; et l'agitation au repos
    f=os.path.join(D28,'res_ou_calme_c50_s12345.npz'); d=np.load(f,allow_pickle=True); t=d['t']; dt=float(d['dt']); rep=(t>=100.0)&(t<200.0); A=d['A'][rep].astype(float); Fr=d['F'][rep].astype(float); med=np.median(A,0)
    res=propre(d,np.arange(100))[rep].std(0); f0=d['F'][np.searchsorted(t,150.0)].astype(float); pas=np.gradient(f0); dix=lambda X: " ".join(f"{X[a:a+10].mean():6.2f}" for a in range(0,100,10))
    print("\n   AJOUTE APRES LECTURE : AU REPOS (t 100 a 200, un run), par dixieme du choeur (voix 0-9, ..., 90-99)")
    print(f"     rythme (tours par u.t.)                                  : {dix(Fr.mean(0))}")
    print(f"     pas de temps du moteur par tour de la voix (dt = {dt:g})    : {dix(1.0/(Fr.mean(0)*dt))}")
    print(f"     irregularite de l'amplitude (ecart-type / mediane)       : {dix(A.std(0)/med)}")
    print(f"     agitation propre du rythme, en % du rythme               : {dix(100*res)}")
    print(f"     agitation propre du rythme, en ecarts entre voisines     : {dix(res*f0/pas)}")
    X=np.median(d['F'].astype(float)/f0,axis=1); print("     le souffle commun des rythmes (mediane des cent voix, 1 = t 150), de t = 195 a 215 : " + " ".join(f"{X[np.searchsorted(t,u)]:.2f}" for u in range(195,216,2)))
    # ------------------------------------------------------------------ 2. dire le mot
    ECOUTES=[('A',DC,'A'),('A',DC,'A_k16'),('A',DC,'A_k24'),('A',DC,'A_k48'),('D',DC,'D'),('D',DC,'D_k16'),('D',DC,'D_k24'),('E',DC,'E'),('E',DC,'E_k24'),('E',DT,'E_k48'),('B',DT,'B'),('H',DT,'H'),('A, autre graine',DT,'A_s7')]
    print("\n\n2. CE QU'UNE VOIX DIT PENDANT UN MOT DIT-IL LE MOT ?  correlation de rang, sur les mots, entre l'entree de la voix pour ce mot et la force de ce qu'elle dit pendant ce mot")
    print("   par quart du choeur, des voix lentes aux rapides (moyenne des 25 voix) ; entre parentheses le temoin : les mots melanges (95 % des tirages sont en dessous)")
    print("   ecoute            | pas par mot | duree du mot (u.t.) | quart lent | 2e quart | 3e quart | quart rapide | voix dont la mesure depasse le temoin : lentes (0-24) · rapides (75-99)")
    Q={}
    for txt,dd,nom in ECOUTES:
        f=os.path.join(dd,nom+'.npz')
        if not os.path.exists(f): continue
        x=dire(f); Q[(txt,x['k'])]=x; q=[x['r'][a:a+25].mean() for a in (0,25,50,75)]; n=[x['nul95'][a:a+25].mean() for a in (0,25,50,75)]; au=x['r']>x['nul95']
        print(f"   {txt:17s} | {x['k']:11d} | {x['k']*0.1:19.1f} | " + " | ".join(f"{q[i]:+.2f} ({n[i]:.2f})" for i in range(4)) + f" | {int(au[:25].sum())} sur 25 · {int(au[75:].sum())} sur 25")
    print("\n   par dixieme du choeur (voix 0-9, 10-19, ..., 90-99), le texte A a chaque tempo :")
    for k in (12,16,24,48):
        if ('A',k) in Q: print(f"     {k:2d} pas par mot : " + " ".join(f"{Q[('A',k)]['r'][a:a+10].mean():+.2f}" for a in range(0,100,10)))
    print("   (pour situer : a 12 pas par mot un mot dure 1,2 u.t. ; pendant un mot la voix la plus lente fait 0,6 tour, la plus rapide 7 tours)")
