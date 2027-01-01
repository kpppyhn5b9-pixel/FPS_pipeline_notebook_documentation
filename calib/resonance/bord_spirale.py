"""(01/01/2027) LE PENCHANT VIENT-IL DU BORD DE LA SECONDE SPIRALE ?  Une idee d'Andrea (« l'effet de bord du couplage spirale »).
Le moteur a deux « spirales » : les poids du couplage (utils.generate_spiral_weights ; options de bord `closed`, `mirror`) et la contrainte de rapport
entre voisines dans le calcul des rythmes (dynamics.compute_fn : chaque voix tiree a moitie vers r(t) x la voix d'avant, en partant de la voix 0 que
personne ne tire). Le souffle commun des rythmes vient de la seconde, qui n'a pas d'option de bord. La chaine supposee :
  1. les trente premieres voix ne respirent pas comme le choeur                                  (lu : pas_de_temps.py, point 5) ;
  2. la memoire de soi, qui compte le rythme de chaque voix par rapport a la moyenne du choeur, leur trouve donc une surprise permanente, par sa part
     « rythme » (uf), pas par sa part « amplitude » (uA) ;
  3. la nouveaute du geste y est donc toujours haute, l'ilot voisin toujours grand, et elle y tient mieux ce qui bat : le penchant.
Le banc (run_res.py, option SURPRISE, en memoire : le moteur n'est pas touche) : le foyer qui bat (periode 2 u.t.) aux quatre endroits, trois graines,
avec une nouveaute du geste qui ne recoit que la part « amplitude » de la surprise de soi. Reference : les runs du 28/12.
TEMOIN : le meme montage avec la surprise entiere redonne le run d'origine champ par champ ; et a chaque pas le montage verifie que la surprise passee
a la saillance est bien |uA| + |uf|.
Pari ecrit avant (message a Andrea, 01/01, 0 h 33) : le maillon 2 tient ; pour le 3, l'avantage du lieu lent se reduit nettement mais ne disparait pas
tout a fait (la part de l'amplitude y est sans doute aussi un peu plus forte).
usage : python bord_spirale.py <runs du 28/12> <dossier du banc>"""
import sys, os, numpy as np
from scipy.stats import f_oneway
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import force_rapides as FR
CENTRES=(14,32,50,80); GRAINES=(12345,7,777); V=(0,1,2,4,6,10,14,17,20,25,30,40,50,60,80,99)
dix=lambda X: " ".join(f"{np.nanmean(X[i:i+10]):5.2f}" for i in range(0,100,10))

def lire(f):
    d=np.load(f,allow_pickle=True); t=d['t']; c=int(d['centre']); pend=(t>=float(d['T0']))&(t<float(d['T1'])); In=d['In'].astype(float); on=pend&(In[:,c]>0.35); S=d['s'].astype(float)
    r=d['lect_resserrement'][pend]; ok=np.isfinite(r); n=d['lect_n'][pend]; il=d['lect_ilots'][pend]; av=il>0; v=np.arange(c-3,c+4); lo=np.arange(max(c-12,0),c); hi=np.arange(c+1,min(c+13,100))
    U=np.abs(d['uA'].astype(float)) if ('surprise_geste' in d.files and str(d['surprise_geste'])=='amplitude') else d['u'].astype(float)         # la surprise que le geste a recue
    with np.errstate(invalid='ignore',divide='ignore'): nov=np.clip((U/np.median(U,axis=1,keepdims=True)-1.0)/2.0,0.0,1.0)
    x=FR.lire_run(f)
    return dict(ecarte=100.0*np.mean(r[ok]>1.0), med=float(np.median(r[ok])), lu=100.0*ok.mean(), taille=float(np.nansum(n[av])/max(np.nansum(il[av]),1)), tenues=float(np.nanmean(d['lect_n'][on])),
                nov=float(np.nanmean(nov[on][:,v])), nov_lent=float(np.nanmean(nov[on][:,lo])), lent=float((S[on][:,lo]>0.05).sum(1).mean()), rapide=float((S[on][:,hi]>0.05).sum(1).mean()), dF=x['dF']/x['pas'], w=float(np.nanmean(d['w'][pend])))

if __name__=='__main__':
    D28,DB=sys.argv[1:3]
    # ---------------------------------------------------------------- 0. le temoin
    a=np.load(os.path.join(DB,'res_sp_tout_c50_s12345.npz'),allow_pickle=True); b=np.load(os.path.join(D28,'res_ou_bat2_c50_s12345.npz'),allow_pickle=True)
    dif=[k for k in b.files if not (np.array_equal(a[k],b[k],equal_nan=True) if a[k].dtype.kind in 'fiub' else a[k]==b[k])]
    t=a['t']; rep=(t>=100.0)&(t<200.0); uA=np.abs(a['uA'][rep].astype(float)); uf=np.abs(a['uf'][rep].astype(float)); u=a['u'][rep].astype(float); med=np.median(u,axis=1,keepdims=True); F=a['F'][rep].astype(float)
    print(f"0. TEMOIN : le montage avec la surprise entiere contre le run du 28/12 : {len(b.files)} champs, differents : {dif if dif else 'aucun'} · |uA| + |uf| contre la surprise enregistree : ecart max {np.nanmax(np.abs(uA+uf-u)):.0e}")
    # ---------------------------------------------------------------- 1 et 2. le souffle, et les deux parts de la surprise de soi
    print("\n1 et 2. AU REPOS (t 100 a 200), VOIX PAR VOIX : le souffle, et les deux parts de la surprise de soi")
    print("   voix                                             : " + " ".join(f"{v:5d}" for v in V))
    print("   ampleur du souffle du rythme (%)                 : " + " ".join(f"{100*(F[:,v].max()-F[:,v].min())/F[:,v].mean():5.1f}" for v in V))
    print("   part « rythme » de la surprise, |uf| (x 1000)    : " + " ".join(f"{1000*uf[:,v].mean():5.1f}" for v in V))
    print("   part « amplitude », |uA| (x 1000)                : " + " ".join(f"{1000*uA[:,v].mean():5.1f}" for v in V))
    print("   part du rythme dans la surprise de la voix (%)   : " + " ".join(f"{100*uf[:,v].mean()/(uf[:,v].mean()+uA[:,v].mean()):5.1f}" for v in V))
    print(f"   par dixieme du choeur, en nombre de medianes de la surprise du choeur : part « rythme » {dix((uf/med).mean(0))} | part « amplitude » {dix((uA/med).mean(0))} | surprise entiere {dix((u/med).mean(0))}")
    # ---------------------------------------------------------------- 3. le penchant, avec une nouveaute sans la part du rythme
    R={}
    for c in CENTRES:
        for g in GRAINES:
            for nom,f in (('ref',os.path.join(D28,f'res_ou_bat2_c{c}_s{g}.npz')),('amp',os.path.join(DB,f'res_sp_amplitude_c{c}_s{g}.npz'))):
                if os.path.exists(f): R[(nom,c,g)]=lire(f)
    print("\n3. LE PENCHANT : UN FOYER QUI BAT (periode 2 u.t.) A QUATRE ENDROITS · part du temps lisible ou son geste ecarte")
    for nom,titre in (('ref',"la nouveaute du geste recoit la surprise entiere (le moteur tel qu'il est, 28/12)"),('amp',"la nouveaute du geste ne recoit que la part « amplitude » (sans la part du rythme)")):
        if not any(k[0]==nom for k in R): continue
        print(f"   {titre}")
        print("     centre | " + " | ".join(f"graine {g:5d}" for g in GRAINES) + " | moyenne | resserrement median | voix tenues · voix par ilot | nouveaute au coeur · chez les 12 voisines lentes | voix saillantes cote lent · cote rapide | rythme allume moins eteint (ecarts) | bien-etre")
        for c in CENTRES:
            v=[R[(nom,c,g)] for g in GRAINES if (nom,c,g) in R]
            if not v: continue
            m=lambda k: np.mean([x[k] for x in v])
            print(f"     {c:6d} | " + " | ".join((f"{R[(nom,c,g)]['ecarte']:10.1f} %" if (nom,c,g) in R else "           -") for g in GRAINES) + f" | {m('ecarte'):5.1f} % | {m('med'):.2f} | {m('tenues'):4.1f} · {m('taille'):3.1f} | {m('nov'):.2f} · {m('nov_lent'):.2f} | {m('lent'):4.1f} · {m('rapide'):4.1f} | {m('dF'):+.2f} | {m('w'):.2f}")
        gr=[[R[(nom,c,g)]['ecarte'] for g in GRAINES if (nom,c,g) in R] for c in CENTRES]
        if all(len(x)>1 for x in gr): F_,p_=f_oneway(*gr); print(f"     l'endroit compte-t-il ?  F = {F_:.1f}, p = {p_:.3f}")
    # ---------------------------------------------------------------- 4. les rythmes naturels et la cascade (01/01/2027 au soir, apres l'histoire racontee par Andrea)
    import json, io, contextlib; RAC=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); sys.path.insert(0,RAC); import init as _init
    cfg=json.load(open(os.path.join(RAC,'config.json')))
    with contextlib.redirect_stdout(io.StringIO()): f0=np.array([x['f0'] for x in _init.init_strates(cfg)],dtype=float)
    phi=float(cfg['spiral']['phi']); Fm=F.mean(0); p=np.zeros(len(f0)); p[0]=f0[0]
    for n in range(len(f0)-1): p[n+1]=0.5*f0[n+1]+0.5*phi*p[n]                      # la seule cascade : chaque voix tiree a moitie vers phi x la voix d'avant, en partant de la voix 0
    W=(0,1,2,3,4,6,8,10,14,20,30,40,50,70,99)
    print("\n4. LES RYTHMES NATURELS ET LA CASCADE (lecture faite apres l'histoire racontee par Andrea : le rapport dore est dans l'equation des rythmes depuis le debut)")
    print("   voix                                        : " + " ".join(f"{v:5d}" for v in W))
    print("   rythme naturel de la voix (f0)              : " + " ".join(f"{f0[v]:5.2f}" for v in W))
    print("   rythme moyen au repos dans le moteur        : " + " ".join(f"{Fm[v]:5.2f}" for v in W))
    print("   rapport moteur / naturel                    : " + " ".join(f"{Fm[v]/f0[v]:5.2f}" for v in W))
    print("   la seule cascade, calculee a la main        : " + " ".join(f"{p[v]:5.2f}" for v in W))
    print(f"   rythmes naturels de {f0.min():.2f} a {f0.max():.2f} ; dans le moteur de {Fm.min():.2f} a {Fm.max():.2f} · la cascade installee multiplie par 1 / (2 - phi) = phi au carre = {1.0/(2.0-phi):.3f} · elle ne se pose que si le rapport est inferieur a 2")
