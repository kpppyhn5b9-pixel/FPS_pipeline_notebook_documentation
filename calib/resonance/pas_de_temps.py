"""(31/12/2026) LE PAS DE TEMPS, VU DEPUIS LES VOIX RAPIDES. Suite de force_rapides.py. Avec dt = 0,1 la moitie rapide du choeur fait un tour en moins de
trois pas de temps, le dernier cinquieme en moins de deux. Le banc : le meme moteur, la meme config, avec dt = 0,05 pose EN MEMOIRE seulement
(run_res.py et ecoute_lect.py, option DT ; ni le moteur ni config.json ne sont touches ; sans l'option les deux bancs redonnent les memes fichiers).
  le foyer qui bat (periode 2 u.t.) aux quatre endroits du choeur, trois graines : a dt = 0,1 (les runs du 28/12) et a dt = 0,05 ;
  deux textes (A, D) avec le pont d'aujourd'hui, mot a mot, un mot dure 1,2 u.t. : 12 pas par mot a dt = 0,1 (27/12), 24 pas a dt = 0,05.
TEMOIN, lu d'abord : au repos, ce qui est regle en temps doit rester pareil avec le pas fin (rythmes, souffle, amplitude, bien-etre).
Criteres et paris ecrits avant (message a Andrea, 31/12, vers 22 h 20) : 1. assez sur : la marche a la voix 50 disparait (amplitude aussi reguliere
partout, la moitie rapide dit le mot aussi bien que la lente). 2. pas sur : le penchant reste (le lieu lent tient toujours mieux ce qui bat).
Ce que dirait l'autre reponse : a 0,05 les voix 32 et 50 ont autant de pas par tour que la voix 14 a 0,1 ; si elles se mettent a tenir ce qui bat
et que seule la 80 peine encore, le penchant est le pas de temps.
usage : python pas_de_temps.py <runs du 28/12> <carte27> <dossier du banc a dt 0,05> [<dossier des deux runs aux bords closed et mirror>]"""
import sys, os, numpy as np
from scipy.stats import f_oneway
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))); import force_rapides as FR
CENTRES=(14,32,50,80); GRAINES=(12345,7,777)
dix=lambda X: " ".join(f"{np.nanmean(X[i:i+10]):6.2f}" for i in range(0,100,10))

def repos(f):
    d=np.load(f,allow_pickle=True); t=d['t']; dt=float(d['dt']); rep=(t>=100.0)&(t<200.0); A=d['A'][rep].astype(float); F=d['F'].astype(float); f0=F[np.searchsorted(t,150.0)]; med=np.median(A,0)
    g=np.median(F/f0,axis=1)[rep]; x=g-g.mean(); ac=np.correlate(x,x,'full')[len(x)-1:]; lag=np.argmax(ac[int(5/dt):int(60/dt)])+int(5/dt); pen=(t>=200.0)&(t<260.0)
    return dict(dt=dt, f0=f0, tours=1.0/(F[rep].mean(0)*dt), med=med, irr=A.std(0)/med, souffle=(g.min(),g.max(),lag*dt), pas=float(np.mean(np.diff(f0[40:61]))),
                **{k:(float(np.nanmean(d[k][rep])),float(np.nanmean(d[k][pen]))) for k in ('w','effort','err','surprise','disp','gamma')})

def tenue(f):
    d=np.load(f,allow_pickle=True); t=d['t']; pend=(t>=float(d['T0']))&(t<float(d['T1'])); r=d['lect_resserrement'][pend]; ok=np.isfinite(r); n=d['lect_n'][pend]; il=d['lect_ilots'][pend]; av=il>0
    return dict(lu=100.0*ok.mean(), ecarte=(100.0*np.mean(r[ok]>1.0) if ok.sum()>20 else np.nan), med=(float(np.median(r[ok])) if ok.sum()>20 else np.nan), w=float(np.nanmean(d['w'][pend])),
                taille=float(np.nansum(n[av])/max(np.nansum(il[av]),1)), m=float(d['m'][np.searchsorted(t,float(d['T1']))-1].max()))

def nouveaute(f):
    """AJOUTE APRES LECTURE (31/12). La saillance du geste = contexte x nouveaute pour soi ; nouveaute = clip((u / mediane(u) - 1) / 2, 0, 1), u la surprise de soi
    (dynamics.update_self_memory). Sur les 7 voix du coeur : u / mediane au repos, puis quand l'entree est allumee ; la nouveaute ; la part des voix du coeur saillantes."""
    d=np.load(f,allow_pickle=True); t=d['t']; c=int(d['centre']); v=np.arange(c-3,c+4); U=d['u'].astype(float); In=d['In'].astype(float); S=d['s'].astype(float)
    with np.errstate(invalid='ignore',divide='ignore'): r=U/np.median(U,axis=1,keepdims=True)
    on=(t>=float(d['T0']))&(t<float(d['T1']))&(In[:,c]>0.35); rp=(t>=100.0)&(t<200.0); nov=np.clip((r-1.0)/2.0,0.0,1.0)
    return dict(u_rep=float(np.nanmean(r[rp][:,v])), u_on=float(np.nanmean(r[on][:,v])), nov=float(np.nanmean(nov[on][:,v])), sail=100.0*float((S[on][:,v]>0.05).mean()), tenues=float(np.nanmean(d['lect_n'][on])), profil=np.nanmean(r[rp],0))

def dire(f, un_sur=1):
    """Comme force_rapides.dire ; un_sur = 2 : on ne lit qu'un pas sur deux de ce que la voix dit (la meme lecture qu'a dt = 0,1, sur un moteur qui a tourne plus fin)."""
    d=np.load(f,allow_pickle=True); te=np.nonzero(d['passe']==1)[0][::un_sur]; tok=d['tok'][te].astype(int); O=np.abs(d['O'][te].astype(float)); I=d['I_tok'].astype(float); L=len(I)
    S=np.array([O[tok==i].mean(0) for i in range(L) if (tok==i).any()]); I=I[[i for i in range(L) if (tok==i).any()]]
    rg=lambda X: np.argsort(np.argsort(X,axis=0),axis=0).astype(float); z=lambda X:(X-X.mean(0))/(X.std(0)+1e-12); return (z(rg(S))*z(rg(I))).mean(0), int(d['k']), float(d['dt']), O.std(0)

if __name__=='__main__':
    D28,DC,DD=sys.argv[1:4]
    # ------------------------------------------------------------------ 0. le temoin : le repos
    a=repos(os.path.join(D28,'res_ou_bat2_c32_s7.npz')); b=repos(os.path.join(DD,'res_dt_bat2_c32_s7.npz'))
    print("0. LE TEMOIN : AU REPOS (t 100 a 200), LE MEME RUN (graine 7) AUX DEUX PAS DE TEMPS")
    for nom,x in (('dt = 0,1 ',a),('dt = 0,05',b)):
        print(f"   {nom} | rythme au repos, par dixieme du choeur : {dix(x['f0'])}")
        print(f"             | pas de temps par tour de la voix       : {dix(x['tours'])}")
        print(f"             | amplitude mediane (x 1000)             : {dix(1000*x['med'])}")
        print(f"             | irregularite de l'amplitude            : {dix(x['irr'])}")
        print(f"             | souffle commun des rythmes : de {x['souffle'][0]:.2f} a {x['souffle'][1]:.2f}, periode {x['souffle'][2]:.1f} u.t. · ecart entre voisines {x['pas']:.4f}")
        print(f"             | au repos (pendant le foyer) : bien-etre {x['w'][0]:.2f} ({x['w'][1]:.2f}) · effort {x['effort'][0]:.0f} ({x['effort'][1]:.0f}) · erreur {1000*x['err'][0]:.2f} ({1000*x['err'][1]:.2f}) x 0,001 · surprise {x['surprise'][0]:.3f} ({x['surprise'][1]:.3f}) · dispersion {x['disp'][0]:.4f} ({x['disp'][1]:.4f}) · gamma {x['gamma'][0]:.2f}")
    print(f"   ecart max des rythmes au repos entre les deux pas : {np.abs(a['f0']-b['f0']).max():.1e}")
    # ------------------------------------------------------------------ 1. dire le mot
    print("\n1. CE QU'UNE VOIX DIT PENDANT UN MOT DIT-IL LE MOT ?  (un mot dure 1,2 u.t. dans les trois lectures) · par dixieme du choeur, des voix lentes aux rapides")
    for txt in ('A','D'):
        f1=os.path.join(DC,txt+'.npz'); f2=os.path.join(DD,txt+'_dt.npz')
        if os.path.exists(f1): r,k,dt,_=dire(f1); print(f"   {txt} | dt = 0,1, {k} pas par mot                                : {dix(r)} | moitie lente {r[:50].mean():+.2f} · moitie rapide {r[50:].mean():+.2f}")
        if os.path.exists(f2):
            r,k,dt,_=dire(f2); print(f"   {txt} | dt = 0,05, {k} pas par mot, tout lu                      : {dix(r)} | moitie lente {r[:50].mean():+.2f} · moitie rapide {r[50:].mean():+.2f}")
            r,k,dt,_=dire(f2,2); print(f"   {txt} | dt = 0,05, le moteur tourne fin, lu un pas sur deux      : {dix(r)} | moitie lente {r[:50].mean():+.2f} · moitie rapide {r[50:].mean():+.2f}")
    for txt in ('A','D'):
        f1=os.path.join(DC,txt+'.npz'); f2=os.path.join(DD,txt+'_dt.npz')
        if os.path.exists(f1) and os.path.exists(f2):
            x=np.load(f1,allow_pickle=True); y=np.load(f2,allow_pickle=True); t1=x['passe']==1; t2=y['passe']==1; i1=np.nonzero(t1)[0][-1]; i2=np.nonzero(t2)[0][-1]
            c=lambda u,v: float(np.corrcoef(u,v)[0,1]) if u.std()>0 and v.std()>0 else float('nan')
            print(f"   {txt} | l'ecoute entiere aux deux pas : bien-etre moyen {np.nanmean(x['w'][t1]):.2f} · {np.nanmean(y['w'][t2]):.2f} | son geste ecarte {100*np.nanmean(x['lect_resserrement'][t1][np.isfinite(x['lect_resserrement'][t1])]>1):.0f} % · {100*np.nanmean(y['lect_resserrement'][t2][np.isfinite(y['lect_resserrement'][t2])]>1):.0f} % du temps lisible | voix cheries (m > 0,5) a la fin {int((x['m'][i1]>0.5).sum())} · {int((y['m'][i2]>0.5).sum())} | ce qu'elle cherit, d'un pas a l'autre : {c(x['m'][i1],y['m'][i2]):+.2f} | designation (temps par voix) : {c(np.nan_to_num(x['ctx'][t1]).sum(0)*0.1,np.nan_to_num(y['ctx'][t2]).sum(0)*0.05):+.2f}")
    # ------------------------------------------------------------------ 2. le penchant
    T={}
    for c in CENTRES:
        for g in GRAINES:
            for nom,f in (('0,1',os.path.join(D28,f'res_ou_bat2_c{c}_s{g}.npz')),('0,05',os.path.join(DD,f'res_dt_bat2_c{c}_s{g}.npz'))):
                if os.path.exists(f): T[(nom,c,g)]=tenue(f); T[(nom,c,g)].update(FR.lire_run(f)); T[(nom,c,g)].update(nouveaute(f))
    print("\n2. LE PENCHANT : UN FOYER QUI BAT (periode 2 u.t.) A QUATRE ENDROITS DU CHOEUR · part du temps lisible ou son geste ecarte")
    for nom in ('0,1','0,05'):
        if not any(k[0]==nom for k in T): continue
        tours={c:np.mean([1.0/(T[(nom,c,g)]['f0']*(0.1 if nom=='0,1' else 0.05)) for g in GRAINES if (nom,c,g) in T]) for c in CENTRES if any((nom,c,g) in T for g in GRAINES)}
        print(f"   dt = {nom}    centre (pas de temps par tour) | " + " | ".join(f"graine {g:5d}" for g in GRAINES) + " | moyenne | lisible | resserrement median | voix par ilot | bien-etre | rythme allume moins eteint (ecarts entre voisines) | agitation propre (ecarts)")
        for c in CENTRES:
            v=[T[(nom,c,g)] for g in GRAINES if (nom,c,g) in T]
            if not v: continue
            print(f"                {c:2d} ({tours[c]:4.1f})                  | " + " | ".join((f"{T[(nom,c,g)]['ecarte']:10.1f} %" if (nom,c,g) in T else "           -") for g in GRAINES) + f" | {np.mean([x['ecarte'] for x in v]):5.1f} % | {np.mean([x['lu'] for x in v]):5.1f} % | {np.mean([x['med'] for x in v]):.2f} | {np.mean([x['taille'] for x in v]):4.1f} | {np.mean([x['w'] for x in v]):.2f} | {np.mean([x['dF']/x['pas'] for x in v]):+.2f} | {np.mean([x['ag_pas'] for x in v]):.1f}")
        gr=[[T[(nom,c,g)]['ecarte'] for g in GRAINES if (nom,c,g) in T] for c in CENTRES]
        if all(len(x)>1 for x in gr): F_,p_=f_oneway(*gr); print(f"                l'endroit compte-t-il ?  F = {F_:.1f}, p = {p_:.3f}")
    # ------------------------------------------------------------------ 3. une piste, ajoutee apres lecture : la nouveaute pour soi
    print("\n3. UNE PISTE (ajoutee apres lecture) : LA NOUVEAUTE POUR SOI N'EST PAS LA MEME PARTOUT, MEME AU REPOS")
    print("   la saillance du geste = contexte x nouveaute pour soi ; nouveaute = clip((u / mediane(u) - 1) / 2, 0, 1), u la surprise de soi de chaque voix")
    for nom in ('0,1','0,05'):
        k=[x for x in T if x[0]==nom]
        if not k: continue
        print(f"   dt = {nom} | au repos, u / mediane du choeur, par dixieme (un run) : {dix(T[k[0]]['profil'])}")
        print("             centre | u / mediane au repos · quand l'entree est allumee | nouveaute | voix du coeur saillantes | voix tenues · voix par ilot | son geste ecarte")
        for c in CENTRES:
            v=[T[(nom,c,g)] for g in GRAINES if (nom,c,g) in T]
            if v: print(f"                 {c:2d} | {np.mean([x['u_rep'] for x in v]):.2f} · {np.mean([x['u_on'] for x in v]):.2f} | {np.mean([x['nov'] for x in v]):.2f} | {np.mean([x['sail'] for x in v]):3.0f} % | {np.mean([x['tenues'] for x in v]):4.1f} · {np.mean([x['taille'] for x in v]):3.1f} | {np.mean([x['ecarte'] for x in v]):4.1f} %")
    # ------------------------------------------------------------------ 4. deux verifications ajoutees le 31/12 vers minuit (questions d'Andrea)
    print("\n4. DEUX VERIFICATIONS (31/12, minuit)")
    print("   a. LES VOIX SONT-ELLES REPLIEES ?  une voix est repliee quand elle fait plus d'un demi-tour par pas de temps · le meme run aux deux pas, t 100 a 260")
    for nom,f in (('0,1 ',os.path.join(D28,'res_ou_bat2_c32_s7.npz')),('0,05',os.path.join(DD,'res_dt_bat2_c32_s7.npz'))):
        d=np.load(f,allow_pickle=True); t=d['t']; dt=float(d['dt']); k=(t>=100.0)&(t<260.0); tr=d['F'][k].astype(float)*dt
        print(f"      dt = {nom} | rythme le plus haut atteint {tr.max()/dt:.2f} (limite {0.5/dt:.0f}) · voix jamais repliees {int(((tr>0.5).mean(0)==0).sum())} sur 100 · part du temps repliee, par dixieme (%) : {dix(100*(tr>0.5).mean(0))} · pas par tour au pire moment du souffle : {dix(1.0/tr.max(0))}")
    print("   b. DE QUEL COTE PENCHE L'ILOT ?  (pari ecrit avant : la baisse du rythme au lieu lent est une trace ; l'ilot y deborde du cote des voix plus lentes, plus « neuves pour elles-memes », et le geste tire le coeur vers sa moyenne)")
    print("      quand l'entree est allumee, jusqu'a 12 voix de chaque cote du centre : voix saillantes du cote lent · du cote rapide | centre de gravite de la saillance, en voix (negatif = vers les lentes) | rythme allume moins eteint (ecarts entre voisines)")
    for nom,D,pre in (('0,1 ',D28,'res_ou_bat2'),('0,05',DD,'res_dt_bat2')):
        for c in CENTRES:
            R=[]
            for g in GRAINES:
                f=os.path.join(D,f'{pre}_c{c}_s{g}.npz')
                if not os.path.exists(f): continue
                d=np.load(f,allow_pickle=True); t=d['t']; In=d['In'].astype(float); S=d['s'].astype(float); on=(t>=200.0)&(t<260.0)&(In[:,c]>0.35); lo=np.arange(max(c-12,0),c); hi=np.arange(c+1,min(c+13,100)); v=np.arange(max(c-12,0),min(c+13,100))
                w=S[on][:,v]; cg=float(((w*(v-c)).sum(1)/np.maximum(w.sum(1),1e-12))[w.sum(1)>0].mean()); x=FR.lire_run(f); R.append(((S[on][:,lo]>0.05).sum(1).mean(),(S[on][:,hi]>0.05).sum(1).mean(),cg,x['dF']/x['pas']))
            if R: m=np.mean(R,0); print(f"      dt = {nom} centre {c:2d} | {m[0]:4.1f} · {m[1]:4.1f} | {m[2]:+5.2f} | {m[3]:+.2f}")
    # ------------------------------------------------------------------ 5. l'effet de bord du couplage spirale (01/01/2027, idee d'Andrea ; pari ecrit avant de lire)
    print("\n5. LE SOUFFLE DES RYTHMES, VOIX PAR VOIX, AU REPOS (t 100 a 200, un run a dt = 0,1) : l'effet de bord du couplage spirale")
    print("   (dynamics.compute_fn : chaque voix est tiree a moitie vers r(t) x le rythme de la voix d'avant, en partant de la voix 0 que personne ne tire ; r(t) = phi + epsilon sin(2 pi omega t))")
    print("   pari ecrit avant : la voix 0 ne respire presque pas, l'ampleur grandit sur les premieres voix puis se stabilise, en quelques voix et pas en trente")
    d=np.load(os.path.join(D28,'res_ou_bat2_c50_s12345.npz'),allow_pickle=True); t=d['t']; F=d['F'][(t>=100.0)&(t<200.0)].astype(float); rel=F/F.mean(1,keepdims=True)
    print("   voix                                                    : " + " ".join(f"{v:5d}" for v in (0,1,2,3,4,5,6,8,10,12,14,17,20,25,30,40,50,60,70,80,90,99)))
    print("   ampleur du souffle, (max - min) / moyenne, en %         : " + " ".join(f"{100*(F[:,v].max()-F[:,v].min())/F[:,v].mean():5.1f}" for v in (0,1,2,3,4,5,6,8,10,12,14,17,20,25,30,40,50,60,70,80,90,99)))
    print("   ondulation du rythme compte par rapport a la moyenne du choeur (ce que lit la memoire de soi), en % : " + " ".join(f"{100*rel[:,v].std()/rel[:,v].mean():5.2f}" for v in (0,1,2,3,4,5,6,8,10,12,14,17,20,25,30,40,50,60,70,80,90,99)))
    # ------------------------------------------------------------------ 6. les options de bord du couplage (01/01/2027, question d'Andrea ; pari ecrit avant de lire)
    if len(sys.argv)>4:
        DB=sys.argv[4]; V=(0,1,2,4,6,10,14,20,30,50,80,99); import utils as _u
        print("\n6. LES OPTIONS DE BORD DU COUPLAGE (`coupling.closed`, `coupling.mirror`, allumees en memoire : run_res.py, COUPLAGE=...) CHANGENT-ELLES LE SOUFFLE ?")
        print("   pari ecrit avant : non ; elles reglent les POIDS du couplage (utils.generate_spiral_weights), le souffle vient de la contrainte de rapport entre voisines (dynamics.compute_fn), qui part de la voix 0")
        print("   voix                                        : " + " ".join(f"{v:5d}" for v in V))
        for nom,f in (('ouvert (la config)',os.path.join(D28,'res_ou_bat2_c50_s12345.npz')),('closed',os.path.join(DB,'res_bord_closed_c50_s12345.npz')),('mirror',os.path.join(DB,'res_bord_mirror_c50_s12345.npz'))):
            if not os.path.exists(f): continue
            d=np.load(f,allow_pickle=True); t=d['t']; rp=(t>=100.0)&(t<200.0); F=d['F'][rp].astype(float); U=d['u'][rp].astype(float)
            with np.errstate(invalid='ignore',divide='ignore'): r=U/np.median(U,axis=1,keepdims=True)
            print(f"   {nom:18s} ampleur du souffle (%) : " + " ".join(f"{100*(F[:,v].max()-F[:,v].min())/F[:,v].mean():5.1f}" for v in V) + f" | u / mediane au repos, par dixieme : {dix(np.nanmean(r,0))}")
        print("   les poids, sur un choeur de 6 voix (ligne i = ce que la voix i recoit) :")
        for nom,kw in (('ouvert (la config)',{}),('closed',{'closed':True}),('mirror',{'mirror':True})):
            W=np.array(_u.generate_spiral_weights(6,c=0.1,**kw)); print(f"   {nom:18s} voix 0 : {W[0].tolist()} · derniere voix : {W[5].tolist()}")
