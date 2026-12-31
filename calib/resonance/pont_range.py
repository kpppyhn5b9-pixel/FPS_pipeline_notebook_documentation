"""(31/12/2026) RANGER LES TRAITS : la troisieme piece du pont, « quelle voix recoit quoi », version « le monde ». HORS MOTEUR.
D'ou ca vient : avec le pont « rare et qui dure » (sections 19 a 22), elle garde peu et sa porte suit le sujet, mais les traits sont poses AU
HASARD le long du choeur : ceux qui s'allument ensemble ne sont pas voisins, ses lieux sont des miettes d'une voix (section 20), son geste n'a
rien a tenir. Idee d'Andrea (27/12) : des voix eparses qui vont ensemble comptent comme un lieu. Ici on la prend par le pont : ranger les traits
pour que ceux qui s'allument ensemble soient voisins. Les traits, la porte, l'echelle ne changent pas : seul l'ORDRE le long du choeur change.
Comment : sur le corpus (jamais sur les textes temoins), on compte quels traits sont actifs aux memes mots (correlation de leur activite), puis
on cherche un ordre en chaine ou les voisins se ressemblent : ordre spectral (vecteur de Fiedler) et ordre hierarchique (liens moyens, feuilles
ordonnees au mieux). On retient celui dont les voisins se ressemblent le plus SUR LE CORPUS.
TEMOIN : les memes traits ranges au hasard (l'ordre du 29/12) ; les entrees refaites ici doivent redonner celles exportees le 29/12.
Lecture hors moteur, sur les textes temoins : a chaque mot, les voix dont le contexte depasse 0,1 (clip((I - mediane)/0,5)) ; taille des groupes
de voix voisines ; part des voix allumees qui ont une voisine allumee. (Le geste de la FPS lit le contexte de l'instant, pas la scene.)
Pari ecrit avant (message a Andrea, 31/12, 20 h 30) : des lieux de deux a trois voix, pas la taille d'un foyer.
usage : python pont_range.py <dossier du corpus> <dossier de travail> [<dossier ou exporter les entrees rangees>]"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S, pont_rare as R, pont_rare_scene as RS
N=S.N; ECH=S.ECH; K=5; TAU_MOTS=4.0; ICI=os.path.dirname(os.path.abspath(__file__))

def groupes(I):
    """A chaque mot : voix au-dessus du contexte 0,1 ; rend (voix allumees par mot, voix par groupe de voisines, part des allumees qui ont une voisine allumee)."""
    c=np.clip((I-np.median(I,axis=1,keepdims=True))/0.5,0.0,1.0)>0.1; nb=0; ng=0; av=0
    for row in c:
        e=np.diff(np.r_[0,row.astype(int),0]); a=np.nonzero(e==1)[0]; b=np.nonzero(e==-1)[0]; L=b-a; nb+=int(row.sum()); ng+=len(L); av+=int(L[L>=2].sum())
    return nb/len(c), nb/max(ng,1), 100.0*av/max(nb,1)

if __name__=='__main__':
    corpus,trav=sys.argv[1],sys.argv[2]
    fich={os.path.basename(f)[:-4]:f for f in glob.glob(os.path.join(ICI,'textes29','*.txt'))+glob.glob(os.path.join(ICI,'textes29','andrea','*.txt'))}
    Eb={S.COURT[t]:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True)['E'].astype(float) for t in S.TEXTES}; Eb.update({n:np.load(os.path.join(trav,n+'.npy')).astype(float) for n in fich if os.path.exists(os.path.join(trav,n+'.npy'))})
    TOUS=list(Eb); HAB=('A','B','C','D','E'); C=np.load(os.path.join(corpus,'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+S.SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>S.SAUTE+2]; Z={t:z(Eb[t]) for t in TOUS}
    Xl=np.concatenate([RS.lisser(Zc[a:b],TAU_MOTS) for a,b in seg]); ml=Xl.mean(0); sl=Xl.std(0)+1e-9; Xn=(Xl-ml)/sl; Zl={t:(RS.lisser(Z[t],TAU_MOTS)-ml)/sl for t in TOUS}
    enc,ev,morts,expl=R.autoencodeur(Xn,K,graine=2026); brut={t:enc(Zl[t]) for t in TOUS}; Ac=enc(Xn)>0
    def entree(ordre):
        br={t:brut[t][:,ordre] for t in TOUS}; P5=np.concatenate([br[t] for t in HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf); return {t:(br[t]-mu)/sd*ECH for t in TOUS}
    # --- quels traits s'allument ensemble, sur le corpus
    viv=Ac.std(0)>0; Cc=np.zeros((N,N)); Cc[np.ix_(viv,viv)]=np.corrcoef(Ac[:,viv].T.astype(float)); np.fill_diagonal(Cc,0.0)
    ordres={'hasard (29/12)':np.random.default_rng(2026).permutation(N)}
    W=np.maximum(Cc,0.0); Lp=np.diag(W.sum(1))-W; val,vec=np.linalg.eigh(Lp+1e-9*np.eye(N)); ordres['spectral']=np.argsort(vec[:,1])
    from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
    from scipy.spatial.distance import squareform
    Dm=1.0-Cc; np.fill_diagonal(Dm,0.0); Dm=(Dm+Dm.T)/2; cond=squareform(Dm,checks=False); ordres['hierarchique']=leaves_list(optimal_leaf_ordering(linkage(cond,'average'),cond))
    vois=lambda o: float(np.mean([Cc[o[i],o[i+1]] for i in range(N-1)]))
    print(f"TRAITS : graine 2026, {int((~viv).sum())} jamais actifs sur le corpus · correlation moyenne de l'activite de deux traits : {Cc[np.triu_indices(N,1)].mean():+.3f} · la plus forte : {Cc.max():+.2f} · pour un trait, sa meilleure voisine possible (mediane) : {np.median(Cc.max(1)):+.2f}")
    print("\nSUR LE CORPUS : ressemblance moyenne entre voisins le long du choeur")
    for n,o in ordres.items(): print(f"  {n:16s} : {vois(o):+.3f}")
    choisi=max((n for n in ordres if n!='hasard (29/12)'), key=lambda n: vois(ordres[n])); print(f"  ordre retenu (le meilleur sur le corpus) : {choisi}")
    # --- temoin : l'ordre au hasard redonne les entrees du 29/12
    e0=entree(ordres['hasard (29/12)']); f29='/home/claude/work/ec29/entrees'
    if os.path.isdir(f29): print("\nTEMOIN : entrees refaites (ordre au hasard) contre celles exportees le 29/12, ecart max : " + " · ".join(f"{t} {float(np.abs(e0[t]-np.load(os.path.join(f29,t+'_rares_scene.npy'))).max()):.1e}" for t in ('A','B','D','Dp','E')))
    # --- lecture hors moteur sur les textes temoins
    print("\nSUR LES TEXTES (jamais vus) : voix allumees par mot · voix par groupe de voisines · part des voix allumees qui ont une voisine allumee")
    anciens=('A','B','D','Dp'); neufs=[t for t in TOUS if '_' in t]
    for n,o in ordres.items():
        e=entree(o); g={t:groupes(e[t]) for t in TOUS}; f=lambda ts,k: f"{min(g[t][k] for t in ts):.2f} a {max(g[t][k] for t in ts):.2f}"
        print(f"  {n:16s} | anciens (A, B, D, Dp) : {f(anciens,0)} · {f(anciens,1)} · {min(g[t][2] for t in anciens):.0f} a {max(g[t][2] for t in anciens):.0f} % | neufs ({len(neufs)}) : {f(neufs,0)} · {f(neufs,1)} · {min(g[t][2] for t in neufs):.0f} a {max(g[t][2] for t in neufs):.0f} %")
    rng=np.random.default_rng(7); hs=[groupes(entree(rng.permutation(N))['A'])[1] for _ in range(20)]; print(f"  vingt autres ordres au hasard, texte A, voix par groupe : {min(hs):.2f} a {max(hs):.2f}")
    np.save(os.path.join(trav,'ordre_range.npy'),ordres[choisi]); print("\nORDRE RETENU (trait pose a chaque voix, de la voix 0 a la voix 99) : " + ' '.join(str(int(x)) for x in ordres[choisi]))
    if len(sys.argv)>3:
        os.makedirs(sys.argv[3],exist_ok=True); e=entree(ordres[choisi])
        for t in TOUS: np.save(os.path.join(sys.argv[3],t+'_rares_range.npy'),e[t])
        print('entrees rangees exportees dans',sys.argv[3])
