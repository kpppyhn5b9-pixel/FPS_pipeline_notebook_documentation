"""(29/12/2026) LE TEST DU SUJET, HORS MOTEUR : ce que sa porte designe suit-il le sujet sur des textes NEUFS, et distingue-t-elle un texte de son contraire ?
D'ou ca vient : sections 19 et 20 : avec le pont « rare et qui dure », ce qu'elle designe et garde suit le sujet. Mais sur deux paires de
paraphrases seulement. Tests convenus avec Andrea : d'autres textes ; un texte qui dit la NEGATION (ajout d'Andrea) ; des rivaux plus simples.
Les textes : les sept temoins de calib/textes_sens, plus douze textes neufs (textes29/) : quatre sujets (J, K, L, M), chacun avec un original,
une paraphrase (meme sens, autres mots) et une negation (memes mots, sens inverse). Rien ne les a vus : ni le corpus, ni l'habitude commune.
Les ponts : repere = hasard + scene tau 5 (moyenne rendue) ; « rares sur la scene » (pont_rare_scene.py), quatre graines d'apprentissage ;
trois rivaux : scene rare (hasard) : aucune apprentissage ; acp de la scene, rare : des directions apprises (plus grande variance de la scene du
corpus), rendues rares par competition (les 5 plus fortes) ; k-moyennes sur la scene : 100 centres appris, les 5 plus proches.
La lecture : la porte rejouee (ordre_porte.py) ; pour deux textes, la correlation, sur les cent voix, du temps total de designation.
Ecrit avant de lire (message a Andrea, 29/12, 21 h 45) : 1. les paraphrases partagent (au moins +0,5) dans les quatre sujets neufs ; 2. les
sujets sans rapport restent autour de 0 ; 3. la negation. Pari : 1 et 2 tenus ; 3 : la negation partage autant que la paraphrase, voire plus
(le sens fin n'y est pas) ; les rivaux simples suivent le sujet presque aussi bien.
usage : python sujet_test.py <dossier du corpus> <dossier de travail (activations des textes neufs)>"""
import sys, os, glob, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S, pont_rare as R, pont_rare_scene as RS
N=S.N; ECH=S.ECH; K=5; TAU_MOTS=4.0; ICI=os.path.dirname(os.path.abspath(__file__))

if __name__=='__main__':
    corpus,trav=sys.argv[1],sys.argv[2]; os.makedirs(trav,exist_ok=True)
    noms=sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ICI,'textes29','*.txt'))); Eb={}
    if not all(os.path.exists(os.path.join(trav,n+'.npy')) for n in noms):
        import pont_corpus as PC, warnings; warnings.filterwarnings('ignore'); lire=PC.lecteur()
        for n in noms: np.save(os.path.join(trav,n+'.npy'), lire(open(os.path.join(ICI,'textes29',n+'.txt'),encoding='utf-8').read().strip()))
    for t in S.TEXTES: Eb[S.COURT[t]]=np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True)['E'].astype(float)
    for n in noms: Eb[n]=np.load(os.path.join(trav,n+'.npy')).astype(float)
    TOUS=list(Eb); HAB=('A','B','C','D','E'); fam={'A':'A','B':'A','C':'A','D':'D','Dp':'D','H':'H','E':'E'}; fam.update({n:n[0] for n in noms})
    C=np.load(os.path.join(corpus,'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+S.SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>S.SAUTE+2]; Z={t:z(Eb[t]) for t in TOUS}
    def echelle(br):
        P5=np.concatenate([br[t] for t in HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf); return {t:(br[t]-mu)/sd*ECH for t in TOUS}
    def rarefier(I,k):
        out=np.zeros_like(I); i=np.argsort(-I,axis=1)[:,:k]; np.put_along_axis(out,i,np.take_along_axis(I,i,1),1); return out
    ent={}
    D=np.random.default_rng(0).normal(0.0,1.0/np.sqrt(Zc.shape[1]),(Zc.shape[1],N)); Ih={t:(Z[t]@D-H['mu_P'])/H['sd_P']*ECH for t in TOUS}
    sc={t:O.scene(Ih[t][None],5.0,12)[0]+Ih[t].mean(0)[None,:] for t in TOUS}
    ent["repere : hasard + scene"]=sc; ent["rival : scene rare (hasard)"]={t:rarefier(sc[t],K) for t in TOUS}
    Xl=np.concatenate([RS.lisser(Zc[a:b],TAU_MOTS) for a,b in seg]); ml=Xl.mean(0); sl=Xl.std(0)+1e-9; Xn=(Xl-ml)/sl; Zl={t:(RS.lisser(Z[t],TAU_MOTS)-ml)/sl for t in TOUS}
    Vt=np.linalg.svd(Xn-Xn.mean(0),full_matrices=False)[2][:N]; e=echelle({t:(Zl[t]-Xn.mean(0))@Vt.T for t in TOUS}); ent["rival : acp de la scene, rare"]={t:rarefier(e[t],K) for t in TOUS}
    from sklearn.cluster import KMeans
    km=KMeans(n_clusters=N,n_init=3,random_state=2026).fit(Xn[::3])
    def kact(Y):
        d=np.sqrt(((Y[:,None,:]-km.cluster_centers_[None,:,:])**2).sum(2)); return rarefier(np.maximum(d.mean(1,keepdims=True)-d,0.0),K)
    ent["rival : k-moyennes sur la scene"]=echelle({t:kact(Zl[t]) for t in TOUS})
    perm=np.random.default_rng(2026).permutation(N)
    for gr in (2026,1,2,3):
        enc,ev,morts,expl=R.autoencodeur(Xn,K,graine=gr); ent[f"rares sur la scene, graine {gr}"]=echelle({t:enc(Zl[t])[:,perm] for t in TOUS})
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    par=[('A','B'),('D','Dp')]+[(s+'_base',s+'_para') for s in 'JKLM']; neg=[('A','C')]+[(s+'_base',s+'_neg') for s in 'JKLM']; pn=[('B','C')]+[(s+'_para',s+'_neg') for s in 'JKLM']
    autres=[(a,b) for a,b in itertools.combinations([t for t in TOUS if t!='E'],2) if fam[a]!=fam[b]]
    print(f"LE TEST DU SUJET · {len(TOUS)} textes ({len(noms)} neufs) · paires : {len(par)} paraphrases, {len(neg)} negations, {len(pn)} paraphrase contre negation, {len(autres)} sujets sans rapport")
    print("\nVOIX DESIGNEES sur les douze textes neufs : par pas · longtemps (au moins 13,9 u.t.) · revenues")
    Rr={}
    for b in ent:
        for t in TOUS: Rr[(b,t)]=RS.porte_lue(ent[b][t])
        g=lambda k_: f"{min(Rr[(b,t)][k_] for t in noms):.3g} a {max(Rr[(b,t)][k_] for t in noms):.3g}"
        print(f"  {b:32s} : {g('par_pas')} · {g('longues')} · {g('revenues')}")
    print("\nCE QUE DEUX TEXTES PARTAGENT (correlation du temps de designation sur les cent voix) : moyenne (de la plus basse a la plus haute)")
    print("  pont                             | paraphrases NEUVES (4)      | negations NEUVES (4)        | paraphrase contre negation (4 neuves) | sujets sans rapport         | separation : part des paires (meme sujet, autre sujet) bien rangees")
    def st(b,ps): v=np.array([cor(Rr[(b,x)]['temps'],Rr[(b,y)]['temps']) for x,y in ps]); return v
    for b in ent:
        vp=st(b,par[2:]); vn=st(b,neg[1:]); vq=st(b,pn[1:]); va=st(b,autres); vm=np.r_[st(b,par),st(b,neg)]; auc=float(np.mean(vm[:,None]>va[None,:]))
        f=lambda v: f"{np.nanmean(v):+.2f} ({np.nanmin(v):+.2f} a {np.nanmax(v):+.2f})"
        print(f"  {b:32s} | {f(vp):27s} | {f(vn):27s} | {f(vq):37s} | {f(va):27s} | {100*auc:5.1f} %")
    # --- les paires « sans rapport », par sorte : qu'est-ce qui se partage quand le sujet differe ?
    sorte=lambda t: ('ancien' if t in fam and t in ('A','B','C','D','Dp','H') else t.split('_')[1])
    cats=[('anciens entre eux',lambda x,y: sorte(x)=='ancien' and sorte(y)=='ancien'),('ancien et neuf',lambda x,y: (sorte(x)=='ancien')!=(sorte(y)=='ancien')),
          ('originaux neufs entre eux',lambda x,y: sorte(x)==sorte(y)=='base'),('paraphrases neuves entre elles',lambda x,y: sorte(x)==sorte(y)=='para'),('NEGATIONS neuves entre elles',lambda x,y: sorte(x)==sorte(y)=='neg'),
          ('original et paraphrase, autre sujet',lambda x,y: {sorte(x),sorte(y)}=={'base','para'}),('original et negation, autre sujet',lambda x,y: {sorte(x),sorte(y)}=={'base','neg'}),('paraphrase et negation, autre sujet',lambda x,y: {sorte(x),sorte(y)}=={'para','neg'})]
    print("\nLES SUJETS SANS RAPPORT, PAR SORTE DE PAIRE : correlation moyenne (nombre de paires)")
    print("  pont                             | " + " | ".join(f"{n:>34s}" for n,_ in cats))
    for b in ent:
        cells=[]
        for n,f in cats:
            ps=[(x,y) for x,y in autres if f(x,y)]; v=st(b,ps); cells.append("%34s"%("%+.2f (%d)"%(np.nanmean(v),len(ps))))
        print(f"  {b:32s} | " + " | ".join(cells))
    print("\nDETAIL pour « rares sur la scene, graine 2026 » : chaque sujet neuf · base-paraphrase · base-negation · paraphrase-negation | voix designees longtemps : base, paraphrase, negation")
    b="rares sur la scene, graine 2026"
    for s in 'JKLM':
        x,y,w=s+'_base',s+'_para',s+'_neg'; c=lambda u,v: cor(Rr[(b,u)]['temps'],Rr[(b,v)]['temps'])
        print(f"  {s} : {c(x,y):+.2f} · {c(x,w):+.2f} · {c(y,w):+.2f} | {Rr[(b,x)]['longues']}, {Rr[(b,y)]['longues']}, {Rr[(b,w)]['longues']}")
    print("  anciens : A-B %+.2f · D-Dp %+.2f · A-C %+.2f · A-E %+.2f"%tuple(cor(Rr[(b,u)]['temps'],Rr[(b,v)]['temps']) for u,v in (('A','B'),('D','Dp'),('A','C'),('A','E'))))
    np.savez_compressed(os.path.join(trav,'designation.npz'), noms=np.array(TOUS), **{f"g{gr}":np.array([Rr[(f'rares sur la scene, graine {gr}',t)]['temps'] for t in TOUS]) for gr in (2026,1,2,3)})
