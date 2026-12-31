"""(31/12/2026) CONSOLIDER « CHAQUE TRAIT EST UN PETIT LIEU » (pont_lieux.py) : preparer, HORS MOTEUR, les entrees des ecoutes de consolidation.
Le moteur et le banc ne sont pas touches ; rien n'est ecrit dans le depot (les entrees vont dans un dossier de travail).
Quatre ponts, tous faits de 25 lieux de 4 voix voisines (profil 0,7 · 1 · 1 · 0,7), ranges dans le meme ordre le long du choeur, lus sur la scene
(activations lissees sur 4 mots), meme habitude, meme echelle. Ils ne different que par ce qui remplit les lieux :
  rares_lieux         : 25 traits APPRIS, 2 actifs par mot, graine d'apprentissage 2026   (les entrees du 31/12, refaites ici : TEMOIN, ecart attendu 0)
  lieux_g1            : les memes, appris avec une autre graine (1)
  lieux_hasard        : TEMOIN « des lieux sans rarete » : 25 directions AU HASARD, toutes passent
  lieux_hasard_rare   : TEMOIN « la rarete sans apprentissage » : les memes 25 directions au hasard, seules les 2 plus fortes passent a chaque mot
                        (l'encodeur de l'autoencodeur, avec des poids tires au hasard au lieu d'etre appris)
Paris ecrits avant (message a Andrea, 31/12, 20 h 55 environ) : avec d'autres traits appris, le meme tableau ; avec des lieux sans rarete, elle
tient pareil mais garde beaucoup et suit mal le sujet ; avec la rarete sans apprentissage, elle garde peu mais le sujet est moins bien suivi.
usage : python lieux_consolide.py <dossier du corpus> <dossier des activations des textes neufs> <dossier des entrees du 31/12> <dossier de sortie>"""
import sys, os, glob, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S, pont_rare as R, pont_rare_scene as RS, pont_range as PR, pont_lieux as PL
N=S.N; ECH=S.ECH; NT=PL.NT; KT=PL.KT; LARG=PL.LARG; PROFIL=PL.PROFIL; ICI=os.path.dirname(os.path.abspath(__file__))

if __name__=='__main__':
    corpus,trav,e31,sortie=sys.argv[1:5]; os.makedirs(sortie,exist_ok=True)
    fich={os.path.basename(f)[:-4]:f for f in glob.glob(os.path.join(ICI,'textes29','*.txt'))+glob.glob(os.path.join(ICI,'textes29','andrea','*.txt'))}
    Eb={S.COURT[t]:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True)['E'].astype(float) for t in S.TEXTES}; Eb.update({n:np.load(os.path.join(trav,n+'.npy')).astype(float) for n in fich})
    TOUS=list(Eb); HAB=('A','B','C','D','E'); C=np.load(os.path.join(corpus,'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+S.SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>S.SAUTE+2]; Z={t:z(Eb[t]) for t in TOUS}
    Xl=np.concatenate([RS.lisser(Zc[a:b],PL.TAU_MOTS) for a,b in seg]); ml=Xl.mean(0); sl=Xl.std(0)+1e-9; Xn=(Xl-ml)/sl; Zl={t:(RS.lisser(Z[t],PL.TAU_MOTS)-ml)/sl for t in TOUS}
    def echelle(br):
        P5=np.concatenate([br[t] for t in HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf); return {t:(br[t]-mu)/sd*ECH for t in TOUS}
    ordre=np.random.default_rng(2026).permutation(NT)
    def poser(e):
        out={}
        for t in TOUS:
            I=np.zeros((len(e[t]),N))
            for j in range(NT): I[:,LARG*j:LARG*j+LARG]=e[t][:,ordre[j]][:,None]*PROFIL[None,:]
            out[t]=I
        return out
    ent={}
    enc,_,_,_=R.autoencodeur(Xn,KT,graine=2026,n=NT); ent['rares_lieux']=poser(echelle({t:enc(Zl[t]) for t in TOUS}))
    enc,ev1,m1,_=R.autoencodeur(Xn,KT,graine=1,n=NT); ent['lieux_g1']=poser(echelle({t:enc(Zl[t]) for t in TOUS}))
    W=np.random.default_rng(31).normal(0.0,1.0/np.sqrt(Xn.shape[1]),(Xn.shape[1],NT))
    def rare(X):
        a=np.maximum(X@W,0.0); out=np.zeros_like(a); i=np.argsort(-a,axis=1)[:,:KT]; np.put_along_axis(out,i,np.take_along_axis(a,i,1),1); return out
    ent['lieux_hasard']=poser(echelle({t:Zl[t]@W for t in TOUS})); ent['lieux_hasard_rare']=poser(echelle({t:rare(Zl[t]) for t in TOUS}))
    print("TEMOIN : les entrees du 31/12 (25 traits appris, graine 2026) refaites ici contre celles exportees par pont_lieux.py (ecart max)")
    print("  " + " · ".join(f"{t} {np.abs(ent['rares_lieux'][t]-np.load(os.path.join(e31,t+'_rares_lieux.npy'))).max():.1e}" for t in ('A','B','D','Dp','J_base','J_para_andrea','K_base')))
    print(f"graine 1 : variance expliquee sur le corpus {ev1:.2f} · traits jamais actifs {m1}")
    NOM={'rares_lieux':'25 traits appris, graine 2026','lieux_g1':'25 traits appris, graine 1','lieux_hasard':'temoin : des lieux sans rarete','lieux_hasard_rare':'temoin : la rarete sans apprentissage'}
    anciens=('A','B','D','Dp'); cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan'); Rr={}
    print("\nHORS MOTEUR, sur A, B, D, Dp : a chaque mot, voix allumees · voix par groupe de voisines || la porte rejouee : voix designees par pas · longtemps · revenues || partage du temps de designation : A-B · D-Dp | A-D · A-Dp · B-D · B-Dp")
    for b in ent:
        g={t:PR.groupes(ent[b][t]) for t in anciens}
        for t in anciens: Rr[(b,t)]=RS.porte_lue(ent[b][t])
        f=lambda fn: f"{min(fn(t) for t in anciens):.3g} a {max(fn(t) for t in anciens):.3g}"; c=lambda x,y: cor(Rr[(b,x)]['temps'],Rr[(b,y)]['temps'])
        print(f"  {NOM[b]:38s} | {f(lambda t:g[t][0])} · {f(lambda t:g[t][1])} || {f(lambda t:Rr[(b,t)]['par_pas'])} · {f(lambda t:Rr[(b,t)]['longues'])} · {f(lambda t:Rr[(b,t)]['revenues'])} || {c('A','B'):+.2f} · {c('D','Dp'):+.2f} | {c('A','D'):+.2f} · {c('A','Dp'):+.2f} · {c('B','D'):+.2f} · {c('B','Dp'):+.2f}")
    print("\nAJOUTE APRES LECTURE des ecoutes : ce qui remplit les lieux dure-t-il ?  d'un mot au suivant, part des cases (mot x voix) qui changent d'etat (allumee ou non, contexte 0,1) · duree moyenne d'un allumage, en mots")
    for b in ent:
        ch=[]; du=[]
        for t in anciens:
            c=np.clip((ent[b][t]-np.median(ent[b][t],axis=1,keepdims=True))/0.5,0.0,1.0)>0.1; ch.append(100.0*np.mean(c[1:]!=c[:-1])); d=[]
            for v in range(N): e=np.diff(np.r_[0,c[:,v].astype(int),0]); d+=list(np.nonzero(e==-1)[0]-np.nonzero(e==1)[0])
            du.append(np.mean(d) if d else np.nan)
        print(f"  {NOM[b]:38s} | {min(ch):.1f} a {max(ch):.1f} % · {np.nanmin(du):.1f} a {np.nanmax(du):.1f} mots")
    for b in ('lieux_g1','lieux_hasard','lieux_hasard_rare'):
        for t in anciens: np.save(os.path.join(sortie,f'{t}_{b}.npy'),ent[b][t])
    print('\nentrees exportees dans',sortie)
