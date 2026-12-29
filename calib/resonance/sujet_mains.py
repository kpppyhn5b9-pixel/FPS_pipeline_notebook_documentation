"""(29/12/2026) UNE AUTRE MAIN : deux textes d'Andrea sur le potager (textes29/andrea/), HORS MOTEUR.
D'ou ca vient : sujet_test.py : ce que sa porte designe suit d'abord la maniere d'un texte, le sujet en plus. Mais les douze textes neufs ont le
meme auteur (Claude), et ses negations sont pleines de « ne... pas ». Andrea ecrit donc, d'apres l'original J_base : une paraphrase a sa maniere,
et un contraire SANS marques de negation. Deux questions : le sujet passe-t-il d'une main a l'autre ? un contraire sans « ne... pas » est-il
entendu comme un contraire ?
Meme chaine que sujet_test.py : repere (hasard + scene tau 5, moyenne rendue) et « rares sur la scene » (quatre graines). Porte rejouee.
Pari ecrit avant (message a Andrea, 29/12, 22 h 15) : sa paraphrase partage nettement avec l'original (au moins +0,5), bien plus qu'avec les
textes d'autres sujets ; son contraire partage a peu pres autant que sa paraphrase ; il ne ressemble pas aux negations de Claude.
usage : python sujet_mains.py <dossier du corpus> <dossier de travail>"""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S, pont_rare as R, pont_rare_scene as RS
N=S.N; ECH=S.ECH; K=5; TAU_MOTS=4.0; ICI=os.path.dirname(os.path.abspath(__file__))
if __name__=='__main__':
    corpus,trav=sys.argv[1],sys.argv[2]; os.makedirs(trav,exist_ok=True)
    fich={os.path.basename(f)[:-4]:f for f in glob.glob(os.path.join(ICI,'textes29','*.txt'))+glob.glob(os.path.join(ICI,'textes29','andrea','*.txt'))}
    if not all(os.path.exists(os.path.join(trav,n+'.npy')) for n in fich):
        import pont_corpus as PC, warnings; warnings.filterwarnings('ignore'); lire=PC.lecteur()
        for n,f in fich.items():
            if not os.path.exists(os.path.join(trav,n+'.npy')): np.save(os.path.join(trav,n+'.npy'), lire(open(f,encoding='utf-8').read().strip()))
    Eb={S.COURT[t]:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True)['E'].astype(float) for t in S.TEXTES}; Eb.update({n:np.load(os.path.join(trav,n+'.npy')).astype(float) for n in fich})
    TOUS=list(Eb); HAB=('A','B','C','D','E'); C=np.load(os.path.join(corpus,'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+S.SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>S.SAUTE+2]; Z={t:z(Eb[t]) for t in TOUS}
    def echelle(br):
        P5=np.concatenate([br[t] for t in HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf); return {t:(br[t]-mu)/sd*ECH for t in TOUS}
    ent={}; D=np.random.default_rng(0).normal(0.0,1.0/np.sqrt(Zc.shape[1]),(Zc.shape[1],N)); Ih={t:(Z[t]@D-H['mu_P'])/H['sd_P']*ECH for t in TOUS}
    ent["repere : hasard + scene"]={t:O.scene(Ih[t][None],5.0,12)[0]+Ih[t].mean(0)[None,:] for t in TOUS}
    Xl=np.concatenate([RS.lisser(Zc[a:b],TAU_MOTS) for a,b in seg]); ml=Xl.mean(0); sl=Xl.std(0)+1e-9; Xn=(Xl-ml)/sl; Zl={t:(RS.lisser(Z[t],TAU_MOTS)-ml)/sl for t in TOUS}; perm=np.random.default_rng(2026).permutation(N)
    for gr in (2026,1,2,3):
        enc,ev,morts,expl=R.autoencodeur(Xn,K,graine=gr); ent[f"rares sur la scene, graine {gr}"]=echelle({t:enc(Zl[t])[:,perm] for t in TOUS})
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan'); P,Cn='J_para_andrea','J_contraire_andrea'
    lignes=(("sa paraphrase et l'original de Claude",[(P,'J_base')]),("son contraire et l'original de Claude",[(Cn,'J_base')]),("sa paraphrase et son contraire",[(P,Cn)]),
            ("sa paraphrase et la paraphrase de Claude",[(P,'J_para')]),("son contraire et la negation de Claude (meme sujet)",[(Cn,'J_neg')]),("sa paraphrase et la negation de Claude (meme sujet)",[(P,'J_neg')]),
            ("reperes : original et paraphrase de Claude",[('J_base','J_para')]),("          original et negation de Claude",[('J_base','J_neg')]),
            ("sa paraphrase et les originaux des autres sujets (3)",[(P,s+'_base') for s in 'KLM']),("sa paraphrase et les paraphrases des autres sujets (3)",[(P,s+'_para') for s in 'KLM']),
            ("son contraire et les originaux des autres sujets (3)",[(Cn,s+'_base') for s in 'KLM']),("son contraire et les NEGATIONS des autres sujets (3)",[(Cn,s+'_neg') for s in 'KLM']),
            ("ses deux textes et les textes anciens d'autres sujets (12)",[(a,b) for a in (P,Cn) for b in ('A','B','C','D','Dp','H')]))
    Rr={(b,t):RS.porte_lue(ent[b][t]) for b in ent for t in TOUS}
    print("UNE AUTRE MAIN : correlation, sur les cent voix, du temps de designation · repere | rares sur la scene : graines 2026, 1, 2, 3 | moyenne des quatre")
    for nom,ps in lignes:
        v=[np.mean([cor(Rr[(b,x)]['temps'],Rr[(b,y)]['temps']) for x,y in ps]) for b in ent]
        print(f"  {nom:58s} : {v[0]:+.2f} | " + " ".join(f"{x:+.2f}" for x in v[1:]) + f" | {np.mean(v[1:]):+.2f}")
    print("\nVOIX DESIGNEES LONGTEMPS : " + " · ".join(f"{t} : " + "/".join(str(Rr[(b,t)]['longues']) for b in ent) for t in (P,Cn,'J_base','J_para','J_neg')) + "   (repere / graines 2026, 1, 2, 3)")
