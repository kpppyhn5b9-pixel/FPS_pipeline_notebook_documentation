"""(31/12/2026) CHAQUE TRAIT EST UN PETIT LIEU. Variante ajoutee apres la lecture de pont_range.py, notee comme telle. HORS MOTEUR (puis ecoutes).
Ce que pont_range.py a dit : ranger les traits ne fait pas de lieux, parce que les traits rares ne s'allument presque pas ensemble ; « aller
ensemble », pour eux, c'est appartenir au meme texte a des moments differents, et le geste de la FPS ne tient que ce qui est allume en meme temps.
La variante : moins de traits, et chacun pose sur plusieurs voix VOISINES qui recoivent la meme chose (un petit foyer). C'est la decision
d'Andrea du 20/11 (« des directions voisines pour des strates voisines, pour que les lieux d'un texte soient des regions ») appliquee aux traits.
Ici : 25 traits appris sur la scene du corpus (meme autoencodeur top-K que pont_rare_scene.py), K = 2 actifs par mot, chacun pose sur 4 voix
voisines avec un profil doux (0,7 · 1 · 1 · 0,7) ; les 25 lieux sont ranges au hasard le long du choeur. L'habitude et l'echelle ne changent pas.
Reperes : « rares sur la scene » (100 traits, une voix chacun, 29/12) et hasard + scene.
Pari ecrit avant (message a Andrea, 31/12, 20 h 55) : des ilots de quatre voix environ, lisibles la plupart du temps ; son geste rassemble,
surtout vers ses voix lentes ; le sujet est encore suivi, moins finement.
usage : python pont_lieux.py <dossier du corpus> <dossier de travail> [<dossier ou exporter les entrees>]"""
import sys, os, glob, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S, pont_rare as R, pont_rare_scene as RS, pont_range as PR
N=S.N; ECH=S.ECH; TAU_MOTS=4.0; ICI=os.path.dirname(os.path.abspath(__file__)); NT=25; KT=2; LARG=4; PROFIL=np.array([0.7,1.0,1.0,0.7])

if __name__=='__main__':
    corpus,trav=sys.argv[1],sys.argv[2]
    fich={os.path.basename(f)[:-4]:f for f in glob.glob(os.path.join(ICI,'textes29','*.txt'))+glob.glob(os.path.join(ICI,'textes29','andrea','*.txt'))}
    Eb={S.COURT[t]:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True)['E'].astype(float) for t in S.TEXTES}; Eb.update({n:np.load(os.path.join(trav,n+'.npy')).astype(float) for n in fich})
    TOUS=list(Eb); HAB=('A','B','C','D','E'); C=np.load(os.path.join(corpus,'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+S.SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>S.SAUTE+2]; Z={t:z(Eb[t]) for t in TOUS}
    Xl=np.concatenate([RS.lisser(Zc[a:b],TAU_MOTS) for a,b in seg]); ml=Xl.mean(0); sl=Xl.std(0)+1e-9; Xn=(Xl-ml)/sl; Zl={t:(RS.lisser(Z[t],TAU_MOTS)-ml)/sl for t in TOUS}
    def echelle(br):
        P5=np.concatenate([br[t] for t in HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf); return {t:(br[t]-mu)/sd*ECH for t in TOUS}
    def poser(e, graine=2026):
        ordre=np.random.default_rng(graine).permutation(NT); out={}
        for t in TOUS:
            I=np.zeros((len(e[t]),N))
            for j in range(NT): I[:,LARG*j:LARG*j+LARG]=e[t][:,ordre[j]][:,None]*PROFIL[None,:]
            out[t]=I
        return out
    ent={}; D=np.random.default_rng(0).normal(0.0,1.0/np.sqrt(Zc.shape[1]),(Zc.shape[1],N)); Ih={t:(Z[t]@D-H['mu_P'])/H['sd_P']*ECH for t in TOUS}
    ent["repere : hasard + scene"]={t:O.scene(Ih[t][None],5.0,12)[0]+Ih[t].mean(0)[None,:] for t in TOUS}
    enc,_,_,_=R.autoencodeur(Xn,5,graine=2026); ent["repere : 100 traits, une voix chacun"]=echelle({t:enc(Zl[t])[:,np.random.default_rng(2026).permutation(N)] for t in TOUS})
    infos={}
    for gr in (2026,1,2,3):
        enc,ev,morts,expl=R.autoencodeur(Xn,KT,graine=gr,n=NT); ent[f"25 traits x 4 voix, graine {gr}"]=poser(echelle({t:enc(Zl[t]) for t in TOUS})); infos[gr]=(ev,morts)
    print(f"25 traits, K = {KT} : variance expliquee sur le corpus " + ", ".join(f"{infos[g][0]:.2f}" for g in infos) + " · traits jamais actifs " + ", ".join(str(infos[g][1]) for g in infos))
    anciens=('A','B','D','Dp'); neufs=[t for t in TOUS if '_' in t]; Rr={}
    print("\nSUR LES TEXTES (jamais vus), anciens (A, B, D, Dp) | neufs : a chaque mot, voix allumees · voix par groupe de voisines || la porte rejouee : voix designees par pas · longtemps · revenues")
    for b in ent:
        g={t:PR.groupes(ent[b][t]) for t in TOUS}
        for t in TOUS: Rr[(b,t)]=RS.porte_lue(ent[b][t])
        f=lambda ts,fn: f"{min(fn(t) for t in ts):.3g} a {max(fn(t) for t in ts):.3g}"
        print(f"  {b:36s} | {f(anciens,lambda t:g[t][0])} · {f(anciens,lambda t:g[t][1])} || {f(anciens,lambda t:Rr[(b,t)]['par_pas'])} · {f(anciens,lambda t:Rr[(b,t)]['longues'])} · {f(anciens,lambda t:Rr[(b,t)]['revenues'])} | neufs : {f(neufs,lambda t:g[t][1])} || {f(neufs,lambda t:Rr[(b,t)]['par_pas'])} · {f(neufs,lambda t:Rr[(b,t)]['longues'])} · {f(neufs,lambda t:Rr[(b,t)]['revenues'])}")
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    fam={'A':'A','B':'A','C':'A','D':'D','Dp':'D','H':'H','E':'E'}; fam.update({n:n[0] for n in fich}); main=lambda t: ('andrea' if t.endswith('andrea') else ('ancien' if '_' not in t else 'claude'))
    par=[('A','B'),('D','Dp')]+[(s+'_base',s+'_para') for s in 'JKLM']+[('J_base','J_para_andrea')]; neg=[(s+'_base',s+'_neg') for s in 'JKLM']
    autres=[(a,b) for a,b in itertools.combinations([t for t in TOUS if t!='E'],2) if fam[a]!=fam[b]]; anc=[(a,b) for a,b in autres if main(a)==main(b)=='ancien']; negneg=[(a,b) for a,b in autres if a.endswith('_neg') and b.endswith('_neg')]
    print("\nCE QUE DEUX TEXTES PARTAGENT (correlation du temps de designation sur les cent voix)")
    print("  pont                                 | paraphrases (7 : moyenne, de... a) | original et negation (4) | contraire d'Andrea et original | sujets sans rapport : tous (moyenne) · anciens entre eux · deux negations | paires bien rangees")
    st=lambda b,ps: np.array([cor(Rr[(b,x)]['temps'],Rr[(b,y)]['temps']) for x,y in ps])
    for b in ent:
        vp=st(b,par); va=st(b,autres); print(f"  {b:36s} | {np.nanmean(vp):+.2f} ({np.nanmin(vp):+.2f} a {np.nanmax(vp):+.2f})        | {np.nanmean(st(b,neg)):+.2f}                    | {st(b,[('J_base','J_contraire_andrea')])[0]:+.2f}                          | {np.nanmean(va):+.2f} · {np.nanmean(st(b,anc)):+.2f} · {np.nanmean(st(b,negneg)):+.2f}                                  | {100*float(np.mean(vp[:,None]>va[None,:])):.0f} %")
    if len(sys.argv)>3:
        os.makedirs(sys.argv[3],exist_ok=True)
        for t in TOUS: np.save(os.path.join(sys.argv[3],t+'_rares_lieux.npy'),ent["25 traits x 4 voix, graine 2026"][t])
        np.save(os.path.join(sys.argv[3],'ordre_lieux.npy'),np.random.default_rng(2026).permutation(NT)); print('\nentrees exportees dans',sys.argv[3])
