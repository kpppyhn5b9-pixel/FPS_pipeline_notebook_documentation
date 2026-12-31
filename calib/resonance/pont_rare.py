"""(29/12/2026) SONDE « LA RARETE DANS LE PONT », HORS MOTEUR. Rien n'est branche, rien n'est decide.
D'ou ca vient : la sonde du 28/12 (pont_scene.py) : des directions qui durent existent, mais « tout revient » n'est pas defait. Lecture proposee :
il manque la rarete. Une direction recoit un peu de chaque mot, donc revient toujours ; une « chose » est la ou n'est pas la.
Trois pieces dans « comment l'entree arrive » (28/12) : ce que chaque voix ecoute (ici), combien de temps ca reste (la scene), quelle voix recoit
quoi. Ici UNE SEULE chose change, la premiere. L'habitude commune, l'echelle (0,25) et la mise a l'echelle par voix restent celles du banc.
Les ponts :
  hasard       : les directions d'aujourd'hui. TEMOIN (exact contre les ecoutes enregistrees, verifie par pont_scene.py).
  hasard rare  : RIVAL SIMPLE. Le pont d'aujourd'hui ou l'on ne garde, a chaque mot, que les K voix les plus fortes. La rarete sans rien apprendre.
  independants : traits independants (ICA lineaire, 100 composantes) appris sur le corpus : des directions, mais choisies pour etre peu melangees.
  rares        : cent traits appris sur le corpus pour que K seulement soient actifs a chaque mot (petit autoencodeur parcimonieux « top-K »,
                 REFERENCES_litterature.md n° 10 et 11). K = 5 ; K = 10 en controle.
Les traits sont appris sur le corpus a part (pont_corpus.py : 200 passages de la prose des notes), jamais sur les textes temoins, et ranges au
hasard le long du choeur. Puis la porte est rejouee sans moteur (ordre_porte.py) sur les sept textes temoins, mot a mot, et avec la scene tau 5
dont la moyenne est rendue (scene_moyenne.py).
Criteres ecrits avant de lire (message a Andrea, 29/12, 19 h 50) : 1. « tout revient » se defait : moins de 50 voix designees par texte, au lieu de
80 a 95 ; 2. des choses restent d'elles-memes, mot a mot ; 3. ce que deux textes partagent suit toujours le sujet.
Pari : 1 tenu, et le rival simple presque aussi bien ; 2 a moitie (beaucoup de traits suivront la forme des mots) ; 3 tenu par les traits appris,
moins bien par le rival ; risque : des traits muets sur des recits.
usage : python pont_rare.py <dossier du corpus (corpus.npz)>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S
N=S.N; ECH=S.ECH; SAUTE=S.SAUTE; TEXTES=S.TEXTES; COURT=S.COURT; HAB=('A_base','B_paraphrase','C_retournement','D_autre','E_melange')

def autoencodeur(X, k, graine=2026, epoques=40, lot=1024, n=None):
    """Petit autoencodeur parcimonieux « top-k » : 100 traits (ou `n`, ajoute le 31/12), k actifs par mot. Rend (encoder, part de variance expliquee sur X, traits jamais actifs)."""
    import torch
    N=n or globals()['N']
    torch.manual_seed(graine); torch.set_num_threads(2); Xt=torch.tensor(X,dtype=torch.float32); d=X.shape[1]
    Wd=torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(N,d),dim=1)); We=torch.nn.Parameter(Wd.detach().clone().T.contiguous()); be=torch.nn.Parameter(torch.zeros(N)); bd=torch.nn.Parameter(Xt.mean(0).clone())
    opt=torch.optim.Adam([Wd,We,be,bd],lr=1e-3); g=torch.Generator().manual_seed(graine)
    def enc(x):
        a=torch.relu((x-bd)@We+be); v,i=torch.topk(a,k,dim=1); return torch.zeros_like(a).scatter_(1,i,v)
    for ep in range(epoques):
        perm=torch.randperm(len(Xt),generator=g)
        for j in range(0,len(Xt),lot):
            x=Xt[perm[j:j+lot]]; a=enc(x); r=a@Wd+bd; loss=((r-x)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): Wd.data=torch.nn.functional.normalize(Wd.data,dim=1)
    with torch.no_grad():
        a=enc(Xt); r=a@Wd+bd; ev=1.0-float(((r-Xt)**2).sum()/((Xt-Xt.mean(0))**2).sum()); morts=int((a.sum(0)==0).sum())
    def encoder(Y):
        with torch.no_grad(): return enc(torch.tensor(Y,dtype=torch.float32)).numpy().astype(float)
    def expliquee(Y):
        with torch.no_grad():
            Yt=torch.tensor(Y,dtype=torch.float32); r=enc(Yt)@Wd+bd; return 1.0-float(((r-Yt)**2).sum()/((Yt-Yt.mean(0))**2).sum())
    return encoder, ev, morts, expliquee

def lire_porte(I, tau, rendre=True):
    L=len(I); n=int(round((O.T0+L*12*O.DT+50.0)/O.DT)); X=O.scene(I[None],tau,12)
    if tau is not None and rendre: X=X+I.mean(0)[None,None,:]
    c,idx=O.porte(X,12,n); te=(idx>=0)&(idx<L); c=c[0][te]; temps=c.sum(0)*O.DT; nb=np.array([int((np.diff(np.r_[0,c[:,v].astype(int),0])==1).sum()) for v in range(N)])
    return dict(par_pas=float(c.sum(1).mean()), designees=int((temps>0).sum()), longues=int((temps>=O.T_GARDE).sum()), revenues=int((nb>=2).sum()), temps=temps)

if __name__=='__main__':
    C=np.load(os.path.join(sys.argv[1],'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>SAUTE+2]; X=np.concatenate([Zc[a:b] for a,b in seg]); mc=X.mean(0); sc=X.std(0)+1e-9; Xn=(X-mc)/sc
    T={t:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True) for t in TEXTES}; Z={t:z(T[t]['E']) for t in TEXTES}; Zn={t:(Z[t]-mc)/sc for t in TEXTES}
    perm=np.random.default_rng(2026).permutation(N); brut={}
    D=np.random.default_rng(0).normal(0.0,1.0/np.sqrt(Zc.shape[1]),(Zc.shape[1],N)); brut['hasard']={t:Z[t]@D for t in TEXTES}
    from sklearn.decomposition import FastICA
    ica=FastICA(n_components=N,whiten='unit-variance',random_state=2026,max_iter=1000,tol=1e-4); Sc=ica.fit_transform(Xn); sk=np.sign(((Sc-Sc.mean(0))**3).mean(0)); sk[sk==0]=1.0
    brut['independants']={t:(ica.transform(Zn[t])*sk)[:,perm] for t in TEXTES}
    infos={}
    for nom,k in (('rares',5),('rares, K = 10',10)):
        enc,ev,morts,expl=autoencodeur(Xn,k); brut[nom]={t:enc(Zn[t])[:,perm] for t in TEXTES}; infos[nom]=(ev,morts,np.mean([expl(Zn[t]) for t in TEXTES[:5]+TEXTES[6:]]))
    pont={}
    for b in brut:
        P5=np.concatenate([brut[b][t] for t in HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf); pont[b]={t:(brut[b][t]-mu)/sd*ECH for t in TEXTES}
    def rarefier(I,k):
        out=np.zeros_like(I); i=np.argsort(-I,axis=1)[:,:k]; np.put_along_axis(out,i,np.take_along_axis(I,i,1),1); return out
    pont['hasard rare']={t:rarefier(pont['hasard'][t],5) for t in TEXTES}
    ORDRE=('hasard','hasard rare','independants','rares','rares, K = 10')
    print(f"CORPUS : {len(X)} mots d'apprentissage ({len(seg)} passages) · autoencodeurs : " + " · ".join(f"{n} : variance expliquee {infos[n][0]:.2f} sur le corpus, {infos[n][2]:.2f} sur les textes temoins en ordre, traits jamais actifs sur le corpus {infos[n][1]}" for n in infos))
    print("\nCE QUE CHAQUE VOIX RECOIT sur les textes temoins (jamais vus)")
    print("  pont           | voix au-dessus du seuil de la porte a chaque mot (moyenne) | voix muettes sur les sept textes (jamais au-dessus du seuil) | persistance d'un mot au suivant (moyenne des voix non muettes, texte A)")
    for b in ORDRE:
        haut={t:(pont[b][t]-np.median(pont[b][t],axis=1,keepdims=True))>0.25 for t in TEXTES}; muettes=int((sum(haut[t].sum(0) for t in TEXTES)==0).sum())
        p=S.persist(pont[b]['A_base']); viv=pont[b]['A_base'].std(0)>0
        print(f"  {b:14s} | " + " ".join(f"{COURT[t]} {haut[t].sum(1).mean():4.1f}" for t in TEXTES) + f" | {muettes:3d} | {p[viv].mean():+.2f} (sur {int(viv.sum())} voix)")
    R={}
    for tau in (None,5.0):
        print(f"\nLA PORTE REJOUEE, {'MOT A MOT (aucune scene ajoutee)' if tau is None else 'avec la scene tau 5, moyenne rendue'} : voix designees par pas · designees au moins une fois · au moins {O.T_GARDE:.1f} u.t. · revenues (2 sejours ou plus)")
        print("  pont           | " + " | ".join(f"{COURT[t]:>19s}" for t in TEXTES))
        for b in ORDRE:
            for t in TEXTES: R[(b,tau,t)]=lire_porte(pont[b][t],tau)
            print(f"  {b:14s} | " + " | ".join("%4.1f · %3d · %3d · %3d"%(R[(b,tau,t)]['par_pas'],R[(b,tau,t)]['designees'],R[(b,tau,t)]['longues'],R[(b,tau,t)]['revenues']) for t in TEXTES))
    paires=(('A_base','B_paraphrase','A et sa paraphrase B'),('D_autre','Dp_paraphrase_D','D et sa paraphrase Dp'),('A_base','C_retournement','A et C (sens retourne)'),('A_base','E_melange','A et E (melange)'),
            ('A_base','D_autre','A et D (autre sujet)'),('A_base','H_theoreme','A et H (autre sujet)'),('D_autre','H_theoreme','D et H (autre sujet)'),('B_paraphrase','Dp_paraphrase_D','B et Dp (autres sujets)'))
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    print("\nCE QUE DEUX TEXTES PARTAGENT : correlation, sur les cent voix, du temps total de designation")
    print("  paire                      | " + " | ".join(f"{b+(' m.a.m.' if tau is None else ' tau 5'):>21s}" for b in ORDRE for tau in (None,5.0)))
    for a,b2,nom in paires:
        print(f"  {nom:26s} | " + " | ".join("%21s"%("%+.2f"%cor(R[(b,tau,a)]['temps'],R[(b,tau,b2)]['temps'])) for b in ORDRE for tau in (None,5.0)))
    print("\nUN COUP D'OEIL : pour le pont « rares », les trois voix designees le plus longtemps mot a mot dans A et dans D, et les mots ou leur trait est actif")
    for t in ('A_base','D_autre'):
        mots=[str(m) for m in T[t]['mots']]; tp=R[('rares',None,t)]['temps']
        for v in np.argsort(-tp)[:3]:
            act=np.nonzero(brut['rares'][t][:,v]>0)[0]; print(f"  {COURT[t]} · voix {int(v):2d} · designee {tp[v]:5.1f} u.t. · trait actif sur {len(act)} mots : " + ' '.join(mots[i].strip() or '_' for i in act[:40]))
