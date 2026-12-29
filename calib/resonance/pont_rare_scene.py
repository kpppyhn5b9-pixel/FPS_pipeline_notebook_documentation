"""(29/12/2026) SUITE de pont_rare.py, VARIANTE AJOUTEE APRES LECTURE : la rarete posee sur la scene. HORS MOTEUR.
Ce que la premiere lecture a dit : les directions qui durent (28/12) ecoutent tout ; les traits rares (29/12) clignotent. Il faut sans doute les
deux : rare ET qui dure. Deux facons de les reunir :
  scene rare (hasard)   : le pont d'aujourd'hui, la scene tau (moyenne rendue), puis a chaque mot seules les K voix les plus fortes passent.
                          Aucun apprentissage : une competition entre voix, sur ce qui dure.
  rares sur la scene    : les memes traits rares (autoencodeur top-K), mais appris sur les activations du corpus LISSEES sur TAU_MOTS mots,
                          et lus sur le texte lisse de la meme facon. La porte est alors rejouee mot a mot.
Reperes : hasard + scene (le temoin de « tout revient ») et « rares » de pont_rare.py.
Pari ecrit avant (message a Andrea, 29/12, 20 h 05) : peu de voix reviendront, quelques-unes resteront longtemps, et le pont d'aujourd'hui suffira
(pas besoin de traits appris).
usage : python pont_rare_scene.py <dossier du corpus> [<dossier ou exporter les entrees, pour une ecoute dans le moteur>]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S, pont_rare as R
N=S.N; ECH=S.ECH; TEXTES=S.TEXTES; COURT=S.COURT; K=5

def lisser(X, tau_mots):
    a=float(np.exp(-1.0/tau_mots)); acc=np.zeros(X.shape[1]); out=np.zeros_like(X)
    for i in range(len(X)): acc=a*acc+(1.0-a)*X[i]; out[i]=acc
    return out

def porte_lue(X):
    """X : entree deja prete (mots, voix). Porte rejouee mot a mot."""
    L=len(X); n=int(round((O.T0+L*12*O.DT+50.0)/O.DT)); c,idx=O.porte(X[None],12,n); te=(idx>=0)&(idx<L); c=c[0][te]; temps=c.sum(0)*O.DT
    nb=np.array([int((np.diff(np.r_[0,c[:,v].astype(int),0])==1).sum()) for v in range(N)]); sej=[]
    for v in range(N):
        e=np.diff(np.r_[0,c[:,v].astype(int),0]); a=np.nonzero(e==1)[0]; b=np.nonzero(e==-1)[0]; sej+=list((b-a)*O.DT)
    return dict(par_pas=float(c.sum(1).mean()), designees=int((temps>0).sum()), longues=int((temps>=O.T_GARDE).sum()), revenues=int((nb>=2).sum()), temps=temps, sejour=(float(np.median(sej)) if sej else float('nan')))

if __name__=='__main__':
    C=np.load(os.path.join(sys.argv[1],'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    Zc=z(C['E']); seg=[(a+S.SAUTE,b) for a,b in zip(C['bornes'][:-1],C['bornes'][1:]) if b-a>S.SAUTE+2]
    T={t:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True) for t in TEXTES}; Z={t:z(T[t]['E']) for t in TEXTES}
    D=np.random.default_rng(0).normal(0.0,1.0/np.sqrt(Zc.shape[1]),(Zc.shape[1],N)); Ih={t:(Z[t]@D-H['mu_P'])/H['sd_P']*ECH for t in TEXTES}
    def rarefier(I,k):
        out=np.zeros_like(I); i=np.argsort(-I,axis=1)[:,:k]; np.put_along_axis(out,i,np.take_along_axis(I,i,1),1); return out
    ent={}
    for tau in (5.0,10.0):
        sc={t:O.scene(Ih[t][None],tau,12)[0]+Ih[t].mean(0)[None,:] for t in TEXTES}
        ent[f'hasard + scene tau {tau:.0f}']=sc; ent[f'scene rare (hasard), tau {tau:.0f}']={t:rarefier(sc[t],K) for t in TEXTES}
    perm=np.random.default_rng(2026).permutation(N); TAU_MOTS=4.0
    Xl=np.concatenate([lisser(Zc[a:b],TAU_MOTS) for a,b in seg]); ml=Xl.mean(0); sl=Xl.std(0)+1e-9; enc,ev,morts,expl=R.autoencodeur((Xl-ml)/sl,K)
    Zl={t:(lisser(Z[t],TAU_MOTS)-ml)/sl for t in TEXTES}; br={t:enc(Zl[t])[:,perm] for t in TEXTES}; P5=np.concatenate([br[t] for t in R.HAB]); mu=P5.mean(0); sd=P5.std(0); sd=np.where(sd>1e-12,sd,np.inf)
    ent['rares sur la scene']={t:(br[t]-mu)/sd*ECH for t in TEXTES}
    if len(sys.argv)>2:                                  # export des entrees pour une ecoute dans le moteur (ecoute_lect.py, ENTREE=...) ; rien n'est ecrit dans le depot
        os.makedirs(sys.argv[2],exist_ok=True)
        for t in TEXTES:
            np.save(os.path.join(sys.argv[2],COURT[t]+'_rares_scene.npy'),ent['rares sur la scene'][t]); np.save(os.path.join(sys.argv[2],COURT[t]+'_hasard_scene5.npy'),ent['hasard + scene tau 5'][t])
        print('entrees exportees dans',sys.argv[2]); sys.exit(0)
    print(f"rares sur la scene : variance expliquee {ev:.2f} sur le corpus lisse, {np.mean([expl(Zl[t]) for t in TEXTES[:5]+TEXTES[6:]]):.2f} sur les textes temoins en ordre lisses · traits jamais actifs sur le corpus : {morts}")
    Rr={}
    print(f"\nLA PORTE REJOUEE mot a mot sur chaque entree : voix designees par pas · designees au moins une fois · au moins {O.T_GARDE:.1f} u.t. · revenues · sejour median (u.t.)")
    print("  entree                          | " + " | ".join(f"{COURT[t]:>26s}" for t in TEXTES))
    for b in ent:
        for t in TEXTES: Rr[(b,t)]=porte_lue(ent[b][t])
        print(f"  {b:31s} | " + " | ".join("%4.1f · %3d · %3d · %3d · %4.1f"%(Rr[(b,t)]['par_pas'],Rr[(b,t)]['designees'],Rr[(b,t)]['longues'],Rr[(b,t)]['revenues'],Rr[(b,t)]['sejour']) for t in TEXTES))
    paires=(('A_base','B_paraphrase','A et sa paraphrase B'),('D_autre','Dp_paraphrase_D','D et sa paraphrase Dp'),('A_base','C_retournement','A et C (sens retourne)'),('A_base','E_melange','A et E (melange)'),
            ('A_base','D_autre','A et D (autre sujet)'),('A_base','H_theoreme','A et H (autre sujet)'),('D_autre','H_theoreme','D et H (autre sujet)'),('B_paraphrase','Dp_paraphrase_D','B et Dp (autres sujets)'))
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    print("\nCE QUE DEUX TEXTES PARTAGENT : correlation, sur les cent voix, du temps total de designation · et, entre parentheses, voix designees longtemps dans les deux (attendues au hasard)")
    print("  paire                      | " + " | ".join(f"{b:>33s}" for b in ent))
    for a,b2,nom in paires:
        cells=[]
        for b in ent:
            x=Rr[(b,a)]['temps']; y=Rr[(b,b2)]['temps']; la=x>=O.T_GARDE; lb=y>=O.T_GARDE; cells.append("%33s"%("%+.2f (%d ; %.1f)"%(cor(x,y),int((la&lb).sum()),la.sum()*lb.sum()/N)))
        print(f"  {nom:26s} | " + " | ".join(cells))
    print("\nVOIX DESIGNEES LONGTEMPS DANS A, D ET H A LA FOIS (trois sujets sans rapport) · ce que le hasard donnerait")
    for b in ent:
        L3=[Rr[(b,t)]['temps']>=O.T_GARDE for t in ('A_base','D_autre','H_theoreme')]; print(f"  {b:31s} : {int((L3[0]&L3[1]&L3[2]).sum()):3d} · {L3[0].sum()*L3[1].sum()*L3[2].sum()/N**2:5.1f}")
    # --- stabilite : le meme apprentissage avec d'autres graines, et avec K = 10
    print("\nSTABILITE de « rares sur la scene » : d'autres graines d'apprentissage, et K = 10 · sur les six textes en ordre : voix designees par pas · au moins une fois · longtemps · revenues | partage : paraphrases (A-B, D-Dp) · sujets sans rapport (4 paires) · A-E")
    for nom,kk,gr in (('K = 5, graine 2026',5,2026),('K = 5, graine 1',5,1),('K = 5, graine 2',5,2),('K = 5, graine 3',5,3),('K = 10, graine 2026',10,2026)):
        enc2,ev2,m2,ex2=R.autoencodeur((Xl-ml)/sl,kk,graine=gr); b2={t:enc2(Zl[t])[:,perm] for t in TEXTES}; P5=np.concatenate([b2[t] for t in R.HAB]); mu2=P5.mean(0); sd2=P5.std(0); sd2=np.where(sd2>1e-12,sd2,np.inf)
        q={t:porte_lue((b2[t]-mu2)/sd2*ECH) for t in TEXTES}; six=[t for t in TEXTES if t!='E_melange']; rg=lambda k_: f"{min(q[t][k_] for t in six):.3g} a {max(q[t][k_] for t in six):.3g}"
        par=[cor(q[a]['temps'],q[b]['temps']) for a,b in (('A_base','B_paraphrase'),('D_autre','Dp_paraphrase_D'))]; aut=[cor(q[a]['temps'],q[b]['temps']) for a,b in (('A_base','D_autre'),('A_base','H_theoreme'),('D_autre','H_theoreme'),('B_paraphrase','Dp_paraphrase_D'))]
        print(f"  {nom:19s} : {rg('par_pas')} · {rg('designees')} · {rg('longues')} · {rg('revenues')} | {par[0]:+.2f}, {par[1]:+.2f} · {min(aut):+.2f} a {max(aut):+.2f} · {cor(q['A_base']['temps'],q['E_melange']['temps']):+.2f} | variance expliquee sur les textes {np.mean([ex2(Zl[t]) for t in six]):.2f}")
