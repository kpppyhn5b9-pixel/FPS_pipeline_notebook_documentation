"""(28/12/2026) SONDE « LA SCENE DANS LE PONT » (idee d'Andrea), HORS MOTEUR. Rien n'est branche, rien n'est decide.
L'idee : aujourd'hui chaque voix ecoute une direction tiree AU HASARD dans les activations du transformer, donc un melange de tout ; toute voix
revient, et ses regles dans le temps comptent des voix, pas des choses. Que ce qui DURE serve a repartir l'entree : chaque voix ecouterait une
chose qui dure. Les mecanismes de la FPS ne changent pas ; seul le pont change, et le pont est hors du moteur.
Ce que fait la sonde : UNE SEULE chose change, les directions. L'habitude commune (mu_E, sd_E de textes_sens/habitude_commune.npz), l'echelle
(0,25) et la mise a l'echelle par voix (moyenne et ecart-type sur les cinq textes A a E, comme aujourd'hui) restent celles du banc.
Quatre ponts :
  hasard      : les directions d'aujourd'hui (graine 0). TEMOIN : il doit redonner le `I_tok` des ecoutes enregistrees.
  acp         : RIVAL SIMPLE. Les directions de plus grande variance du corpus ; aucune notion de temps.
  scene       : les directions de plus grande variance de la SCENE du corpus (les activations lissees sur TAU_MOTS mots).
  lents       : les traits lents (Wiskott et Sejnowski 2002, lineaire) : apres blanchiment sur K composantes, les directions dont la variation
                d'un mot au suivant est la plus petite.
Les directions sont apprises sur un CORPUS A PART (pont_corpus.py : la prose des notes du depot, meme modele, meme couche), jamais sur les textes
temoins. Elles sont rangees au hasard le long du choeur (pas « ce qui dure le plus aux voix lentes » : le penchant lent/rapide n'est pas voulu).
Puis la porte est REJOUEE sans moteur (ordre_porte.py, exact sur 36 ecoutes) sur les sept textes temoins, mot a mot et avec la scene tau 5.
Pari ecrit avant (message a Andrea, 28/12, 15 h 15) : des choses restent d'elles-memes, meme mot a mot ; elle ne designe plus tout ; la paraphrase
partage plus de voix avec A que l'autre sujet, mais le texte melange aussi (plus proche du sujet que du sens) ; quelques voix restent pour
n'importe quel texte (la part du transformer).
usage : python pont_scene.py <dossier du corpus (corpus.npz)> <dossier des ecoutes mot a mot enregistrees, pour le temoin>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O
ROOT=O.ROOT; TS=os.path.join(ROOT,'calib','textes_sens'); N=100; ECH=0.25; TAU_MOTS=4.0; K_BLANC=300; SAUTE=3
TEXTES=('A_base','B_paraphrase','C_retournement','D_autre','Dp_paraphrase_D','E_melange','H_theoreme'); COURT={'A_base':'A','B_paraphrase':'B','C_retournement':'C','D_autre':'D','Dp_paraphrase_D':'Dp','E_melange':'E','H_theoreme':'H'}

def directions(Zc, bornes):
    """Zc : le corpus relatif a l'habitude commune ; bornes : debut de chaque passage. Rend {nom: W (d, N)}."""
    d=Zc.shape[1]; W={}; rng=np.random.default_rng(0); W['hasard']=rng.normal(0.0,1.0/np.sqrt(d),(d,N))
    seg=[(a+SAUTE,b) for a,b in zip(bornes[:-1],bornes[1:]) if b-a>SAUTE+2]; X=np.concatenate([Zc[a:b] for a,b in seg]); mu=X.mean(0); X=X-mu
    U,S,Vt=np.linalg.svd(X,full_matrices=False); W['acp']=Vt[:N].T
    a_=float(np.exp(-1.0/TAU_MOTS)); F=[]
    for a,b in seg:
        x=Zc[a:b]-mu; acc=np.zeros(d); f=np.zeros_like(x)
        for i in range(len(x)): acc=a_*acc+(1.0-a_)*x[i]; f[i]=acc
        F.append(f)
    F=np.concatenate(F); F=F-F.mean(0); W['scene']=np.linalg.svd(F,full_matrices=False)[2][:N].T
    V=Vt[:K_BLANC].T/(S[:K_BLANC]/np.sqrt(len(X)-1)); D=np.concatenate([np.diff((Zc[a:b]-mu)@V,axis=0) for a,b in seg])
    val,vec=np.linalg.eigh(D.T@D/len(D)); W['lents']=V@vec[:,:N]; lenteur=val[:N]
    perm=np.random.default_rng(2026).permutation(N)
    for k in ('acp','scene','lents'): W[k]=W[k][:,perm]
    return W, lenteur

def persist(I):
    a=I[:-1]-I[:-1].mean(0); b=I[1:]-I[1:].mean(0); return (a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0)+1e-18)

def lire_porte(I, tau):
    L=len(I); n=int(round((O.T0+L*12*O.DT+50.0)/O.DT)); c,idx=O.porte(O.scene(I[None],tau,12),12,n); te=(idx>=0)&(idx<L); c=c[0][te]
    temps=c.sum(0)*O.DT; nb=np.array([int((np.diff(np.r_[0,c[:,v].astype(int),0])==1).sum()) for v in range(c.shape[1])])
    return dict(par_pas=float(c.sum(1).mean()), designees=int((temps>0).sum()), longues=int((temps>=O.T_GARDE).sum()), revenues=int((nb>=2).sum()), temps=temps)

if __name__=='__main__':
    C=np.load(os.path.join(sys.argv[1],'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(TS,'habitude_commune.npz'))
    z=lambda E: (np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    E={t:np.load(os.path.join(TS,t+'.npz'),allow_pickle=True)['E'] for t in TEXTES}; Z={t:z(E[t]) for t in TEXTES}
    W,lenteur=directions(z(C['E']), C['bornes'])
    print(f"CORPUS : {len(C['E'])} mots lus par le modele, {len(C['bornes'])-1} passages, {len(set(C['notes']))} notes · {SAUTE} premiers mots de chaque passage ecartes")
    pont={}
    for b,w in W.items():
        P5=np.concatenate([Z[t]@w for t in TEXTES[:5]+('E_melange',)][:5]) if False else np.concatenate([Z[t]@w for t in ('A_base','B_paraphrase','C_retournement','D_autre','E_melange')])
        mu=P5.mean(0); sd=P5.std(0)+1e-9; pont[b]={t:((Z[t]@w)-mu)/sd*ECH for t in TEXTES}
        if b=='hasard': mu_h, sd_h = mu, sd
    # --- temoins
    print("\nTEMOINS (pont au hasard reconstruit) :")
    print(f"  mise a l'echelle par voix contre habitude_commune.npz : ecart max mu_P {float(np.abs(mu_h-H['mu_P']).max()):.1e} · sd_P {float(np.abs(sd_h-H['sd_P']).max()):.1e}")
    for t in TEXTES:
        f=os.path.join(sys.argv[2],COURT[t]+'.npz')
        if os.path.exists(f):
            I0=np.load(f,allow_pickle=True)['I_tok']; Ih=(((np.asarray(E[t])-H['mu_E'])/H['sd_E'])@W['hasard']-H['mu_P'])/H['sd_P']*ECH
            print(f"  {COURT[t]:2s} : entree enregistree contre pont reconstruit, ecart max {float(np.abs(I0-Ih).max()):.1e}")
    # --- ce que chaque voix recoit
    print("\nCE QUE CHAQUE VOIX RECOIT : persistance d'un mot au suivant (correlation), par voix, sur les textes temoins (jamais vus par les directions)")
    print("  pont    | " + " | ".join(f"{COURT[t]:>20s}" for t in TEXTES) + "      (moyenne des voix · de la voix la moins a la plus persistante)")
    for b in W:
        print(f"  {b:7s} | " + " | ".join("%+.2f (%+.2f a %+.2f)"%((lambda p:(p.mean(),p.min(),p.max()))(persist(pont[b][t]))) for t in TEXTES))
    # --- la porte
    R={}
    for tau in (None,5.0):
        print(f"\nLA PORTE REJOUEE, {'MOT A MOT (aucune scene ajoutee)' if tau is None else 'avec la scene tau 5 apres le pont'} : voix designees par pas · voix designees au moins une fois · au moins {O.T_GARDE:.1f} u.t. en tout · revenues (2 sejours ou plus)")
        print("  pont    | " + " | ".join(f"{COURT[t]:>19s}" for t in TEXTES))
        for b in W:
            for t in TEXTES: R[(b,tau,t)]=lire_porte(pont[b][t],tau)
            print(f"  {b:7s} | " + " | ".join("%4.1f · %3d · %3d · %3d"%(R[(b,tau,t)]['par_pas'],R[(b,tau,t)]['designees'],R[(b,tau,t)]['longues'],R[(b,tau,t)]['revenues']) for t in TEXTES))
    # --- ce que deux textes partagent
    paires=(('A_base','B_paraphrase','A et sa paraphrase B'),('D_autre','Dp_paraphrase_D','D et sa paraphrase Dp'),('A_base','C_retournement','A et C (memes mots, sens retourne)'),('A_base','E_melange','A et E (ses mots melanges)'),
            ('A_base','D_autre','A et D (autre sujet)'),('A_base','H_theoreme','A et H (autre sujet)'),('D_autre','H_theoreme','D et H (autre sujet)'),('B_paraphrase','Dp_paraphrase_D','B et Dp (autres sujets)'))
    print("\nCE QUE DEUX TEXTES PARTAGENT : correlation, sur les cent voix, du temps total de designation (+1 : les memes voix ; 0 : sans rapport)")
    print("  paire                                  | " + " | ".join(f"{b+(' mot a mot' if tau is None else ' tau 5'):>17s}" for b in W for tau in (None,5.0)))
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    for a,b2,nom in paires:
        print(f"  {nom:38s} | " + " | ".join("%17s"%("%+.2f"%cor(R[(b,tau,a)]['temps'],R[(b,tau,b2)]['temps'])) for b in W for tau in (None,5.0)))
    print("\nLES VOIX QUI RESTENT POUR N'IMPORTE QUEL TEXTE : voix designees longtemps a la fois dans A, D et H (trois sujets sans rapport) · ce que le hasard donnerait")
    for b in W:
        for tau in (None,5.0):
            L3=[R[(b,tau,t)]['temps']>=O.T_GARDE for t in ('A_base','D_autre','H_theoreme')]; print(f"  {b:7s} {'mot a mot' if tau is None else 'tau 5    '} : {int((L3[0]&L3[1]&L3[2]).sum()):3d} · {L3[0].sum()*L3[1].sum()*L3[2].sum()/N**2:5.1f}")
    print("\nLENTEUR apprise sur le corpus (traits lents) : variation d'un mot au suivant des 100 directions gardees, de %.3f a %.3f (2 = sans memoire ; 0 = constant)"%(lenteur.min(),lenteur.max()))
