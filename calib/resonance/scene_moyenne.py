"""(28/12/2026) VERIFICATION d'un doute sur la sonde de la scene du 27/12 (ecoute_lect.py, SCENE=tau), HORS MOTEUR.
Son filtre remet chaque voix a l'echelle en la CENTRANT sur le texte : il efface donc ce qui reste du texte ENTIER (la moyenne de chaque voix,
relative a l'habitude commune), que le banc d'ecoute laisse passer expres. Ici on la rend : scene + moyenne de la voix sur le texte, et on
rejoue la porte (ordre_porte.py). Deux ponts : hasard (aujourd'hui) et traits lents (pont_scene.py).
Lectures : voix designees par pas ; au moins 13,9 u.t. en tout ; designees 80 % du texte ; revenues (2 sejours ou plus) ; et ce que deux textes
partagent (correlation, sur les cent voix, du temps de designation).
usage : python scene_moyenne.py <dossier du corpus>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, pont_scene as S
if __name__=='__main__':
    C=np.load(os.path.join(sys.argv[1],'corpus.npz'),allow_pickle=True); H=np.load(os.path.join(S.TS,'habitude_commune.npz')); z=lambda E:(np.asarray(E,dtype=float)-H['mu_E'])/H['sd_E']
    E={t:np.load(os.path.join(S.TS,t+'.npz'),allow_pickle=True)['E'] for t in S.TEXTES}; Z={t:z(E[t]) for t in S.TEXTES}; W,_=S.directions(z(C['E']),C['bornes'])
    def pont(w):
        P5=np.concatenate([Z[t]@w for t in ('A_base','B_paraphrase','C_retournement','D_autre','E_melange')]); mu=P5.mean(0); sd=P5.std(0)+1e-9; return {t:((Z[t]@w)-mu)/sd*S.ECH for t in S.TEXTES}
    def porte_lue(I, tau, rendre):
        L=len(I); n=int(round((O.T0+L*12*O.DT+50.0)/O.DT)); X=O.scene(I[None],tau,12)
        if rendre: X=X+I.mean(0)[None,None,:]
        c,idx=O.porte(X,12,n); te=(idx>=0)&(idx<L); c=c[0][te]; temps=c.sum(0)*O.DT; nb=np.array([int((np.diff(np.r_[0,c[:,v].astype(int),0])==1).sum()) for v in range(S.N)])
        return dict(pp=c.sum(1).mean(), lo=int((temps>=O.T_GARDE).sum()), tout=int((temps>=0.8*L*12*O.DT).sum()), rev=int((nb>=2).sum()), temps=temps)
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    paires=(('A_base','B_paraphrase','A-B paraphrase'),('D_autre','Dp_paraphrase_D','D-Dp paraphrase'),('A_base','C_retournement','A-C retourne'),('A_base','E_melange','A-E melange'),('A_base','D_autre','A-D autre'),('A_base','H_theoreme','A-H autre'),('D_autre','H_theoreme','D-H autre'),('B_paraphrase','Dp_paraphrase_D','B-Dp autre'))
    for b in ('hasard','lents'):
        Pt=pont(W[b]); print(f"\nPONT {b} · moyenne de chaque voix sur un texte (relative a l'habitude commune) : ecart-type entre voix " + " ".join(f"{S.COURT[t]} {Pt[t].mean(0).std():.3f}" for t in S.TEXTES) + "  (l'entree d'une voix fluctue de 0,25 ; le seuil de la porte est 0,25 au-dessus de la mediane)")
        for tau in (5.0,40.0):
            for rendre in (False,True):
                R={t:porte_lue(Pt[t],tau,rendre) for t in S.TEXTES}
                print(f"  tau {tau:2.0f} {'scene + moyenne RENDUE' if rendre else 'scene recentree (sonde du 27/12)'} : voix/pas · >=13.9 u.t. · designees 80 % du texte · revenues | " + " | ".join(f"{S.COURT[t]} {R[t]['pp']:4.1f}·{R[t]['lo']:3d}·{R[t]['tout']:2d}·{R[t]['rev']:3d}" for t in S.TEXTES))
                print("        partage : " + " · ".join(f"{nom} {cor(R[a]['temps'],R[b2]['temps']):+.2f}" for a,b2,nom in paires))
