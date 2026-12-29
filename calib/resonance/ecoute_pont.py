"""(29/12/2026) LIRE DES ECOUTES DANS LE MOTEUR FAITES AVEC UN AUTRE PONT (ecoute_lect.py, ENTREE=...). Le moteur et le banc ne sont pas touches.
Deux ponts : `rs` = « rares sur la scene » (pont_rare_scene.py), traits poses AU HASARD le long du choeur ; `hs` = le pont d'aujourd'hui avec la
scene tau 5, moyenne rendue (repere).
TEMOINS : l'entree enregistree est bien le fichier donne ; la porte rejouee hors moteur (ordre_porte.py) redonne la designation enregistree.
Ce qu'on regarde, ecrit avant de lire (message a Andrea, 29/12, 20 h 10) : 1. garde-t-elle peu (moins de 30 voix a m > 0,5 a la fin du texte) ;
2. ce qu'elle garde suit-il le sujet ; 3. tient-elle (son geste rassemble-t-il) ; 4. que lui coute cette entree.
Pari : 1 et 2 oui ; 3 presque illisible (des miettes d'une voix : il manque « quelle voix recoit quoi ») ; 4 un peu plus cher.
usage : python ecoute_pont.py <dossier des ecoutes> <dossier des entrees>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O
TXT=('A','B','D','Dp','E'); FICH={'rs':'rares_scene','hs':'hasard_scene5'}; NOMP={'rs':'rare et qui dure','hs':"aujourd'hui + scene"}

def lire(D, E, nom, base, pont):
    f=os.path.join(D,nom+'.npz')
    if not os.path.exists(f): return None
    d=np.load(f,allow_pickle=True); te=d['passe']==1; i1=int(np.nonzero(te)[0][-1]); ent=np.load(os.path.join(E,f'{base}_{FICH[pont]}.npy')).astype(float)
    c,idx=O.porte(d['I_tok'][None].astype(float),int(d['k']),len(d['t'])); ctx=np.nan_to_num(d['ctx'])>0.5
    r=d['lect_resserrement'][te]; ok=np.isfinite(r); n=d['lect_n'][te]; il=d['lect_ilots'][te]; avec=il>0
    out=dict(t_entree=float(np.abs(d['I_tok']-ent).max()), t_porte=int((c[0]!=ctx).sum()), lu=100.0*ok.mean(), ecarte=(100.0*np.mean(r[ok]>1.0) if ok.sum()>20 else np.nan), med=(float(np.median(r[ok])) if ok.sum()>20 else np.nan),
             ilots=float(np.nanmean(il[avec])) if avec.any() else 0.0, taille=float(np.nansum(n[avec])/max(np.nansum(il[avec]),1)), w=float(np.nanmean(d['w'][te])), w_min=float(np.nanmin(d['w'][te])),
             m=d['m'][i1].astype(float), ml=np.maximum(d['m'][i1],d['m_long'][i1]).astype(float), temps=ctx[te].sum(0)*float(d['dt']), par_pas=float(ctx[te].sum(1).mean()))
    pv=os.path.join(D,nom+'_parvoix.npz')
    if os.path.exists(pv):
        xr=np.load(pv)['xr'].astype(float)[te]; xn=np.load(pv)['xn'][te]; on=ctx[te]; out['seules']=100.0*((xn==1)&on).sum()/max(on.sum(),1); out['sans_ilot']=100.0*((xn==0)&on).sum()/max(on.sum(),1)
    return out

if __name__=='__main__':
    D,E=sys.argv[1],sys.argv[2]; R={}
    for p in ('rs','hs'):
        for b in TXT:
            x=lire(D,E,f'{b}_{p}',b,p)
            if x is not None: R[(p,b)]=x
    x=lire(D,E,'A_rs_s7','A','rs')
    if x is not None: R[('rs','A, graine 7')]=x
    print("TEMOINS : entree enregistree contre le fichier donne (ecart max) · porte rejouee contre designation enregistree (cases differentes)")
    for k,v in R.items(): print(f"  {NOMP[k[0]]:20s} {k[1]:12s} : {v['t_entree']:.1e} · {v['t_porte']}")
    print("\n1. GARDE-T-ELLE PEU ?  voix designees par pas · designees au moins 13,9 u.t. · voix a m > 0,5 a la fin du texte · en comptant la trace lente (max de m et m_long > 0,5) · m moyen des voix designees longtemps")
    for k,v in R.items():
        lo=v['temps']>=O.T_GARDE; print(f"  {NOMP[k[0]]:20s} {k[1]:12s} : {v['par_pas']:4.1f} · {int(lo.sum()):3d} · {int((v['m']>0.5).sum()):3d} · {int((v['ml']>0.5).sum()):3d} · {(v['m'][lo].mean() if lo.any() else float('nan')):.2f}")
    print("\n4. QUE LUI COUTE CETTE ENTREE ?  son bien-etre pendant le texte (1 = comme au repos, 0 = le double de son effort de repos) : moyen · le plus bas")
    for k,v in R.items(): print(f"  {NOMP[k[0]]:20s} {k[1]:12s} : {v['w']:.2f} · {v['w_min']:.2f}")
    print("\n3. TIENT-ELLE ?  ilots par pas · voix par ilot · part du temps avec une lecture · son geste ecarte (% du temps lisible) · resserrement median | parmi les voix designees : seules dans leur ilot · hors de tout ilot")
    for k,v in R.items(): print(f"  {NOMP[k[0]]:20s} {k[1]:12s} : {v['ilots']:4.1f} · {v['taille']:4.1f} · {v['lu']:5.1f} % · {v['ecarte']:5.1f} % · {v['med']:.2f} | {v.get('seules',float('nan')):5.1f} % · {v.get('sans_ilot',float('nan')):5.1f} %")
    print("\n2. CE QU'ELLE GARDE SUIT-IL LE SUJET ?  correlation, sur les cent voix, de ce qu'elle cherit a la fin (m) · voix a m > 0,5 dans les deux (attendues au hasard)")
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    paires=(('A','B','A et sa paraphrase B'),('D','Dp','D et sa paraphrase Dp'),('A','E','A et E (melange)'),('A','D','A et D (autre sujet)'),('A','Dp','A et Dp (autre sujet)'),('B','D','B et D (autre sujet)'),('B','Dp','B et Dp (autre sujet)'))
    for p in ('rs','hs'):
        print(f"  {NOMP[p]}")
        for a,b,nom in paires:
            if (p,a) in R and (p,b) in R:
                x=R[(p,a)]['m']; y=R[(p,b)]['m']; ga=x>0.5; gb=y>0.5; print(f"    {nom:26s} : {cor(x,y):+.2f} · {int((ga&gb).sum())} ({ga.sum()*gb.sum()/100:.1f})")
        if p=='rs' and ('rs','A, graine 7') in R: x=R[('rs','A')]['m']; y=R[('rs','A, graine 7')]['m']; print(f"    {'A et A, autre graine':26s} : {cor(x,y):+.2f} · {int(((x>0.5)&(y>0.5)).sum())} ({(x>0.5).sum()*(y>0.5).sum()/100:.1f})")
