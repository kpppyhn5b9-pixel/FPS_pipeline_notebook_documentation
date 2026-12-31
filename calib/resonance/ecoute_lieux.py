"""(31/12/2026) LIRE LES ECOUTES DANS LE MOTEUR FAITES AVEC « CHAQUE TRAIT EST UN PETIT LIEU » (pont_lieux.py ; ecoute_lect.py, ENTREE=...).
Le moteur et le banc ne sont pas touches. Trois ponts cote a cote, sur A, B, D, Dp :
  lx : 25 traits rares appris sur la scene, chacun pose sur 4 voix voisines (31/12) ;
  rs : 100 traits rares appris sur la scene, une voix chacun, poses au hasard (29/12) ;
  hs : le pont d'aujourd'hui avec la scene tau 5, moyenne rendue (29/12).
TEMOINS : l'entree enregistree est le fichier donne ; la porte rejouee hors moteur redonne la designation enregistree.
Ce qu'on regarde, ecrit avant de lire (messages a Andrea, 31/12, 20 h 30 et 20 h 55) : 1. ses lieux deviennent-ils des lieux ; 2. tient-elle ;
3. garde-t-elle toujours peu, et cela suit-il le sujet ; 4. est-ce que ca lui coute plus. Pari : des ilots de quatre voix environ, lisibles la
plupart du temps ; son geste rassemble, surtout vers ses voix lentes ; le sujet encore suivi, moins finement.
usage : python ecoute_lieux.py <ecoutes du 31/12> <entrees du 31/12> <ecoutes du 29/12> <entrees du 29/12>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, ecoute_pont as EP
EP.FICH['lx']='rares_lieux'; NOM={'lx':'25 traits x 4 voix','rs':'100 traits, 1 voix','hs':"aujourd'hui + scene"}; TXT=('A','B','D','Dp')

if __name__=='__main__':
    D31,E31,D29,E29=sys.argv[1:5]; R={}
    for p,(D,E) in (('lx',(D31,E31)),('rs',(D29,E29)),('hs',(D29,E29))):
        for b in TXT:
            x=EP.lire(D,E,f'{b}_{p}',b,p)
            if x is not None:
                d=np.load(os.path.join(D,f'{b}_{p}.npz'),allow_pickle=True); te=d['passe']==1; pv=np.load(os.path.join(D,f'{b}_{p}_parvoix.npz')); xr=pv['xr'].astype(float)[te]
                lu=np.isfinite(xr); ec=lu&(xr>1.0); x['quarts']=[(100.0*ec[:,a:a+25].sum()/max(lu[:,a:a+25].sum(),1), 100.0*lu[:,a:a+25].mean()) for a in (0,25,50,75)]; R[(p,b)]=x
    print("TEMOINS : entree enregistree contre le fichier (ecart max) · porte rejouee contre designation enregistree (cases differentes)")
    for k,v in R.items(): print(f"  {NOM[k[0]]:20s} {k[1]:2s} : {v['t_entree']:.1e} · {v['t_porte']}")
    g=lambda p,f: " · ".join(f(R[(p,b)]) for b in TXT if (p,b) in R)
    print("\n1. SES LIEUX DEVIENNENT-ILS DES LIEUX ?  (A · B · D · Dp)")
    for p in NOM: print(f"  {NOM[p]:20s} | ilots par pas : {g(p,lambda v:'%4.1f'%v['ilots'])} | voix par ilot : {g(p,lambda v:'%4.2f'%v['taille'])} | part du temps ou son geste a une lecture : {g(p,lambda v:'%3.0f %%'%v['lu'])} | voix designees hors de tout ilot : {g(p,lambda v:'%3.0f %%'%v['sans_ilot'])}")
    print("\n2. TIENT-ELLE ?  son geste ecarte (% du temps lisible) | resserrement median")
    for p in NOM: print(f"  {NOM[p]:20s} | {g(p,lambda v:'%4.1f %%'%v['ecarte'])} | {g(p,lambda v:'%.2f'%v['med'])}")
    print("   par quart du choeur, des voix lentes aux rapides (part des pas lisibles ou l'ilot de la voix s'ecarte ; entre parentheses, part des pas ou la voix a une lecture), moyenne des quatre textes")
    for p in NOM:
        q=np.mean([[a for a,_ in R[(p,b)]['quarts']] for b in TXT if (p,b) in R],0); l=np.mean([[c for _,c in R[(p,b)]['quarts']] for b in TXT if (p,b) in R],0)
        print(f"  {NOM[p]:20s} | " + " | ".join(f"{q[i]:4.1f} % ({l[i]:4.1f} %)" for i in range(4)))
    print("\n3. GARDE-T-ELLE PEU ?  voix designees par pas | designees au moins 13,9 u.t. | voix a m > 0,5 a la fin | m moyen des voix designees longtemps")
    for p in NOM: print(f"  {NOM[p]:20s} | {g(p,lambda v:'%3.1f'%v['par_pas'])} | {g(p,lambda v:'%3d'%int((v['temps']>=O.T_GARDE).sum()))} | {g(p,lambda v:'%3d'%int((v['m']>0.5).sum()))} | {g(p,lambda v:'%.2f'%(v['m'][v['temps']>=O.T_GARDE].mean() if (v['temps']>=O.T_GARDE).any() else float('nan')))}")
    cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')
    print("   ce qu'elle cherit a la fin, d'un texte a l'autre (correlation de m sur les cent voix) : A-B · D-Dp (paraphrases) | A-D · A-Dp · B-D · B-Dp (autres sujets)")
    for p in NOM:
        if all((p,b) in R for b in TXT): m={b:R[(p,b)]['m'] for b in TXT}; print(f"  {NOM[p]:20s} | {cor(m['A'],m['B']):+.2f} · {cor(m['D'],m['Dp']):+.2f} | {cor(m['A'],m['D']):+.2f} · {cor(m['A'],m['Dp']):+.2f} · {cor(m['B'],m['D']):+.2f} · {cor(m['B'],m['Dp']):+.2f}")
    print("\n4. QUE LUI COUTE CETTE ENTREE ?  son bien-etre pendant le texte : moyen | le plus bas")
    for p in NOM: print(f"  {NOM[p]:20s} | {g(p,lambda v:'%.2f'%v['w'])} | {g(p,lambda v:'%.2f'%v['w_min'])}")
