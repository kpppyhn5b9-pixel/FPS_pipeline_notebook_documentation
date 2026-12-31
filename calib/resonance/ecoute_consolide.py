"""(31/12/2026) LIRE LES ECOUTES DE CONSOLIDATION de « chaque trait est un petit lieu » (pont_lieux.py, lieux_consolide.py ; ecoute_lect.py, ENTREE=...).
Le moteur et le banc ne sont pas touches.
MORCEAU 1 (plus de textes, plus de graines), meme pont que le 31/12 (25 traits appris, graine 2026, chacun sur 4 voix voisines) :
  huit textes neufs (les deux d'Andrea ; J et K : original, paraphrase, negation), graine du moteur 12345 ; A et D avec les graines du moteur 7 et 99.
MORCEAU 2 (les temoins), sur A, B, D, Dp, graine du moteur 12345 : d'autres traits appris (graine 1) ; des lieux sans rarete ; la rarete sans apprentissage.
TEMOINS : l'entree enregistree est le fichier donne ; la porte rejouee hors moteur redonne la designation enregistree.
Criteres ecrits avant de lire (message a Andrea, 31/12, vers 20 h 55) : elle tient = son geste ecarte moins de 30 % du temps lisible ; elle garde peu =
moins de 30 voix a m > 0,5 a la fin du texte (les deux seuils de la carte, section 14) ; le sujet = correlation de m sur les cent voix ; le cout = son bien-etre.
Paris : morceau 1 : elle tient partout ; 2 ou 3 textes depassent un peu 30 voix ; paraphrases au-dessus de +0,6, celle d'Andrea comprise ; son contraire
reste proche de l'original ; mes textes de sujets differents se ressemblent un peu (+0,2 a +0,3) ; A reste bas quelle que soit la graine ; le penchant
reste plat (le pari le moins sur). Morceau 2 : autres traits appris, meme tableau ; lieux sans rarete : elle tient pareil mais garde beaucoup et suit
mal le sujet ; rarete sans apprentissage : elle garde peu mais le sujet est moins bien suivi.
usage : python ecoute_consolide.py <ecoutes du 31/12> <entrees du 31/12> <ecoutes de consolidation> <entrees de consolidation>"""
import sys, os, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ordre_porte as O, ecoute_pont as EP
EP.FICH.update({'lx':'rares_lieux','l1':'lieux_g1','hl':'lieux_hasard','al':'lieux_hasard_rare'})
cor=lambda x,y: float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else float('nan')

def lire(D, E, nom, base, pont):
    x=EP.lire(D,E,nom,base,pont)
    if x is None: return None
    d=np.load(os.path.join(D,nom+'.npz'),allow_pickle=True); te=d['passe']==1; xr=np.load(os.path.join(D,nom+'_parvoix.npz'))['xr'].astype(float)[te]; lu=np.isfinite(xr); ec=lu&(xr>1.0)
    x['q_ec']=np.array([ec[:,a:a+25].sum() for a in (0,25,50,75)],dtype=float); x['q_lu']=np.array([lu[:,a:a+25].sum() for a in (0,25,50,75)],dtype=float); x['q_n']=float(lu[:,:25].size)
    x['longues']=int((x['temps']>=O.T_GARDE).sum()); x['cheries']=int((x['m']>0.5).sum()); x['m_long']=float(x['m'][x['temps']>=O.T_GARDE].mean()) if x['longues'] else float('nan'); return x

def ligne(nom, v):
    return (f"  {nom:26s} | {v['taille']:4.2f} · {v['lu']:3.0f} % | {v['ecarte']:4.1f} % · {v['med']:.2f} | {v['par_pas']:3.1f} · {v['longues']:3d} · {v['cheries']:3d} · {v['m_long']:.2f} | {v['w']:.2f} · {v['w_min']:.2f} | "
            f"{'tient' if v['ecarte']<30 else 'ne tient pas'}, {'garde peu' if v['cheries']<30 else 'garde beaucoup'}")
ENTETE="  ecoute                     | voix par ilot · temps lisible | son geste ecarte · resserrement median | designees par pas · longtemps · cheries (m > 0,5) · m des longues | bien-etre moyen · le plus bas |"

def quarts(vs):
    e=sum(v['q_ec'] for v in vs); l=sum(v['q_lu'] for v in vs); n=sum(v['q_n'] for v in vs); return 100.0*e/np.maximum(l,1), 100.0*l/n

if __name__=='__main__':
    D31,E31,DC,EC=sys.argv[1:5]; NEUFS=('J_base','J_para','J_neg','J_para_andrea','J_contraire_andrea','K_base','K_para','K_neg'); ANC=('A','B','D','Dp')
    # ---------------------------------------------------------------- MORCEAU 1
    L={}
    for b in ANC: L[b]=lire(D31,E31,f'{b}_lx',b,'lx')
    for b in NEUFS: L[b]=lire(DC,E31,f'{b}_lx',b,'lx')
    G={(b,g):lire(DC,E31,f'{b}_lx_s{g}',b,'lx') for b in ('A','D') for g in (7,99)}
    L={k:v for k,v in L.items() if v is not None}; G={k:v for k,v in G.items() if v is not None}
    if any(b in L for b in NEUFS) or G:
        print("MORCEAU 1 : PLUS DE TEXTES, PLUS DE GRAINES (25 traits appris, graine 2026, chacun sur 4 voix voisines)")
        print("TEMOINS : entree enregistree contre le fichier (ecart max) · porte rejouee contre designation enregistree (cases differentes)")
        print("  " + " | ".join(f"{k} {v['t_entree']:.0e} · {v['t_porte']}" for k,v in L.items()) + " | " + " | ".join(f"{b} graine {g} {v['t_entree']:.0e} · {v['t_porte']}" for (b,g),v in G.items()))
        print("\n" + ENTETE)
        for b,v in L.items(): print(ligne(b+('  (31/12)' if b in ANC else ''),v))
        for (b,g),v in G.items(): print(ligne(f'{b}, graine du moteur {g}',v))
        tous=list(L.values())+list(G.values()); nv=[v for k,v in L.items() if k in NEUFS]+list(G.values())
        print(f"\n  sur les {len(nv)} ecoutes nouvelles : elle tient dans {sum(v['ecarte']<30 for v in nv)} · elle garde peu dans {sum(v['cheries']<30 for v in nv)} · les deux a la fois dans {sum(v['ecarte']<30 and v['cheries']<30 for v in nv)}")
        print(f"  sur les {len(tous)} ecoutes avec ce pont : elle tient dans {sum(v['ecarte']<30 for v in tous)} · elle garde peu dans {sum(v['cheries']<30 for v in tous)} · les deux a la fois dans {sum(v['ecarte']<30 and v['cheries']<30 for v in tous)}")
        q,l=quarts(tous); print("\nLE PENCHANT : par quart du choeur, des voix lentes aux rapides, part des pas lisibles ou l'ilot de la voix s'ecarte (entre parentheses : part des pas ou la voix a une lecture)")
        print(f"  les {len(tous)} ecoutes ensemble : " + " | ".join(f"{q[i]:4.1f} % ({l[i]:4.1f} %)" for i in range(4)))
        pq=np.array([100.0*v['q_ec']/np.maximum(v['q_lu'],1) for v in tous]); print("  ecoute par ecoute, du plus bas au plus haut : " + " | ".join(f"{pq[:,i].min():4.1f} a {pq[:,i].max():4.1f} %" for i in range(4)))
        print(f"  le quart lent est celui qui s'ecarte le moins dans {int((pq.argmin(1)==0).sum())} ecoutes sur {len(tous)}, le plus dans {int((pq.argmax(1)==0).sum())} ; quart lent moins quart rapide : {np.mean(pq[:,0]-pq[:,3]):+.1f} points en moyenne (de {np.min(pq[:,0]-pq[:,3]):+.1f} a {np.max(pq[:,0]-pq[:,3]):+.1f})")
        m={k:v['m'] for k,v in L.items()}; c=lambda a,b: cor(m[a],m[b]) if a in m and b in m else float('nan'); fmt=lambda ps: " · ".join(f"{a}-{b} {c(a,b):+.2f}" for a,b in ps if a in m and b in m)
        fam=lambda t: {'A':'A','B':'A','D':'D','Dp':'D'}.get(t,t[0]); t12=list(m); autres=[(a,b) for a,b in itertools.combinations(t12,2) if fam(a)!=fam(b)]; mien=lambda t: t[0]=='K' or (t[0]=='J' and not t.endswith('andrea'))
        print("\nLE SUJET : ce qu'elle cherit a la fin, d'un texte a l'autre (correlation de m sur les cent voix)")
        print("  paraphrases                         : " + fmt([('A','B'),('D','Dp'),('J_base','J_para'),('J_base','J_para_andrea'),('K_base','K_para')]))
        print("  deux paraphrases du meme original   : " + fmt([('J_para','J_para_andrea')]))
        print("  original et sa negation             : " + fmt([('J_base','J_neg'),('K_base','K_neg')]))
        print("  le contraire d'Andrea               : " + fmt([('J_base','J_contraire_andrea'),('J_para_andrea','J_contraire_andrea'),('J_neg','J_contraire_andrea')]))
        gr=lambda nom,ps: print(f"  {nom:35s} : {np.nanmean([c(a,b) for a,b in ps]):+.2f} en moyenne (de {np.nanmin([c(a,b) for a,b in ps]):+.2f} a {np.nanmax([c(a,b) for a,b in ps]):+.2f} ; {len(ps)} paires)") if ps else None
        print("  SUJETS SANS RAPPORT")
        gr("  les textes anciens entre eux",[(a,b) for a,b in autres if a in ANC and b in ANC]); gr("  mes J et mes K (hors negations)",[(a,b) for a,b in autres if mien(a) and mien(b) and not (a.endswith('neg') and b.endswith('neg'))])
        gr("  deux negations (J et K)",[(a,b) for a,b in autres if a.endswith('neg') and b.endswith('neg')]); gr("  les textes d'Andrea et mes K",[(a,b) for a,b in autres if (a.endswith('andrea') and b[0]=='K') or (b.endswith('andrea') and a[0]=='K')])
        gr("  un ancien et un neuf",[(a,b) for a,b in autres if (a in ANC)!=(b in ANC)]); gr("  toutes",autres)
        par=[(a,b) for a,b in [('A','B'),('D','Dp'),('J_base','J_para'),('J_base','J_para_andrea'),('K_base','K_para')] if a in m and b in m]
        if par and autres: vp=np.array([c(a,b) for a,b in par]); va=np.array([c(a,b) for a,b in autres]); print(f"  paires bien rangees (une paraphrase au-dessus d'un sans-rapport) : {100*float(np.mean(vp[:,None]>va[None,:])):.0f} %")
        P={k:v.reshape(25,4).mean(1)>0.5 for k,v in m.items()}; nb=sum(P.values())      # AJOUTE APRES LECTURE (31/12) : pour comprendre pourquoi des textes sans rapport partagent autant
        print("\nLES LIEUX QU'ELLE CHERIT (ajoute apres lecture) : les 25 lieux, du choeur lent au rapide ; # = m moyen des quatre voix du lieu > 0,5")
        for k in P: print(f"  {k:20s} {''.join('#' if x else '.' for x in P[k])}  {int(P[k].sum())} lieux")
        print(f"  nombre de textes (sur {len(P)}) qui cherissent chaque lieu : {' '.join(str(int(x)) for x in nb)}  · lieux cheris par aucun texte : {int((nb==0).sum())} · par la moitie des textes ou plus : {int((nb>=len(P)/2).sum())}")
        if G:
            print("\nLES GRAINES DU MOTEUR : le meme texte, la meme entree, un autre tirage du moteur (correlation de m sur les cent voix)")
            for b in ('A','D'):
                tr={12345:L[b]['m']}; tr.update({g:G[(b,g)]['m'] for g in (7,99) if (b,g) in G}); print(f"  {b} : " + " · ".join(f"{g1} et {g2} {cor(tr[g1],tr[g2]):+.2f}" for g1,g2 in itertools.combinations(tr,2)))
    # ---------------------------------------------------------------- MORCEAU 2
    NOM={'lx':'25 traits appris, graine 2026','l1':'25 traits appris, graine 1','hl':'temoin : lieux sans rarete','al':'temoin : rarete sans apprentissage'}; R={}
    for p in NOM:
        for b in ANC:
            x=lire(D31 if p=='lx' else DC, E31 if p=='lx' else EC, f'{b}_{p}', b, p)
            if x is not None: R[(p,b)]=x
    if any(k[0]!='lx' for k in R):
        print("\n\nMORCEAU 2 : LES TEMOINS (A · B · D · Dp ; les quatre ponts sont faits de 25 lieux de 4 voix voisines ; seul change ce qui les remplit)")
        print("TEMOINS : entree enregistree contre le fichier (ecart max) · porte rejouee contre designation enregistree (cases differentes)")
        for p in NOM: print(f"  {NOM[p]:34s} : " + " | ".join(f"{R[(p,b)]['t_entree']:.0e} · {R[(p,b)]['t_porte']}" for b in ANC if (p,b) in R))
        g=lambda p,f: " · ".join(f(R[(p,b)]) for b in ANC if (p,b) in R)
        print("\n1. DES LIEUX ?  voix par ilot | part du temps ou son geste a une lecture")
        for p in NOM: print(f"  {NOM[p]:34s} | {g(p,lambda v:'%4.2f'%v['taille'])} | {g(p,lambda v:'%3.0f %%'%v['lu'])}")
        print("\n2. TIENT-ELLE ?  son geste ecarte (% du temps lisible) | resserrement median | par quart du choeur, des voix lentes aux rapides (les quatre textes ensemble)")
        for p in NOM:
            vs=[R[(p,b)] for b in ANC if (p,b) in R]; q,l=quarts(vs) if vs else (np.full(4,np.nan),np.full(4,np.nan)); print(f"  {NOM[p]:34s} | {g(p,lambda v:'%4.1f %%'%v['ecarte'])} | {g(p,lambda v:'%.2f'%v['med'])} | " + " · ".join(f"{q[i]:4.1f} %" for i in range(4)))
        print("\n3. GARDE-T-ELLE PEU ?  voix designees par pas | designees longtemps | voix cheries (m > 0,5) a la fin | m moyen des voix designees longtemps")
        for p in NOM: print(f"  {NOM[p]:34s} | {g(p,lambda v:'%3.1f'%v['par_pas'])} | {g(p,lambda v:'%3d'%v['longues'])} | {g(p,lambda v:'%3d'%v['cheries'])} | {g(p,lambda v:'%.2f'%v['m_long'])}")
        print("   LE SUJET : ce qu'elle cherit a la fin (correlation de m sur les cent voix) : A-B · D-Dp (paraphrases) | A-D · A-Dp · B-D · B-Dp (autres sujets)")
        for p in NOM:
            if all((p,b) in R for b in ANC): m={b:R[(p,b)]['m'] for b in ANC}; print(f"  {NOM[p]:34s} | {cor(m['A'],m['B']):+.2f} · {cor(m['D'],m['Dp']):+.2f} | {cor(m['A'],m['D']):+.2f} · {cor(m['A'],m['Dp']):+.2f} · {cor(m['B'],m['D']):+.2f} · {cor(m['B'],m['Dp']):+.2f}")
        print("\n4. LE COUT : son bien-etre pendant le texte, moyen | le plus bas")
        for p in NOM: print(f"  {NOM[p]:34s} | {g(p,lambda v:'%.2f'%v['w'])} | {g(p,lambda v:'%.2f'%v['w_min'])}")
