"""Le signal « ce que je tiens se laisse-t-il tenir » pendant l'ecoute de TEXTES (27/12/2026).
Ecoutes faites avec `ecoute_lect.py` (le banc `relire_npz.py` tel quel, observation `attention.lectures` allumee en memoire), textes de `calib/textes_sens/`.
  0. NEUTRALITE sur le chemin des textes : moteur d'avant contre moteur modifie interrupteur eteint ; interrupteur allume contre eteint (au bit pres).
  1. Par texte : que tient-elle, et son geste rassemble-t-il ou ecarte-t-il les rythmes ?
  2. Dans un texte : le signal varie-t-il d'un passage a l'autre (blocs de 24 tokens), et suit-il le cout (l'activite) ou dit-il autre chose ?
  3. Le meme texte, mots en ordre (A_base) et mots melanges (E_melange).
Attente ecrite avant de lire : le texte melange se laisse moins tenir que le texte en ordre (le geste y ecarte plus souvent).
usage: textes_lect.py <dossier des ecoutes>"""
import sys, os, numpy as np
from scipy.stats import spearmanr
D=sys.argv[1]; L=lambda n: np.load(f'{D}/{n}.npz', allow_pickle=True) if os.path.exists(f'{D}/{n}.npz') else None
eq=lambda x,y: (x.shape==y.shape) and (np.array_equal(x,y,equal_nan=True) if (x.dtype.kind in 'fc' and y.dtype.kind in 'fc') else np.array_equal(x,y))
NOUV=('lect_n','lect_ilots','lect_coherence','lect_accord','lect_resserrement','lect_rythmes','cout_geste')
def cmp(a,b,lab):
    if a is None or b is None: return
    com=[k for k in a.files if k in b.files and k not in NOUV]; dif=[k for k in com if not eq(np.asarray(a[k]),np.asarray(b[k]))]
    print(f"   {lab} : {len(com)} champs communs, differents : {len(dif)} {dif[:5]} → {'PASS' if not dif else 'FAIL'}")
print("0. NEUTRALITE sur le chemin des textes (A_base, une ecoute complete)")
cmp(L('avant_A'), L('eteint_A'), "moteur d'avant la modification contre moteur modifie, interrupteur eteint")
cmp(L('eteint_A'), L('A'), "moteur modifie : interrupteur eteint contre interrupteur allume")
NOMS=[('A_v0','pont d\'origine, A_base'),('E_v0','pont d\'origine, E_melange'),('A_v6','pont a directions VOISINES, A_base'),('E_v6','pont a directions VOISINES, E_melange'),('D_v6','pont a directions VOISINES, D_autre'),('H_v6','pont a directions VOISINES, H_theoreme'),
      ('A_k24','tempo lent k = 24, A_base'),('E_k24','tempo lent k = 24, E_melange'),('A_k48','tempo tres lent k = 48, A_base'),('E_k48','tempo tres lent k = 48, E_melange'),
      ('A','A_base : le texte en ordre'),('E','E_melange : les memes mots melanges'),('B','B_paraphrase'),('C','C_retournement'),('D','D_autre'),('Dp','Dp_paraphrase_D'),('H','H_theoreme'),('A_s7','A_base, graine 7'),('E_s7','E_melange, graine 7'),('D_s7','D_autre, graine 7')]
BL=24; rows={}
print("\n1. PAR TEXTE, pendant le texte · « ecarte » : part du temps lisible ou le geste ecarte les rythmes (reperes des foyers : calme 0 a 13 %, epuisant 74 a 91 %)")
print("   ecoute                               | tokens | quelque chose est tenu | voix tenues | ilots (taille)           | accord | resserrement (mediane) | ECARTE | activite | w    | m max en fin de texte")
for n,lab in NOMS:
    d=L(n)
    if d is None or 'lect_resserrement' not in d.files: continue
    te=(d['passe']==1) if 'passe' in d.files else (d['tok']>=0); k=int(d['k']); r=d['lect_resserrement'][te]; ok=np.isfinite(r); nt=int(d['tok'][te].max())+1; fin=np.nonzero(te)[0][-1]
    act=d['activite_rel'][te] if 'activite_rel' in d.files else d['act'][te]; w=d['w'][te] if 'w' in d.files else np.full(te.sum(),np.nan)
    with np.errstate(invalid='ignore'):
        R=dict(lab=lab, nt=nt, tenu=100*float((np.nan_to_num(d['lect_n'][te])>0).mean()), voix=float(np.nanmean(d['lect_n'][te])), ilots=float(np.nanmean(np.where(d['lect_n'][te]>0,d['lect_ilots'][te],np.nan))),
               accord=float(np.nanmean(d['lect_accord'][te])), res=float(np.nanmedian(r[ok])) if ok.any() else float('nan'), ecarte=100*float(np.mean(r[ok]>1.0)) if ok.any() else float('nan'), lis=100*float(ok.mean()),
               act=float(np.nanmean(act)), w=float(np.nanmean(w)), m=float(np.nanmax(d['m'][fin])))
        # par blocs de 24 tokens
        tok=d['tok'][te]; nb=nt//BL; eb=[]; ab=[]; ib=[]; tb=[]
        for b in range(nb):
            mb=(tok>=b*BL)&(tok<(b+1)*BL); rb=r[mb]; okb=np.isfinite(rb)
            eb.append(100*float(np.mean(rb[okb]>1.0)) if okb.sum()>=20 else np.nan); ab.append(float(np.nanmean(act[mb])) if np.isfinite(act[mb]).any() else np.nan); ib.append(float(np.nanmean(d['lect_ilots'][te][mb]))); tb.append(100*float(okb.mean()))
        R.update(eb=np.array(eb), ab=np.array(ab), ib=np.array(ib), tb=np.array(tb))
    rows[n]=R
    print(f"   {lab:36s} | {nt:4d}   | {R['tenu']:3.0f} % du temps        | {R['voix']:4.1f}        | {R['ilots']:4.1f} ({R['voix']/max(R['ilots'],1e-9):.1f} voix par ilot) | {R['accord']:+.2f}  | {R['res']:.2f}                   | {R['ecarte']:3.0f} %  | {R['act']:.2f}     | {R['w']:.2f} | {R['m']:.2f}")
print(f"\n2. DANS UN TEXTE, par blocs de {BL} tokens : part du temps ou le geste ecarte, bloc par bloc · puis son lien avec le cout du bloc")
for n,R in rows.items():
    ok=np.isfinite(R['eb'])&np.isfinite(R['ab'])
    sp=spearmanr(R['eb'][ok],R['ab'][ok])[0] if ok.sum()>=5 else float('nan'); si=spearmanr(R['eb'][ok],R['ib'][ok])[0] if ok.sum()>=5 else float('nan')
    print(f"   {R['lab']:36s} | ecarte : {' '.join(('  .' if not np.isfinite(x) else format(x,'3.0f')) for x in R['eb'])} | min–max {np.nanmin(R['eb']):.0f}–{np.nanmax(R['eb']):.0f} % | Spearman avec l'activite du bloc {sp:+.2f} ({int(ok.sum())} blocs) · avec le nombre d'ilots {si:+.2f}")
print("\n3. LE MEME TEXTE, EN ORDRE ET MELANGE")
for a,e in (('A','E'),('A_s7','E_s7'),('A_v0','E_v0'),('A_v6','E_v6'),('A_k24','E_k24'),('A_k48','E_k48')):
    if a in rows and e in rows:
        A,E=rows[a],rows[e]; print(f"   {A['lab']:26s} → melange : ecarte {A['ecarte']:.0f} % → {E['ecarte']:.0f} % · resserrement {A['res']:.2f} → {E['res']:.2f} · accord {A['accord']:+.2f} → {E['accord']:+.2f} · ilots {A['ilots']:.1f} → {E['ilots']:.1f} · tenu {A['tenu']:.0f} % → {E['tenu']:.0f} % du temps · activite {A['act']:.2f} → {E['act']:.2f} · w {A['w']:.2f} → {E['w']:.2f}")

print("\n4. LE TEMPO (pas par token) : le meme texte ecoute plus lentement, pont d'aujourd'hui")
for txt,lab in (('A','A_base'),('E','E_melange')):
    o=[]
    for k,n in ((12,txt),(24,txt+'_k24'),(48,txt+'_k48')):
        if n in rows:
            d=L(n); te=(d['passe']==1); c=np.nan_to_num(d['ctx'][te])>0.5 if 'ctx' in d.files else None
            o.append(f"k = {k} : ecarte {rows[n]['ecarte']:.0f} %, resserrement {rows[n]['res']:.2f}, ilots {rows[n]['ilots']:.1f}, accord {rows[n]['accord']:+.2f}, activite {rows[n]['act']:.2f}, m max {rows[n]['m']:.2f}"+(f", voix designees par la porte {c.sum(1).mean():.1f}" if c is not None else ''))
    if o: print(f"   {lab:10s} | "+" || ".join(o))

print("\n5. CE QUE LE TEXTE DONNE AUX VOIX, d'un token au suivant (correlation entre l'entree d'un token et celle du token i + lag ; part des voix hautes qui le restent)")
for n,lab in (('A','A_base'),('E','E_melange'),('D','D_autre'),('H','H_theoreme')):
    d=L(n)
    if d is None: continue
    I=d['I_tok']; o=[f"lag {lag} : {np.mean([np.corrcoef(I[i],I[i+lag])[0,1] for i in range(len(I)-lag)]):+.2f}" for lag in (1,2,4,8)]; haut=I>0.25
    print(f"   {lab:10s} | {' · '.join(o)} | voix hautes qui le restent au token suivant : {100*(haut[:-1]&haut[1:]).sum()/max(haut[:-1].sum(),1):.0f} % (hasard {100*haut.mean():.0f} %)")
print("   reperes : un token dure 1.2 u.t. a k = 12 ; la porte lisse l'entree sur 5 u.t. ; les foyers des bancs durent 60 u.t.")

# --- (27/12) la sonde de l'idee d'Andrea : la scene lente a l'entree, seule puis avec les directions voisines du pont
print("\n6. LA SCENE LENTE A L'ENTREE (sonde, k = 12) : au lieu du mot a mot, ce qui reste du texte (filtre tau en u.t.), remis a l'echelle du pont")
print("   pari ecrit avant de lire (message a Andrea, 22:55) : la scene fait rassembler le geste (comme le tempo lent) ; les ilots restent des miettes tant que les directions du pont sont au hasard")
def ligne(n, lab):
    d=L(n)
    if d is None or 'lect_resserrement' not in d.files: return None
    te=(d['passe']==1); r=d['lect_resserrement'][te]; ok=np.isfinite(r); c=np.nan_to_num(d['ctx'][te])>0.5; I=d['I_tok']; haut=I>0.25
    with np.errstate(invalid='ignore'):
        v=float(np.nanmean(d['lect_n'][te])); il=float(np.nanmean(np.where(d['lect_n'][te]>0,d['lect_ilots'][te],np.nan)))
        R=dict(voix=v, ilots=il, taille=v/max(il,1e-9), hasard=1.0/max(1.0-v/100.0,1e-9), accord=float(np.nanmean(d['lect_accord'][te])), res=float(np.nanmedian(r[ok])) if ok.any() else float('nan'),
               ecarte=100*float(np.mean(r[ok]>1.0)) if ok.any() else float('nan'), porte=float(c.sum(1).mean()), reste=100*float((haut[:-1]&haut[1:]).sum()/max(haut[:-1].sum(),1)), act=float(np.nanmean(d['activite_rel'][te] if 'activite_rel' in d.files else d['act'][te])), m=float(np.nanmax(d['m'][np.nonzero(te)[0][-1]])))
    print(f"   {lab:44s} | voix hautes qui le restent au token suivant {R['reste']:3.0f} % | porte {R['porte']:4.1f} voix par pas | tenues {R['voix']:4.1f} en {R['ilots']:4.1f} ilots : {R['taille']:.1f} voix par ilot (le hasard donnerait {R['hasard']:.1f}) | accord {R['accord']:+.2f} | resserrement {R['res']:.2f} | ECARTE {R['ecarte']:3.0f} % | activite {R['act']:.2f} | m max {R['m']:.2f}")
    return R
for n,lab in (('A','mot a mot, directions au hasard, A_base'),('E','mot a mot, directions au hasard, E_melange'),('A_sc10','scene tau 10, directions au hasard, A_base'),('A_sc40','SCENE tau 40, directions au hasard, A_base'),('E_sc40','SCENE tau 40, directions au hasard, E_melange'),
              ('A_v6','mot a mot, directions VOISINES, A_base'),('E_v6','mot a mot, directions VOISINES, E_melange'),('A_sc40v6','SCENE tau 40 + directions VOISINES, A_base'),('E_sc40v6','SCENE tau 40 + directions VOISINES, E_melange'),('D_sc40v6','SCENE tau 40 + directions VOISINES, D_autre'),
              ('A_k48','mot a mot, tempo k = 48, A_base')): ligne(n, lab)
print("   reperes des foyers : calme 1 a 3 ilots, le geste ecarte 0 a 13 % ; epuisant 5 a 6 ilots, 74 a 91 %")

# --- (27/12, 23 h 30) question d'Andrea : le tempo regle par gamma ferait-il mieux que la scene pour « ne pas tout cherir » ?
print("\n7. CE QU'ELLE CHERIT A LA FIN DU TEXTE, selon le tempo et selon la scene · et ce que la porte a designe assez longtemps (au moins 5 u.t. en tout)")
for n,lab in (('A','mot a mot k = 12, A'),('E','mot a mot k = 12, E'),('A_k24','k = 24, A'),('E_k24','k = 24, E'),('A_k48','k = 48, A'),('E_k48','k = 48, E'),('A_sc10','scene tau 10, A'),('A_sc40','scene tau 40, A'),('E_sc40','scene tau 40, E'),('A_sc40v6','scene + voisines, A'),('E_sc40v6','scene + voisines, E')):
    d=L(n)
    if d is None or 'ctx' not in d.files: continue
    te=d['passe']==1; idx=np.nonzero(te)[0]; m=d['m'][idx[-1]]; c=np.nan_to_num(d['ctx'][te])>0.5; r=d['lect_resserrement'][te]; ok=np.isfinite(r); q=[int((d['m'][idx[int(x*len(idx))-1]]>0.5).sum()) for x in (0.25,0.5,0.75,1.0)]
    print(f"   {lab:22s} | le geste ecarte {100*np.mean(r[ok]>1):3.0f} % | voix cheries a plus de 0.5 : {int((m>0.5).sum()):3d} (au fil du texte, par quarts : {q}) · a plus de 0.1 : {int((m>0.1).sum()):3d} | designees au moins 5 u.t. en tout : {int((c.sum(0)*float(d['dt'])>=5).sum()):3d} | w moyen {np.nanmean(d['w'][te]):.2f} | duree du texte {len(idx)*float(d['dt']):.0f} u.t.")
