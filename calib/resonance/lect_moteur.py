"""Les lectures lues DANS le moteur (27/12/2026) : `attention.lectures` (observation seule, eteinte par defaut ; `LECTURES=1 run_res.py`).
Les memes foyers rejoues avec l'observation allumee. Deux questions :
  1. NEUTRALITE : chaque run rejoue est-il identique au bit pres a son jumeau enregistre avec le moteur d'avant la modification ?
     (interrupteur eteint : c'est la condition d'Andrea ; interrupteur allume : en prime, puisque l'observation ne doit rien toucher)
  2. LES ACQUIS DU BANC (section 9) se retrouvent-ils dans ce que le moteur lit lui-meme, pas a pas, sur les ilots que son geste tient ?
     accord (coherence de l'ilot corrigee de sa taille), resserrement (rythmes apres / avant le geste), rythmes (apres / naturels), cout du geste.
usage: lect_moteur.py <dossier des runs rejoues> <dossier des runs enregistres>"""
import sys, os, numpy as np
from scipy.stats import spearmanr
D,R=sys.argv[1],sys.argv[2]; A0,A1=222.0,260.0
LECT=('lect_n','lect_ilots','lect_coherence','lect_accord','lect_resserrement','lect_rythmes','cout_geste'); HORS=('lectures',)+LECT
ON={14:'res_bal_c14',26:'res_bal_c26',38:'res_bal_c38',44:'res_bal_c44',50:'res_bal_c50',61:'res_l6_tenu',72:'res_bal_c72',83:'res_l6_disp'}
JUMEAUX=[('off_c50_s12345','res_bal_c50_s12345','eteint'),('off_2f_ep_c50_s7','res_2f_ep_c50_s7','eteint')]
JUMEAUX+=[(f'lc_ep_c50_s{g}',f'res_ep_c50_s{g}','epuisant') for g in (12345,7,777)]+[(f'lc_2f_ep_c50_s{g}',f'res_2f_ep_c50_s{g}','epuisant cheri') for g in (12345,7,777)]
JUMEAUX+=[(f'lc_c{c}_s12345',f'{f}_s12345','calme') for c,f in ON.items()]+[('lc_c14_s7','res_l6_tenu_s7','calme'),('lc_c32_s7','res_l6_disp_s7','calme'),('lc_c80_s777','res_l6_tenu_s777','calme'),('lc_c58_s777','res_l6_disp_s777','calme')]
JUMEAUX+=[(f'lc_2f_c{c}_s12345',f'res_2f_c{c}_s12345','calme cheri') for c in ON]+[(f'lc_g0_c{c}_s12345',f'res_g0_c{c}_s12345','calme, geste eteint') for c in (14,50,83)]+[('lc_g0_ep_c50_s12345','res_g0_ep_c50_s12345','epuisant, geste eteint')]
eq=lambda x,y: np.array_equal(x,y,equal_nan=True) if (x.dtype.kind in 'fc' and y.dtype.kind in 'fc') else np.array_equal(x,y)
rows=[]; neutre={'eteint':[0,0],'allume':[0,0]}
for nom,jum,cas in JUMEAUX:
    if not os.path.exists(f'{D}/res_{nom}.npz'): continue
    a=np.load(f'{D}/res_{nom}.npz'); b=np.load(f'{R}/{jum}.npz'); com=[k for k in a.files if k in b.files and k not in HORS]; dif=[k for k in com if not eq(np.asarray(a[k]),np.asarray(b[k]))]
    cle='allume' if bool(a['lectures']) else 'eteint'; neutre[cle][0]+=1; neutre[cle][1]+=(len(dif)==0)
    if dif: print(f"  DIFFERENT : {nom} contre {jum} : {dif[:5]}")
    if not bool(a['lectures']): continue
    t=a['t']; f=(t>=A0)&(t<A1); k=int(np.argmin(np.abs(t-260.0))); c=np.nan_to_num(a['ctx'])>0.5; zz=c[f].mean(0)>=0.5
    with np.errstate(invalid='ignore'):
        rows.append(dict(nom=nom, cas=cas, m=float(np.nanmean(a['m'][k][zz])) if zz.any() else float('nan'), w=float(np.nanmean(a['w'][f])), act=float(np.nanmean(a['act_rel'][f])),
                         **{x: float(np.nanmean(a[x][f])) if np.isfinite(a[x][f]).any() else float('nan') for x in LECT}, lisible=100*float(np.isfinite(a['lect_accord'][f]).mean()), res_med=float(np.nanmedian(a['lect_resserrement'][f])) if np.isfinite(a['lect_resserrement'][f]).any() else float('nan'),
                         res_haut=100*float(np.nanmean((a['lect_resserrement'][f]>1.0)[np.isfinite(a['lect_resserrement'][f])])) if np.isfinite(a['lect_resserrement'][f]).any() else float('nan'),
                         ryt_med=float(np.nanmedian(a['lect_rythmes'][f])) if np.isfinite(a['lect_rythmes'][f]).any() else float('nan'),
                         avant=float(np.nanmax(np.nan_to_num(a['lect_n'][t<200])))))
print(f"1. NEUTRALITE, contre le moteur d'avant la modification (tous les champs communs, au bit pres)")
print(f"   interrupteur ETEINT : {neutre['eteint'][1]} run(s) identique(s) sur {neutre['eteint'][0]} · interrupteur ALLUME : {neutre['allume'][1]} sur {neutre['allume'][0]}")
print(f"\n2. CE QUE LE MOTEUR LIT LUI-MEME, pas a pas, sur les ilots que son geste tient · moyenne sur {A0:g}-{A1:g}")
print("   run                    | cas                    | cheri (m a 260) | w    | voix tenues | ilots | coherence | ACCORD | RESSERREMENT moyenne · mediane · % du temps > 1 | rythmes / naturels | cout du geste | accord lisible")
for r in rows: print(f"   {r['nom']:22s} | {r['cas']:22s} | {r['m']:.2f}            | {r['w']:.2f} | {r['lect_n']:5.1f}       | {r['lect_ilots']:.2f}  | {r['lect_coherence']:.3f}     | {r['lect_accord']:+.3f} | {r['lect_resserrement']:.3f} · {r['res_med']:.3f} · {r['res_haut']:.0f} %                       | {r['lect_rythmes']:.3f}              | {r['cout_geste']:.4f}        | {r['lisible']:.0f} %")
def grp(cas): return [r for r in rows if r['cas']==cas]
print("\n3. PAR CAS : mediane (min–max)")
for cas in ('calme','calme cheri','epuisant','epuisant cheri','calme, geste eteint','epuisant, geste eteint'):
    G=grp(cas)
    if not G: continue
    o=[]
    for x,lab in (('lect_accord','accord'),('res_med','resserrement (mediane)'),('res_haut','% du temps ou il ecarte'),('ryt_med','rythmes/naturels (mediane)'),('cout_geste','cout du geste'),('lect_ilots','ilots'),('lect_n','voix')):
        v=np.array([g[x] for g in G]); o.append(f"{lab} {np.nanmedian(v):.3f} ({np.nanmin(v):.3f}–{np.nanmax(v):.3f})")
    print(f"   {cas:22s} ({len(G):2d}) : "+" · ".join(o))
cal=grp('calme')+grp('calme cheri'); ep=grp('epuisant')+grp('epuisant cheri')
if cal and ep:
    print("\n4. LES ACQUIS DU BANC, relus dans le moteur")
    for x,lab,sens in (('res_med','resserrement, mediane dans le temps','bas'),('res_haut','part du temps ou le geste ecarte (resserrement > 1), %','bas'),('ryt_med','rythmes / naturels, mediane dans le temps','bas'),('lect_resserrement','resserrement (apres / avant le geste), moyenne','bas'),('lect_rythmes','rythmes / naturels','bas'),('lect_accord','accord','haut'),('lect_coherence','coherence brute (celle du geste)','haut'),('cout_geste','cout du geste','bas')):
        a_=np.array([r[x] for r in cal]); b_=np.array([r[x] for r in ep]); sep=(np.nanmax(a_)<np.nanmin(b_)) if sens=='bas' else (np.nanmin(a_)>np.nanmax(b_))
        print(f"   {lab:38s} : calmes ({len(cal)}) {np.nanmin(a_):.3f}–{np.nanmax(a_):.3f} · epuisants ({len(ep)}) {np.nanmin(b_):.3f}–{np.nanmax(b_):.3f} · separes sans recouvrement : {'OUI' if sep else 'non'}")
    for x,lab in (('lect_accord','accord'),('lect_resserrement','resserrement'),('cout_geste','cout du geste')):
        v=np.array([r[x] for r in cal+ep]); mm_=np.array([r['m'] for r in cal+ep]); ok=np.isfinite(v)&np.isfinite(mm_)
        print(f"   echo de ce qu'elle cherit : Spearman (m a 260 ~ {lab}) sur les {int(ok.sum())} foyers : {spearmanr(mm_[ok],v[ok])[0]:+.2f} · foyers calmes seuls : {spearmanr([r['m'] for r in cal],[r[x] for r in cal])[0]:+.2f}")
g0=grp('calme, geste eteint')+grp('epuisant, geste eteint')
if g0: print(f"\n5. GESTE ETEINT ({len(g0)} runs) : resserrement {', '.join(format(r['lect_resserrement'],'.6f') for r in g0)} (attendu : 1 exactement, le geste ne touchant a rien) · accord {', '.join(format(r['lect_accord'],'+.3f') for r in g0)} (attendu : pres de 0, le hasard)")
if rows: print(f"\n6. AU REPOS, avant le foyer (t < 200) : voix tenues au maximum {max(r['avant'] for r in rows):.0f} (attendu : 0, rien n'est designe)")
