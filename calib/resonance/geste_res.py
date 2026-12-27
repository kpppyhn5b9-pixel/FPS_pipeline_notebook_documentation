"""Le temoin « geste eteint » (27/12/2026) : les memes foyers, avec et sans le geste d'attention (K0 = kappa = 0, `GESTE=0 run_res.py`).
Ce que l'entree fait seule, et ce que le geste ajoute : accrochage du lieu, cloche de dispersion, garde, amplitude, activite (le cout),
bien-etre, ce qu'elle cherit, surprise des voix du lieu. Puis le foyer epuisant et la seconde face du bien-etre, avec et sans le geste.
Les sections dont les runs manquent sont sautees. usage: geste_res.py <dossier> [graine du balayage, 12345]"""
import sys, os, numpy as np
from scipy.stats import spearmanr
D=sys.argv[1]; G=int(sys.argv[2]) if len(sys.argv)>2 else 12345; N=100; W=6.0
L=lambda f: np.load(f'{D}/{f}') if os.path.exists(f'{D}/{f}') else None
CH=('A','F','theta','u','act_rel','w','m','m_long','s','ctx','disp','garde')
def ident(a,b,k): return all(np.array_equal(np.asarray(a[c])[k], np.asarray(b[c])[k], equal_nan=True) for c in CH)
def plv(th): return np.abs(np.exp(1j*(th[:,1:]-th[:,:-1])).mean(0))
def lieu(c): return np.exp(-0.5*((np.arange(N)-c)/W)**2)>0.5
T=L(f'res_tem_s{G}.npz'); t=T['t']; foy=(t>=205)&(t<260); rep=(t>=150)&(t<200); k260=int(np.argmin(np.abs(t-260.0))); c0=np.nanmedian(T['disp'][(t>=100)&(t<200)])
ON={14:'res_bal_c14',26:'res_bal_c26',38:'res_bal_c38',44:'res_bal_c44',50:'res_bal_c50',61:'res_l6_tenu',72:'res_bal_c72',83:'res_l6_disp'}
def mesures(d,c):
    zz=lieu(c); pz=zz[1:]&zz[:-1]; p=plv(d['theta'][foy])[pz]; z=np.abs(np.exp(1j*d['theta'][foy][:,zz]).mean(1))
    return dict(acc=100*np.mean(p>0.8), plvm=p.mean(), Z=z.mean(), cloche=np.nanmean(d['disp'][foy])/c0, clmax=np.nanmax(d['disp'][foy])/c0, garde=np.nanmin(d['garde'][foy]),
                A=d['A'][foy][:,zz].mean()/T['A'][foy][:,zz].mean(), act=np.nanmean(d['act_rel'][foy]), w=np.nanmean(d['w'][foy]), m=float(np.nanmean(d['m'][k260][zz])),
                u=np.nanmean(d['u'][foy][:,zz]), F=d['F'][foy][:,zz].std(1).mean(), ctx=(np.nan_to_num(d['ctx'][foy])>0.5).sum(1).mean(), s=np.nanmean(np.nan_to_num(d['s'][foy])[:,zz]))
rows=[]
for c,f in ON.items():
    a=L(f'{f}_s{G}.npz'); b=L(f'res_g0_c{c}_s{G}.npz')
    if a is None or b is None: continue
    rows.append(dict(c=c, f=T['F'][rep][:,lieu(c)].mean(), on=mesures(a,c), off=mesures(b,c), tem=mesures(T,c), avant=ident(a,b,t<200), ctxdiff=int((np.nan_to_num(a['ctx'][foy])!=np.nan_to_num(b['ctx'][foy])).sum()), eteint=bool(b['geste_eteint'])))
if rows:
    print(f"GESTE ETEINT CONTRE GESTE ALLUME · foyer calme (gain 0.5, largeur 6, de 200 a 260), graine {G}, {len(rows)} lieux · fenetre lue : 205-260")
    print(f"temoin de neutralite (avant le foyer, t < 200, {len(CH)} champs identiques au bit pres) : {sum(r['avant'] for r in rows)} sur {len(rows)} · champ geste_eteint ecrit dans les runs : {all(r['eteint'] for r in rows)}")
    print("la porte designe-t-elle pareil ? cases de contexte differentes pendant le foyer (sur 550 pas x 100 voix) : "+" · ".join(f"{r['c']}: {r['ctxdiff']}" for r in rows))
    def tab(titre, k, fmt, tem=True):
        print(f"\n{titre}\n  centre | rythme | "+("temoin sans entree | " if tem else "")+"geste eteint | geste allume")
        for r in rows: print(f"  {r['c']:4d} | {r['f']:.2f} | "+(f"{format(r['tem'][k],fmt)} | " if tem else "")+f"{format(r['off'][k],fmt)} | {format(r['on'][k],fmt)}")
    tab("1. ACCROCHAGE DU LIEU : part des paires de voisines du lieu accrochees (PLV > 0.8), en %", 'acc', '.0f')
    tab("   coherence de groupe |Z| du lieu (moyenne dans le temps)", 'Z', '.2f')
    tab("   dispersion des rythmes dans le lieu (ecart-type entre voix, moyenne dans le temps)", 'F', '.3f')
    tab("2. LA CLOCHE : std(somme O)/racine(N), en multiples de son repos (moyenne pendant le foyer)", 'cloche', '.2f')
    tab("   son maximum pendant le foyer", 'clmax', '.2f')
    tab("   amplitude des voix du lieu / temoin", 'A', '.2f', tem=False)
    tab("   la garde (minimum pendant le foyer)", 'garde', '.2f')
    tab("3. LE COUT : activite relative (moyenne pendant le foyer)", 'act', '.3f')
    tab("   bien-etre w", 'w', '.3f')
    tab("   ce qu'elle cherit sur le lieu a t = 260 (m)", 'm', '.3f', tem=False)
    tab("4. CE QUI EST NEUF POUR ELLE : surprise u des voix du lieu (moyenne pendant le foyer)", 'u', '.3f')
    tab("   saillance s des voix du lieu", 's', '.3f', tem=False)
    f=np.array([r['f'] for r in rows]); col=lambda arm,k: np.array([r[arm][k] for r in rows])
    print("\n5. LE PENCHANT (Spearman avec le rythme du lieu · etendue max/min ou min-max), geste eteint → geste allume")
    for k,nom in (('act','activite'),('m','ce qu\'elle cherit'),('u','surprise du lieu'),('cloche','cloche'),('acc','accrochage')):
        o,a=col('off',k),col('on',k); print(f"  {nom:18s}: {spearmanr(f,o)[0]:+.2f} → {spearmanr(f,a)[0]:+.2f} · {o.min():.3f}–{o.max():.3f} → {a.min():.3f}–{a.max():.3f}")
    print("\n6. LA PART DU GESTE (allume moins eteint, moyenne sur les lieux · min · max)")
    for k,nom in (('acc','accrochage, points de %'),('cloche','cloche, en multiples du repos'),('act','activite'),('w','bien-etre'),('m','ce qu\'elle cherit'),('u','surprise du lieu')):
        dlt=col('on',k)-col('off',k); print(f"  {nom:30s}: {dlt.mean():+.3f} · {dlt.min():+.3f} · {dlt.max():+.3f}   | part de l'entree seule (eteint moins temoin) : {(col('off',k)-col('tem',k)).mean():+.3f}" if k not in ('m',) else f"  {nom:30s}: {dlt.mean():+.3f} · {dlt.min():+.3f} · {dlt.max():+.3f}")
# --- le foyer epuisant et la seconde face
def ecl(d,tt):
    e=np.nan_to_num(d['eclat_etat']); ten=np.nan_to_num(d['eclat_tenue']); f=(tt>=205)&(tt<260); enc=((e==1)|(e==2))[f]; lu=(ten[f]>0)
    return 100*enc.mean(), 100*lu.mean(), (ten[f][lu].mean() if lu.any() else float('nan'))
def bloc(titre, specs):
    out=[]
    for lab,fa,fb,c,g in specs:
        a=L(fa); b=L(fb); Tg=L(f'res_tem_s{g}.npz')
        if a is None or b is None or 'eclat_etat' not in b.files: continue
        tt=a['t']; f=(tt>=205)&(tt<260); k=int(np.argmin(np.abs(tt-260.0))); zz=lieu(c); ea=ecl(a,tt) if 'eclat_etat' in a.files else (float('nan'),)*3; eb=ecl(b,tt)
        out.append(f"  {lab} | activite {np.nanmean(b['act_rel'][f]):.2f} → {np.nanmean(a['act_rel'][f]):.2f} | w {np.nanmean(b['w'][f]):.2f} → {np.nanmean(a['w'][f]):.2f} | m a 260 {np.nanmean(b['m'][k][zz]):.2f} → {np.nanmean(a['m'][k][zz]):.2f} | en eclat {eb[0]:.0f} % → {ea[0]:.0f} % | tenue lue {eb[1]:.0f} % → {ea[1]:.0f} % du foyer, valeur {eb[2]:.2f} → {ea[2]:.2f} | avant le foyer identiques : {'oui' if ident(a,b,tt<200) else 'NON'}")
    if out: print(f"\n{titre}   (chaque case : geste eteint → geste allume)"); print("\n".join(out))
bloc("7. FOYER EPUISANT au centre 50, seconde face ETEINTE", [(f"graine {g:5d}", f'res_ep_c50_s{g}.npz', f'res_g0_ep_c50_s{g}.npz', 50, g) for g in (12345,7,777)])
bloc("8. FOYER EPUISANT au centre 50, seconde face ALLUMEE", [(f"graine {g:5d}", f'res_2f_ep_c50_s{g}.npz', f'res_g0_2f_ep_c50_s{g}.npz', 50, g) for g in (12345,7,777)])
bloc(f"9. FOYER CALME, seconde face ALLUMEE, graine {G}", [(f"centre {c:2d}", f'res_2f_c{c}_s{G}.npz', f'res_g0_2f_c{c}_s{G}.npz', c, G) for c in (14,26,38,44,50,61,72,83)])

# --- les autres graines : les quatre foyers calmes des graines 7 et 777 (lieu tenu / lieu disperse du 26/12)
out=[]
for g,c,nom in ((7,14,'tenu'),(7,32,'disp'),(777,80,'tenu'),(777,58,'disp')):
    a=L(f'res_l6_{nom}_s{g}.npz'); b=L(f'res_g0_c{c}_s{g}.npz'); Tg=L(f'res_tem_s{g}.npz')
    if a is None or b is None: continue
    tt=a['t']; f=(tt>=205)&(tt<260); k=int(np.argmin(np.abs(tt-260.0))); zz=lieu(c); pz=zz[1:]&zz[:-1]; cg=np.nanmedian(Tg['disp'][(tt>=100)&(tt<200)])
    acc=lambda d: 100*np.mean(plv(d['theta'][f])[pz]>0.8)
    out.append(f"  graine {g:3d} centre {c:2d} | avant le foyer identiques : {'oui' if ident(a,b,tt<200) else 'NON'} | cases de contexte differentes : {int((np.nan_to_num(a['ctx'][f])!=np.nan_to_num(b['ctx'][f])).sum())} | accrochage % : temoin {acc(Tg):.0f}, {acc(b):.0f} → {acc(a):.0f} | cloche : temoin {np.nanmean(Tg['disp'][f])/cg:.2f}, {np.nanmean(b['disp'][f])/cg:.2f} → {np.nanmean(a['disp'][f])/cg:.2f} | activite {np.nanmean(b['act_rel'][f]):.3f} → {np.nanmean(a['act_rel'][f]):.3f} | m a 260 {np.nanmean(b['m'][k][zz]):.3f} → {np.nanmean(a['m'][k][zz]):.3f} | surprise du lieu : temoin {np.nanmean(Tg['u'][f][:,zz]):.3f}, {np.nanmean(b['u'][f][:,zz]):.3f} → {np.nanmean(a['u'][f][:,zz]):.3f}")
if out: print("\n10. LES AUTRES GRAINES, foyer calme (chaque case : geste eteint → geste allume)"); print("\n".join(out))

# --- la tenue des eclats et le hasard : eclats.py lit tenue = clip(Rc / R_hab, 0, 1), Rc = coherence locale moyenne des dix porteuses
#     (chacune lit ses deux voisines : |cos((theta_{n+1} - theta_{n-1}) / 2)|), R_hab = son habituel (mediane). Que donnent des phases au hasard ?
rng=np.random.default_rng(0); X=np.abs(np.cos(rng.uniform(0,np.pi,(200000,10)))).mean(1); hab=np.median(X)
print(f"\n11. LA TENUE DES ECLATS PAR LE SEUL HASARD (tirage : dix porteuses aux voisines de phases independantes) : coherence {X.mean():.3f} ± {X.std():.3f}, habituel {hab:.3f} → tenue attendue {np.clip(X/hab,0,1).mean():.3f} en moyenne (mediane {np.median(np.clip(X/hab,0,1)):.2f})")
o=[]
for g in (12345,7,777):
    v=[]
    for nom in (f'res_ep_c50_s{g}.npz', f'res_g0_ep_c50_s{g}.npz'):
        d=L(nom)
        if d is None or 'eclat_tenue' not in d.files: v.append(float('nan')); continue
        tt=d['t']; ten=np.nan_to_num(d['eclat_tenue'])[(tt>=205)&(tt<260)]; v.append(ten[ten>0].mean() if (ten>0).any() else float('nan'))
    o.append(f"graine {g} : {v[1]:.3f} → {v[0]:.3f}")
print("    tenue lue pendant le foyer epuisant (geste eteint → geste allume) : "+" · ".join(o))
