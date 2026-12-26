"""Question 4 : dans les runs enregistres avec stimulus, que font sigma_Rloc et la garde pendant t = 200..260,
compares au temoin de la meme graine ? Lecture hors ligne des theta enregistres, fonctions du moteur.
usage : python3 q4_stimulus.py           (ecrit q4_stimulus.txt a cote)"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import numpy as np
from lib_garde import build_neigh, rloc_series, replay_guard, load

neigh, _, _ = build_neigh(12345)
lines = []; P = lines.append
cache = {}
def lit(nm):
    if nm not in cache:
        d = load(nm); t = d['t']; R = rloc_series(d['theta'], neigh); sig = R.std(axis=1); g, ref, _ = replay_guard(t, sig)
        cache[nm] = dict(d=d, t=t, R=R, sig=sig, ref=ref, g=g)
    return cache[nm]

def plv(th, lag):
    return np.abs(np.exp(1j * (th[:, :-lag] - th[:, lag:])).mean(axis=0))

runs = [('l6_tenu_s12345', 12345), ('l6_disp_s12345', 12345), ('bal_c14_s12345', 12345), ('bal_c26_s12345', 12345), ('bal_c38_s12345', 12345),
        ('bal_c44_s12345', 12345), ('bal_c50_s12345', 12345), ('bal_c72_s12345', 12345), ('ep_c50_s12345', 12345),
        ('l6_tenu_s7', 7), ('l6_disp_s7', 7), ('ep_c50_s7', 7), ('l6_tenu_s777', 777), ('l6_disp_s777', 777), ('ep_c50_s777', 777)]
P("Fenetre du stimulus : t dans [200, 260). 'x repos' = sigma_Rloc / reference de la garde (mediane sur [40,60) de la graine).")
P("TABLE 4a — sigma_Rloc et garde pendant le stimulus, contre le temoin de la meme graine sur les memes pas")
P("run | cond | centre | sigma x repos, moyenne : run / temoin | difference appariee run - temoin (moyenne ± ecart-type sur les 600 pas) | sigma x repos, minimum : run / temoin | pas sous 0.85 : run / temoin | garde minimum : rejouee / journalisee | "
  "sigma x repos sur [230,260) : run / temoin")
rows = []
for nm, seed in runs:
    r = lit(nm); w = lit(f'tem_s{seed}'); t = r['t']; m = (t >= 200) & (t < 260); m2 = (t >= 230) & (t < 260)
    a = r['sig'][m] / r['ref']; b = w['sig'][m] / w['ref']; dd = a - b
    pre = float(np.max(np.abs(r['d']['theta'][t < 200] - w['d']['theta'][t < 200])))
    d = r['d']; s = d['s'][m]; ndes = (s > 0.05).sum(axis=1); nfort = (s > 0.5).sum(axis=1)
    th = d['theta'][m2]; thw = w['d']['theta'][m2]
    p1 = plv(th, 1); p1w = plv(thw, 1); Rm = r['R'][m2].mean(axis=0); Rmw = w['R'][m2].mean(axis=0)
    c = float(d['centre']); lieu = np.arange(100)[(np.abs(np.arange(100) - c) <= 6)]
    des = (d['s'][m] > 0.05).mean(axis=0) > 0.5                                  # voix designees plus de la moitie du temps
    rows.append(dict(nm=nm, seed=seed, cond=str(d['cond']), c=c, da=float(dd.mean()), a=float(a.mean()), b=float(b.mean()), amin=float(a.min()), ndes=float(ndes.mean()), nfort=float(nfort.mean()),
                     npair=int((p1 > 0.8).sum()), npairw=int((p1w > 0.8).sum()), nR=int((Rm[:99] > 0.9).sum()), nRw=int((Rmw[:99] > 0.9).sum()),
                     Rlieu=float(r['R'][m2][:, lieu].mean()), Rlieuw=float(w['R'][m2][:, lieu].mean()), Rdes=float(r['R'][m2][:, des].mean()) if des.any() else np.nan,
                     Rdesw=float(w['R'][m2][:, des].mean()) if des.any() else np.nan, ndesv=int(des.sum()),
                     mu=float(r['R'][m].mean()), muw=float(w['R'][m].mean()), pre=pre, post=float((r['sig'][t >= 260] / r['ref']).mean()), postw=float((w['sig'][t >= 260] / w['ref']).mean()),
                     postmin=float((r['sig'][t >= 260] / r['ref']).min())))
    P(f"{nm:16s} | {str(d['cond']):8s} | {c:4.0f} | {a.mean():.4f} / {b.mean():.4f} | {dd.mean():+.4f} ± {dd.std():.4f} | {a.min():.4f} / {b.min():.4f} | {int((a < 0.85).sum())} / {int((b < 0.85).sum())} | "
      f"{r['g'][m].min():.3f} / {np.nanmin(d['garde'][m]):.3f} | {(r['sig'][m2] / r['ref']).mean():.4f} / {(w['sig'][m2] / w['ref']).mean():.4f}")
P("\nTABLE 4b — ce que le geste fait la ou il agit, et ce que sigma en voit (fenetre [230, 260) pour les accrochages)")
P("run | centre | voix designees (s > 0.05, moyenne) | voix a s > 0.5 (moyenne) | paires de voisines accrochees (PLV > 0.8) dans tout le choeur : run / temoin | voix dont les deux voisines restent alignees (Rloc moyen > 0.9) : run / temoin | "
  "Rloc moyen des voix designees plus de la moitie du temps (nombre) : run / temoin | Rloc moyen du lieu (centre ± 6) : run / temoin | mu_Rloc du choeur [200,260) : run / temoin | difference appariee de sigma x repos | "
  "apres le stimulus [260,340) sigma x repos moyenne run / temoin, minimum run")
for x in rows:
    P(f"{x['nm']:16s} | {x['c']:4.0f} | {x['ndes']:5.1f} | {x['nfort']:4.1f} | {x['npair']:2d} / {x['npairw']:2d} | {x['nR']:2d} / {x['nRw']:2d} | {x['Rdes']:.3f} ({x['ndesv']}) / {x['Rdesw']:.3f} | {x['Rlieu']:.3f} / {x['Rlieuw']:.3f} | "
      f"{x['mu']:.3f} / {x['muw']:.3f} | {x['da']:+.4f} | {x['post']:.4f} / {x['postw']:.4f}, min {x['postmin']:.4f}")
P(f"\nidentite au temoin avant t = 200 (ecart max de theta, tous runs) : {max(x['pre'] for x in rows):.3e}")

def spearman(u, v):
    ru = np.argsort(np.argsort(u)).astype(float); rv = np.argsort(np.argsort(v)).astype(float); return float(np.corrcoef(ru, rv)[0, 1])
F = [x for x in rows if x['cond'] == 'foyer' and x['seed'] == 12345]
P(f"\nSur les {len(F)} foyers calmes de la graine 12345 (centres {', '.join('%d' % x['c'] for x in F)}) — Spearman, petit echantillon, a lire comme une indication :")
da = [x['da'] for x in F]
for lab, key in (('centre', 'c'), ('voix designees', 'ndes'), ('paires accrochees (run - temoin)', None), ('voix a deux voisines alignees (run - temoin)', None), ('gain de Rloc des voix designees', None)):
    v = [x[key] for x in F] if key else ([x['npair'] - x['npairw'] for x in F] if 'paires' in lab else [x['nR'] - x['nRw'] for x in F] if 'alignees' in lab else [x['Rdes'] - x['Rdesw'] for x in F])
    P(f"   difference appariee de sigma ~ {lab} : {spearman(da, v):+.2f}   (valeurs : {', '.join(('%.2f' % q) if isinstance(q, float) else str(q) for q in v)})")
A = rows
P(f"Sur les {len(A)} runs (3 graines, foyers calmes et epuisants) : difference appariee de sigma x repos : moyenne {np.mean([x['da'] for x in A]):+.4f}, de {min(x['da'] for x in A):+.4f} a {max(x['da'] for x in A):+.4f} ; "
  f"Spearman avec les paires accrochees en plus : {spearman([x['da'] for x in A], [x['npair'] - x['npairw'] for x in A]):+.2f} ; avec les voix a deux voisines alignees en plus : {spearman([x['da'] for x in A], [x['nR'] - x['nRw'] for x in A]):+.2f}")

# bruit de fond : de combien deux fenetres de 600 pas du TEMOIN different-elles entre elles ?
P("\nBruit de fond du temoin : moyenne de sigma x repos par fenetre de 60 u.t. (600 pas), et ecart-type entre ces fenetres")
for seed in (12345, 7, 777):
    w = lit(f'tem_s{seed}'); x = w['sig'] / w['ref']; t = w['t']
    wins = [(60, 120), (100, 160), (140, 200), (200, 260), (260, 320), (280, 340)]
    mm = [float(x[(t >= a) & (t < b)].mean()) for a, b in wins]
    P(f"   graine {seed} : " + ' · '.join(f"[{a},{b}) {v:.4f}" for (a, b), v in zip(wins, mm)) + f"  | ecart-type entre fenetres {np.std(mm):.4f} | ecart-type pas a pas sur t >= 60 : {x[t >= 60].std():.4f} | minimum {x[t >= 60].min():.4f} a t = {t[t >= 60][np.argmin(x[t >= 60])]:.1f}")
open((_OUT + '/q4_stimulus.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
