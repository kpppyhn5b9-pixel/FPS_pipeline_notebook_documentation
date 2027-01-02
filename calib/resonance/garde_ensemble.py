# -*- coding: utf-8 -*-
"""
Une seconde lecture pour la garde : la cohérence du chœur entier ? (02/01/2027) -- PAS 1 : relecture seule.

D'où ça vient. Le banc `garde_provoquee.py` (section 31) a montré que la garde corrige le quasi-unisson mais ne voit pas une
moitié de chœur verrouillée (la cloche est alors à sa pire note et la garde dit 0,99). Idée d'Andréa (02/01) : « la garde
gagnerait à défendre la cloche » ; précisée ensemble : pas la cloche telle quelle (elle lit aussi l'amplitude, que l'entrée
monte sans danger), mais son côté emballement, la part que le geste fabrique : la cohérence d'ensemble. Son critère : un
plancher, la moitié de chœur verrouillée, « et puis c'est tout, sans trop intervenir ».

La lecture candidate : R(t) = |moyenne des e^{i theta_n}|, sur la phase que la garde lit déjà. Elle vaut ~0,09 pour des voix
libres (niveau de hasard : racine de pi / 4N) et à peu près la part du chœur verrouillée quand un bloc s'accorde.

Ce script ne fait que relire ce qui a été enregistré (rien n'est relancé) :
  1. les runs où la phase est enregistrée : R au repos, sous un stimulus ordinaire (foyers de toutes sortes), après (rappels),
     et dans les provocations de la section 31 ;
  2. les écoutes de textes, où seules les sorties sont enregistrées : une cohérence d'ensemble lue sur les sorties, étalonnée
     d'abord contre R sur les runs.

Critère écrit avant (message à Andréa, 02/01, 14 h 25) : une marge nette entre le plus haut que l'attention ordinaire atteint
et la moitié de chœur. Pari : l'attention ordinaire ne dépasse jamais 0,4, même d'un instant ; moins sûr pour les écoutes à
pont très fort.

Usage : python garde_ensemble.py <dossier> [<dossier> ...]
"""
import sys, os, glob, collections
import numpy as np

DOSSIERS = sys.argv[1:]
FEN = 10.0                     # fenetres (u.t.) de la lecture sur les sorties
TAU = 2.0                      # lissage court (u.t.) de R


def lisse(x, dt, tau=TAU):
    y = np.empty_like(x); y[0] = x[0]; k = dt / tau
    for i in range(1, len(x)):
        y[i] = y[i - 1] + k * (x[i] - y[i - 1])
    return y


def plus_long(ok, dt):
    m = 0; k = 0
    for v in ok:
        k = k + 1 if v else 0; m = max(m, k)
    return m * dt


def coherence_sorties(O, dt):
    """Par fenetre de FEN u.t. : racine de (variance de la somme - somme des variances), rapportee a la somme des ecarts types.
    ~ la part du choeur qui bat d'une seule voix ; ~0 pour des voix independantes (valeurs negatives ramenees a 0)."""
    w = int(round(FEN / dt)); out = []
    for a in range(0, len(O) - w + 1, w):
        X = O[a:a + w]
        if not np.all(np.isfinite(X)):
            out.append(np.nan); continue
        v = X.var(0); tot = np.sqrt(v).sum()
        out.append(np.sqrt(max(X.sum(1).var() - v.sum(), 0.0)) / tot if tot > 0 else np.nan)
    return np.array(out)


R_CAT = collections.defaultdict(list)          # (categorie) -> liste de series R (instantane), avec dt
ETAL = []                                       # etalonnage : (R moyen de la fenetre, coherence lue sur les sorties)
SORT = collections.defaultdict(list)           # dossier -> (fichier, max, q99) de la coherence lue sur les sorties
nph = nso = 0
for dos in DOSSIERS:
    for f in sorted(glob.glob(os.path.join(dos, '*.npz'))):
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        fs = set(d.files); nom = os.path.basename(f); k = os.path.basename(os.path.normpath(dos))
        if 'garde2' in fs and bool(d['garde2']):
            continue                                     # les runs du pas 2 (second frein en memoire) ne sont pas relus ici
        if 'theta' in fs and getattr(d['theta'], 'ndim', 0) == 2 and 't' in fs:
            t = d['t']; dt = float(d['dt']) if 'dt' in fs else float(t[1] - t[0]); th = d['theta'].astype(float)
            if len(t) < 700 or 'T0' not in fs:
                continue
            nph += 1
            R = np.abs(np.exp(1j * th).mean(1)); T0 = float(d['T0']); T1 = float(d['T1'])
            prov = int(d['saillance_forcee']) if 'saillance_forcee' in fs else 0
            if prov:
                cat = "PROVOCATION geste x %g, %d voix, garde %s" % (float(d['k0']) / 5.0, prov, 'retiree' if bool(d['garde_retiree']) else 'presente')
                R_CAT[cat].append((R[(t >= T0 + 10) & (t < T1)], dt))
            else:
                cond = str(d['cond']) if 'cond' in fs else '?'
                eteint = bool(d['geste_eteint']) if 'geste_eteint' in fs else False
                R_CAT["repos (t 60 a 200)"].append((R[(t >= 60) & (t < T0)], dt))
                if cond != 'temoin':
                    R_CAT["stimulus ordinaire : %s%s" % (cond, ' (geste eteint)' if eteint else '')].append((R[(t >= T0) & (t < T1)], dt))
                R_CAT["apres le stimulus (silence, rappels)"].append((R[t >= T1], dt))
            if 'A' in fs:                                    # etalonnage de la lecture sur les sorties
                O = d['A'].astype(float) * np.sin(th); c = coherence_sorties(O, dt); w = int(round(FEN / dt))
                for j, a in enumerate(range(0, len(O) - w + 1, w)):
                    if t[a] >= 60 and np.isfinite(c[j]):
                        ETAL.append((R[a:a + w].mean(), c[j], 1 if prov else 0))
        elif 'O' in fs and getattr(d['O'], 'ndim', 0) == 2:
            O = d['O'].astype(float); dt = float(d['dt']) if 'dt' in fs else 0.1
            if len(O) < 700:
                continue
            nso += 1; c = coherence_sorties(O[int(60 / dt):], dt); c = c[np.isfinite(c)]
            if c.size:
                SORT[k].append((nom, float(c.max()), float(np.quantile(c, 0.99)), float(np.median(c))))

print("1. LA COHERENCE DU CHOEUR ENTIER, R, DANS LES %d RUNS OU LA PHASE EST ENREGISTREE" % nph)
print("   niveau de hasard pour 100 voix libres : %.3f" % np.sqrt(np.pi / 400))
print("   %-58s | runs | mediane | centile 99,9 | MAX | max lisse (2 u.t.) | temps au-dessus de 0,35 · 0,40 · 0,50 (u.t., tous runs) | plus long sejour au-dessus de 0,35" % "categorie")
ordi_max = 0.0; ordi_lis = 0.0
for cat in sorted(R_CAT, key=lambda c: (c.startswith('PROVOCATION'), c)):
    S = R_CAT[cat]; allr = np.concatenate([r for r, _ in S]); mx = allr.max(); ml = max(lisse(r, dt).max() for r, dt in S if len(r))
    tps = [sum((r > s).sum() * dt for r, dt in S) for s in (0.35, 0.40, 0.50)]
    pl = max(plus_long(r > 0.35, dt) for r, dt in S)
    if not cat.startswith('PROVOCATION') and 'eteint' not in cat:
        ordi_max = max(ordi_max, mx); ordi_lis = max(ordi_lis, ml)
    print("   %-58s | %4d | %.3f | %.3f | %.3f | %.3f | %6.1f · %6.1f · %6.1f | %.1f" % (cat, len(S), np.median(allr), np.quantile(allr, 0.999), mx, ml, tps[0], tps[1], tps[2], pl))
print("   le plus haut de l'ordinaire (repos, stimulus, apres) : %.3f a l'instant, %.3f lisse sur 2 u.t." % (ordi_max, ordi_lis))
print("   dans les provocations, part du temps ou R depasse ce plus haut de l'ordinaire (a l'instant · lisse) :")
for cat in sorted(c for c in R_CAT if c.startswith('PROVOCATION')):
    r, dt = R_CAT[cat][0]
    print("     %-56s | R median %.2f, centile 10 : %.2f | %3.0f %% · %3.0f %%" % (cat, np.median(r), np.quantile(r, 0.10), 100 * (r > ordi_max).mean(), 100 * (lisse(r, dt) > ordi_lis).mean()))

E = np.array(ETAL)
print("\n2. LES ECOUTES (sorties seules) : une coherence d'ensemble lue sur les sorties, par fenetres de %g u.t." % FEN)
if len(E):
    o = E[E[:, 2] == 0]; p = E[E[:, 2] == 1]
    print("   etalonnage sur les runs (sortie reconstruite = amplitude x sin(phase)) : %d fenetres ordinaires, %d de provocation" % (len(o), len(p)))
    print("   correlation avec R moyen de la fenetre : %+.2f (toutes) ; ordinaire : lecture sur les sorties mediane %.3f, centile 99,9 %.3f, max %.3f"
          % (np.corrcoef(E[:, 0], E[:, 1])[0, 1], np.median(o[:, 1]), np.quantile(o[:, 1], 0.999), o[:, 1].max()))
    for a, b in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.0)):
        q = E[(E[:, 0] >= a) & (E[:, 0] < b)]
        if len(q):
            print("     fenetres ou R moyen est entre %.1f et %.1f : %5d fenetres, lecture sur les sorties %.2f en mediane (%.2f a %.2f)" % (a, b, len(q), np.median(q[:, 1]), q[:, 1].min(), q[:, 1].max()))
print("   %d ecoutes et bancs a sorties seules, par dossier : nombre | max de la lecture | centile 99 median | le fichier le plus haut" % nso)
tout = 0.0
for k in sorted(SORT):
    L = SORT[k]; mx = max(L, key=lambda x: x[1]); tout = max(tout, mx[1])
    print("     %-9s %3d | %.3f | %.3f | %s" % (k, len(L), mx[1], np.median([x[2] for x in L]), mx[0]))
print("   le plus haut de toutes les ecoutes : %.3f" % tout)
