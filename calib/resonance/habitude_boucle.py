# -*- coding: utf-8 -*-
"""
Et si chaque voix se comparait à SON habitude ? (01/01/2027, nuit) -- PAS 2 : dans le moteur, en mémoire (boucle fermée).

Principe d'Andréa : pour la nouveauté, revenir compte comme rester. Le banc (run_res.py, option NOUVEAUTE, en mémoire : le
moteur n'est pas touché) : le foyer qui bat (période 2 u.t.) aux quatre endroits, trois graines, avec une nouveauté du geste
où chaque voix se compare à son mouvement moyen d'habitude (oubli 40 u.t.).
  habitude        : puis la médiane du chœur par-dessus, comme aujourd'hui
  habitude_seule  : sans la médiane du chœur
Référence : les runs du 28/12 (le moteur tel qu'il est).
TEMOINS : sans l'option, et avec l'option en mode `temoin`, le run redonne celui du 28/12 champ par champ.

Paris écrits avant (message à Andréa, 01/01, 23 h 42) : le penchant disparaît ; elle ne tient ce qui bat à aucun des quatre
endroits ; la nouveauté sur le foyer baisse au fil du foyer.

Usage : python habitude_boucle.py <runs du 28/12> <dossier du banc>
"""
import sys, os
import numpy as np
from scipy.stats import f_oneway

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bord_spirale as BS            # la même lecture que le banc du bord (part du temps lisible où le geste écarte, etc.)

D28, DB = sys.argv[1:3]
CENTRES = (14, 32, 50, 80); GRAINES = (12345, 7, 777)
NOMS = (('ref', "le moteur tel qu'il est (28/12) : surprise rapportee a la mediane du choeur"),
        ('habitude', "chaque voix comparee a son habitude, mediane du choeur gardee"),
        ('habitude_seule', "chaque voix comparee a son habitude seulement"))


def chemin(nom, c, g):
    return os.path.join(D28, f'res_ou_bat2_c{c}_s{g}.npz') if nom == 'ref' else os.path.join(DB, f'res_hab_{nom}_c{c}_s{g}.npz')


def nouveaute(d):
    """La nouveauté que le geste a reçue, pas à pas."""
    if 'nu_geste' in d.files:
        return d['nu_geste'].astype(float)
    u = d['u'].astype(float); nu = np.full_like(u, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        nu[1:] = np.clip((u[:-1] / np.median(u[:-1], axis=1, keepdims=True) - 1.0) / 2.0, 0.0, 1.0)
    return nu


def lire(nom, c, g):
    f = chemin(nom, c, g)
    if not os.path.exists(f):
        return None
    x = BS.lire(f); d = np.load(f, allow_pickle=True); t = d['t']; T0 = float(d['T0']); T1 = float(d['T1'])
    nu = nouveaute(d); n = np.arange(100); coeur = np.abs(n - c) <= 3; m = np.maximum(d['m'].astype(float), d['m_long'].astype(float))
    fen = lambda a, b: (t >= a) & (t < b)
    x.update(nu_debut=100 * np.nanmean(nu[fen(T0, T0 + 10)][:, coeur]), nu_fin=100 * np.nanmean(nu[fen(T1 - 10, T1)][:, coeur]),
             nu_repos=100 * np.nanmean(nu[fen(T0 - 40, T0) | fen(t[-1] - 40, t[-1] + 1)], axis=0),
             cheries=float((m[fen(T1 - 5, T1)] > 0.5).sum(1).mean()), m_coeur=float(m[fen(T1 - 5, T1)][:, coeur].mean()),
             w_repos=float(np.nanmean(d['w'][fen(T0 - 40, T0)])), w_min=float(np.nanmin(d['w'][fen(T0, T1)])), effort=float(np.nanmean(d['effort'][fen(T0, T1)])))
    return x


# ------------------------------------------------------------------ 0. les témoins
print("0. TEMOINS")
b = np.load(chemin('ref', 50, 12345), allow_pickle=True)
for nom, titre in (('sans', "sans l'option"), ('temoin', "avec l'option en mode temoin")):
    f = os.path.join(DB, f'res_hab_{nom}_c50_s12345.npz')
    if not os.path.exists(f):
        print(f"   {titre} : pas encore la"); continue
    a = np.load(f, allow_pickle=True)
    dif = [k for k in b.files if not (np.array_equal(a[k], b[k], equal_nan=True) if a[k].dtype.kind in 'fiub' else a[k] == b[k])]
    print(f"   {titre}, contre le run du 28/12 : {len(b.files)} champs, differents : {dif if dif else 'aucun'}")
    if nom == 'temoin':
        e = np.nanmax(np.abs(a['nu_geste'].astype(float)[60:] - nouveaute(b)[60:]))
        print(f"   la nouveaute enregistree par le montage contre celle recalculee de la surprise : ecart max {e:.0e}")

R = {(nom, c, g): lire(nom, c, g) for nom, _ in NOMS for c in CENTRES for g in GRAINES}
R = {k: v for k, v in R.items() if v is not None}

# ------------------------------------------------------------------ 1. au repos
print("\n1. AU REPOS : la nouveaute que le geste recoit, par dixieme du choeur (%), du plus lent au plus rapide")
for nom, titre in NOMS:
    v = [R[k]['nu_repos'] for k in R if k[0] == nom]
    if v:
        x = np.mean(v, axis=0); print("   %-15s (%2d runs) | " % (nom, len(v)) + ' '.join('%5.1f' % x[10 * i:10 * i + 10].mean() for i in range(10)))

# ------------------------------------------------------------------ 2. le penchant et la tenue
print("\n2. UN FOYER QUI BAT (periode 2 u.t.) A QUATRE ENDROITS · part du temps lisible ou son geste ecarte (tient = moins de 30 %)")
for nom, titre in NOMS:
    if not any(k[0] == nom for k in R):
        continue
    print(f"   {titre}")
    print("     centre | " + " | ".join(f"graine {g:5d}" for g in GRAINES) + " | moyenne | resserrement median | voix tenues · par ilot | saillantes cote lent · rapide | rythme allume moins eteint (ecarts)")
    for c in CENTRES:
        v = [R[(nom, c, g)] for g in GRAINES if (nom, c, g) in R]
        if not v:
            continue
        m = lambda k: np.mean([x[k] for x in v])
        print(f"     {c:6d} | " + " | ".join((f"{R[(nom, c, g)]['ecarte']:10.1f} %" if (nom, c, g) in R else "           -") for g in GRAINES)
              + f" | {m('ecarte'):5.1f} % | {m('med'):.2f} | {m('tenues'):4.1f} · {m('taille'):3.1f} | {m('lent'):4.1f} · {m('rapide'):4.1f} | {m('dF'):+.2f}")
    gr = [[R[(nom, c, g)]['ecarte'] for g in GRAINES if (nom, c, g) in R] for c in CENTRES]
    if all(len(x) > 1 for x in gr):
        F_, p_ = f_oneway(*gr); print(f"     l'endroit compte-t-il ?  F = {F_:.1f}, p = {p_:.3f}")

# ------------------------------------------------------------------ 3. la nouveauté au fil du foyer, et ce qu'elle chérit
print("\n3. AU FIL DU FOYER : nouveaute au coeur (centre +-3), debut puis fin ; ce qu'elle cherit a la fin ; ce que ca coute")
print("   variante        | centre | nouveaute 10 premieres u.t. -> 10 dernieres (%) | voix cheries a la fin (m > 0,5) · attachement au coeur | bien-etre : repos -> foyer (min) | effort")
for nom, titre in NOMS:
    for c in CENTRES:
        v = [R[(nom, c, g)] for g in GRAINES if (nom, c, g) in R]
        if not v:
            continue
        m = lambda k: np.mean([x[k] for x in v])
        print(f"   {nom:15s} | {c:6d} | {m('nu_debut'):5.1f} -> {m('nu_fin'):5.1f} | {m('cheries'):5.1f} · {m('m_coeur'):.2f} | {m('w_repos'):.2f} -> {m('w'):.2f} ({min(x['w_min'] for x in v):.2f}) | {m('effort'):.0f}")
