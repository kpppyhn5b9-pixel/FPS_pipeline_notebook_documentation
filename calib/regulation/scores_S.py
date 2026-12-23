"""Les trois scores locaux lus a travers S (21/12/2026). OBSERVATION : rien ici n'est lu par gamma ni par G,
et le moteur n'est pas modifie ; tout se calcule sur ce qu'il garde deja a chaque pas.

Pour l'erreur, la fluidite et l'activite :
  1. la grandeur est lue VOIX PAR VOIX sur une fenetre (la moyenne du choeur efface les secousses independantes) ;
  2. le choeur est agrege avec les POIDS DE S du moment (ceux du filtre que le switch a engage ; neutre = egaux) ;
  3. et rapporte a SON REPOS, agrege de la meme facon (le repos de chaque voix est pris quand l'entree est plate
     et que le choeur est stable sur trois respirations : meme regle que la reference d'activite 'stable') ;
  4. REGLE DES ILOTS : pour la fluidite et l'activite, les voix que le moteur designe lui-meme comme tenues
     (attention_ctx : l'ilot du contexte ; ou le lieu rappele) sont laissees de cote, parce que c'est le geste
     d'attention qui les fait bouger. L'erreur se lit sur toutes les voix ;
  5. note avec le bareme de l'activite (5 sous x1.1 du repos, 4 sous x1.25, 3 sous x1.5, 2 sous x2, 1 au-dela).

Les trois grandeurs par voix :
  erreur   : |x_s|, la lecture relative propre (present lisse sur la periode propre, jamais moins de 5 pas ;
             x_s = 2 (A_long - p) / (A_long + p), bornee et symetrique) ;
  fluidite : 1 - fluidite de f_n (la metrique du moteur, metrics.compute_fluidity, voix par voix) ;
  activite : somme |dA| / somme |A| + somme |df| / somme |f| sur la fenetre (l'effort du moteur, mais rapporte a
             l'amplitude moyenne de la fenetre et non a celle du pas : voir la note, section 17)."""
import numpy as np
FACTEURS = (1.1, 1.25, 1.5, 2.0)
DIMS = ('erreur', 'fluidite', 'activite')


def lecture_propre(A, F, Al, dt, pas_min=5):
    """|x_s| par pas et par voix (NaN avant la naissance de la memoire). Meme calcul que drapeau_G_surprise.patch."""
    n, N = A.shape; xs = np.full((n, N), np.nan); p = None
    for i in range(n):
        if not np.isfinite(Al[i]).all(): continue
        a = A[i] / max(float(np.mean(A[i])), 1e-12)
        if p is None: p = a.copy()
        k = np.minimum(np.clip(dt * np.abs(F[i]), 0.0, 1.0), 1.0 / pas_min)
        p = p + k * (a - p)
        xs[i] = 2.0 * (Al[i] - p) / np.maximum(Al[i] + p, 1e-9)
    return np.abs(xs)


def par_voix(A, F, XS, W=50, PAS=10):
    """Grandeurs par voix sur des fenetres de W pas, tous les PAS pas. Renvoie les indices de fin et un dict (fenetres, N)."""
    n, N = A.shape; idx = np.arange(W, n + 1, PAS); out = {d: np.full((len(idx), N), np.nan) for d in DIMS}
    out['activite_amp'] = np.full((len(idx), N), np.nan); out['activite_freq'] = np.full((len(idx), N), np.nan)
    for j, i in enumerate(idx):
        a, f = A[i - W:i], F[i - W:i]
        with np.errstate(invalid='ignore'):
            out['erreur'][j] = np.nanmean(XS[i - W:i], axis=0) if np.isfinite(XS[i - W:i]).any() else np.nan
        d1, d2 = np.diff(f, axis=0), np.diff(f, 2, axis=0)
        out['fluidite'][j] = 1.0 - 1.0 / (1.0 + np.std(d2, axis=0) / (np.std(d1, axis=0) + 1e-12))
        out['activite_amp'][j] = np.abs(np.diff(a, axis=0)).sum(0) / np.maximum(np.abs(a[1:]).sum(0), 1e-12)
        out['activite_freq'][j] = np.abs(d1).sum(0) / np.maximum(np.abs(f[1:]).sum(0), 1e-12)
        out['activite'][j] = out['activite_amp'][j] + out['activite_freq'][j]
    return idx, out


def repos_stable(t, v, plat, respiration=20.0, tol=0.10, t_min=40.0):
    """Indice de la premiere fenetre ou l'entree est plate depuis trois respirations (comptees apres t_min) et ou la
    serie v (le choeur) est la meme, a tol pres, sur trois respirations de suite. None si jamais."""
    t0 = None
    for j in range(len(t)):
        if t[j] < t_min or not plat[j] or not np.isfinite(v[j]): t0 = None if (t[j] >= t_min and not plat[j]) else t0; continue
        if t0 is None: t0 = t[j]
        if t[j] - t0 >= 3 * respiration:
            R = respiration; m = lambda a, b: np.nanmedian(v[(t > t[j] - a) & (t <= t[j] - b)])
            a, b, c = m(R, 0), m(2 * R, R), m(3 * R, 2 * R)
            if b > 0 and c > 0 and abs(a - b) <= tol * b and abs(b - c) <= tol * c: return j
    return None


def agreger(X, ref, poids=None, hors=None):
    """Rapport du choeur a son repos : somme des w_n X_n / somme des w_n r_n, sur les voix lues (fenetres, N).
    Un rapport de sommes et non une moyenne de rapports : le niveau de chaque voix se promene au repos (qui ondule
    change lentement), et la moyenne des rapports voix par voix lit x1.2 a x1.5 quand rien ne se passe (temoin)."""
    w = np.ones_like(X) if poids is None else np.asarray(poids, dtype=float).copy()
    if hors is not None: w = np.where(hors & ((~hors).sum(1, keepdims=True) > 0), 0.0, w)
    w = np.where(np.isfinite(X), w, 0.0)
    return np.nansum(w * X, axis=1) / np.maximum(np.sum(w * ref[None, :], axis=1), 1e-12)


def note(rapport):
    if rapport is None or not np.isfinite(rapport): return float('nan')
    return float(5 - sum(rapport > f for f in FACTEURS))
