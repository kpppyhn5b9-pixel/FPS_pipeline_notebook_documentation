"""Apercus HORS BOUCLE de la porte (dynamics.cherished_context) avec des entrees pour son etat. Rien n'est ecrit dans le depot.

`porte()` recopie la regle du moteur pas a pas (memes operations, meme ordre) et ajoute quatre prises, toutes NEUTRES par defaut :
  f_seuil[j]  (scalaire ou N)  : le seuil devient seuil * f_seuil            (1 = neutre)
  f_tau[j]    (scalaire ou N)  : la duree exigee devient tau_c * f_tau       (1 = neutre)
  phi[j]      (N)              : le relief lisse est pese : c_bar * phi      (1 = neutre) ; phi <= 1 : ne peut que retirer
  borne K                      : au plus K voix designees a la fois, rangees par `rang[j]` (defaut : c_bar) ; None = neutre
  f_run[j]    (scalaire ou N)  : le temps au-dessus du seuil compte dt * f_run (1 = neutre) : une duree exigee PAR VOIX
Le temoin : sans prise, 0 case differente de dynamics.cherished_context et de la porte enregistree par le moteur.
ATTENTION : tout ce qui lit w, m, nu, garde ENREGISTRES est une approximation : en boucle fermee, changer la porte change m, donc s,
donc le geste, donc l'activite et w.
"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import os, sys, json, numpy as np
ROOT = os.environ.get('FPS_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/calib/regulation')
import dynamics  # noqa: E402  (lecture seule)

REC = os.environ.get('FPS_ECOUTE', 'ecoute_essai.npz')
ETATS = os.environ.get('FPS_ETATS', 'essai_1fenetre.npz')
ICI = _OUT
CFG = json.load(open(os.path.join(ROOT, 'config.json'))); A = CFG['attention']; AT = A['attachement']
TAU_C = float(AT.get('tau_c', 5.0)); SCALE = float(A.get('saliency_scale', 0.5)); SEUIL = float(AT.get('seuil_contexte', 0.5))
SEUIL_REL = float(AT.get('seuil_relatif', 0.0)); NOV = float(A.get('novelty_scale', 2.0))
TAU_M = float(AT.get('tau_m', 20.0)); TAU_LONG = AT.get('tau_long'); TAU_REF = float(AT.get('tau_ref', 40.0)); MODE = str(AT.get('mode', 'soulagement'))


def charger():
    ec = np.load(REC, allow_pickle=True)
    d = {k: ec[k] for k in ('t', 'tok', 'ctx', 'w', 'm', 'm_long', 'soi', 's', 'act', 'garde', 'surprise', 'eclat_etat', 'eclat_tenue', 'I_tok', 'silence', 'etat')}
    d['k'] = int(ec['k']); d['dt'] = float(ec['dt'])
    return d


def horloge(t, n_tok, k, dt, t0=20.0):
    """L'horloge du banc d'ecoute, au flottant pres : token = int((t - 20)/dt) // k ; -1 hors du texte."""
    ti = np.array([int((x - t0) / dt) // k for x in t]); ti[(ti < 0) | (ti >= n_tok)] = -1
    return ti


def horloge_k(n_tok, k, dt, t0=20.0, apres_tokens=1):
    """La meme horloge pour un autre tempo (comme calib/retour/porte_k.py) : t = j*dt."""
    nsteps = int(round(t0 / dt)) + n_tok * k + apres_tokens * k
    ti = np.array([int((j * dt - t0) / dt) // k for j in range(nsteps)]); ti[(ti < 0) | (ti >= n_tok)] = -1
    return ti


def entree(I_tok, ti):
    N = I_tok.shape[1]; X = np.zeros((len(ti), N)); ok = ti >= 0; X[ok] = I_tok[ti[ok]]
    return X


def porte_moteur(X, dt):
    """La fonction du moteur elle-meme, seule (comme calib/regulation/reste.py)."""
    st = {'I_bar': None, 'ctx': np.zeros(X.shape[1], bool), 'ctx_run': np.zeros(X.shape[1]), 'ctx_now': np.zeros(X.shape[1], bool)}
    out = np.zeros(X.shape, bool)
    for j in range(len(X)):
        out[j] = dynamics.cherished_context(st, X[j], dt, TAU_C, SCALE, SEUIL, SEUIL_REL)
    return out


def porte(X, dt, f_seuil=None, f_tau=None, phi=None, borne=None, rang=None, tau_c=TAU_C, scale=SCALE, seuil=SEUIL, seuil_rel=SEUIL_REL,
          retour=None, f_run=None, avant=None):
    """La regle de cherished_context recopiee, avec les prises. Renvoie ctx (pas x N, bool) ; `retour`='tout' : aussi above et c_bar.
    `retour` peut aussi etre une fonction rappelee a chaque pas (j, ctx_j) -> None, pour fermer une demi-boucle (attachement)."""
    n, N = X.shape; I_bar = None; run = np.zeros(N); ctx = np.zeros((n, N), bool)
    AB = np.zeros((n, N), bool) if retour == 'tout' else None; CB = np.zeros((n, N)) if retour == 'tout' else None
    for j in range(n):
        I = X[j]
        if avant is not None: avant(j)                        # (demi-boucle) preparer les prises de ce pas depuis l'etat d'avant
        if I_bar is None:
            I_bar = I.copy(); run = np.zeros(N)
        else:
            kk = min(1.0, dt / max(float(tau_c), dt)); I_bar = I_bar + kk * (I - I_bar)
        c_bar = np.clip((I_bar - float(np.median(I_bar))) / max(scale, 1e-9), 0.0, 1.0)
        lu = c_bar
        if phi is not None:
            p = phi(j) if callable(phi) else phi[j]
            if p is not None: lu = c_bar * p
        th = float(seuil)
        if f_seuil is not None:
            f = f_seuil(j) if callable(f_seuil) else f_seuil[j]
            if f is not None: th = th * f
        above = lu > th
        if float(seuil_rel) > 0.0:
            above = above & ((I_bar - float(np.median(I_bar))) > float(seuil_rel) * float(np.std(I_bar)))
        pas_t = dt
        if f_run is not None:
            f = f_run(j) if callable(f_run) else f_run[j]
            if f is not None: pas_t = dt * f                  # le temps compte a la mesure de f (1 = neutre) : une duree exigee par voix
        run = np.where(above, run + pas_t, 0.0)
        need = float(tau_c)
        if f_tau is not None:
            f = f_tau(j) if callable(f_tau) else f_tau[j]
            if f is not None: need = need * f
        c = run >= need
        if borne is not None and int(c.sum()) > int(borne):
            r = (rang(j, c_bar) if callable(rang) else (c_bar if rang is None else rang[j]))
            idx = np.flatnonzero(c); garder = idx[np.argsort(-r[idx], kind='stable')[:int(borne)]]
            c = np.zeros(N, bool); c[garder] = True
        ctx[j] = c
        if AB is not None: AB[j] = above; CB[j] = c_bar
        if callable(retour): retour(j, c)
    return (ctx, AB, CB) if AB is not None else ctx


# ---------------------------------------------------------------- l'etalon : memes blocs, meme budget, meme cache que calib/retour
MES = os.path.join(ICI, 'mesure_essai.json'); CACHE = MES + '.cache.json'; COMPTE = os.path.join(ICI, 'passes_modele.json')


def blocs(ctx, ti, meta, q=None):
    """Les q blocs du passe ou la porte designe le plus de voix (meme regle que porte_k.py : argsort stable de -moyenne)."""
    n = meta['n']; W, nb, passe = meta['W'], meta['nb'], meta['passe']; q = meta['q'] if q is None else q
    vx = ctx.sum(1).astype(float)
    # moyenne par token, sans boucle lente
    ok = ti >= 0; som = np.bincount(ti[ok], weights=vx[ok], minlength=n); cnt = np.bincount(ti[ok], minlength=n)
    par_tok = som / np.maximum(cnt, 1)
    bp = par_tok[:passe].reshape(nb, W).mean(1)
    S = sorted(int(b) for b in np.argsort(-bp, kind='stable')[:q])
    return S, bp


def cle(S):
    return ','.join(str(b) for b in sorted(set(int(b) for b in S)))


def resume(ctx, ti, meta, ref=None):
    """Part du temps designee, voix par pas, recouvrement avec la porte de reference, position des blocs."""
    dans = (ti >= 0) & (ti < meta['passe']); c = ctx[dans]
    r = dict(part_temps=float(c.any(1).mean()), voix_par_pas=float(c.sum(1).mean()), voix_max=int(c.sum(1).max()), voix_distinctes=int(c.any(0).sum()))
    if ref is not None:
        a = ref[dans]; inter = int((a & c).sum()); uni = int((a | c).sum())
        r.update(jaccard=float(inter / uni) if uni else 1.0, gardees=float(inter / max(int(a.sum()), 1)), nouvelles=float((c & ~a).sum() / max(int(c.sum()), 1)),
                 cases_diff=int((a != c).sum()))
    S, bp = blocs(ctx, ti, meta); r['blocs'] = S; r['bloc_moyen'] = float(np.mean(S)) if S else float('nan')
    return r
