"""Apercus hors boucle : comment l'ensemble designe changerait, option par option. AUCUNE passe de modele ici (le cache seulement).
Tout ce qui lit w, m, nu, garde enregistres est une APPROXIMATION (etat tenu comme s'il ne changeait pas). Deux niveaux :
  [gele]        l'etat enregistre, tel quel ;
  [demi-boucle] porte <-> m refermee avec la fonction du moteur cherished_attach et le w ENREGISTRE (temoin T4 : exact sans prise).
Sortie : apercus.json (une entree par variante) + un tableau lisible.
"""
import json, sys, numpy as np
import porte_lib as L
import dynamics
d = L.charger(); dt = d['dt']; k = d['k']; I = d['I_tok'].astype(float); n = len(I); N = I.shape[1]
ti = L.horloge(d['t'], n, k, dt); X = L.entree(I, ti); eng = np.nan_to_num(d['ctx']) > 0.5; texte = ti >= 0
J = json.load(open(L.MES)); meta = J['meta']; cache = json.load(open(L.CACHE)); h = np.array(J['res']['hasard'])
w = d['w']; WREF = np.load(L.ICI + '/w_ref_recalcule.npy'); nst = len(X)
mr_rec = np.maximum(d['m'], d['m_long'])

# ---- nu relu depuis s (la ou c instantane > 0, hors rappel), reporte sinon (derniere valeur lue de la voix ; 1 avant la naissance)
c_inst = np.clip((X - np.median(X, axis=1, keepdims=True)) / L.SCALE, 0.0, 1.0)
lis = (c_inst > 0) & (d['etat'] != 6)[:, None] & ((1.0 - mr_rec) > 1e-6)
nu_lu = np.where(lis, np.clip((d['s'] / np.where(lis, c_inst, 1.0) - mr_rec) / np.where(lis, 1.0 - mr_rec, 1.0), 0.0, 1.0), np.nan)
NU = np.ones((nst, N)); cur = np.ones(N)
for j in range(nst):
    ok = lis[j]; cur = np.where(ok, nu_lu[j], cur); NU[j] = cur
np.save(L.ICI + '/nu_relu.npy', NU.astype(np.float32))

def delta_w(decal=0, sens=+1.0):
    """w_habituel(j-1) - w(j) (ce que la porte verrait a la ligne 532) ; decal : le meme signal pris a un autre moment (controle)."""
    dw = np.full(nst, np.nan); dw[1:] = WREF[:-1] - w[1:]
    if decal:
        ok = np.flatnonzero(np.isfinite(dw) & texte); v = dw[ok]; dw2 = dw.copy(); dw2[ok] = np.roll(v, decal); dw = dw2
    return sens * dw

def f_scal(a, dw):
    f = 1.0 + a * dw; return [None if not np.isfinite(x) else float(max(x, 1e-6)) for x in f]

def demi_boucle(prise):
    """Porte <-> m refermee. `prise(j, st)` renvoie les arguments de la porte pour ce pas (dict avec f_seuil / phi, par voix)."""
    st = dynamics.init_cherished_state(N); M = np.zeros((nst, N))
    cur = {'fs': None, 'phi': None}
    def fs(j):
        cur.update(prise(j, st)); return cur.get('fs')
    def ph(j): return cur.get('phi')
    def pas(j, c):
        wj = None if not np.isfinite(w[j]) else float(w[j])
        dynamics.cherished_wellbeing_ref(st, wj, dt, L.TAU_REF)
        dynamics.cherished_attach(st, c, wj, dt, L.TAU_M, float(L.AT.get('tau_sig', 5.0)), L.MODE, tau_long=(None if L.TAU_LONG is None else float(L.TAU_LONG)), long_monte=bool(L.AT.get('long_monte_seulement', True)))
        M[j] = dynamics.cherished_m_read(st)
    ctx = L.porte(X, dt, f_seuil=fs, phi=ph, retour=pas)
    return ctx, M

V = {}   # nom -> (ctx, note)
V['0 porte d\'aujourd\'hui'] = (eng, 'temoin')

# ---- A / B : seuil ou tau_c selon w relatif a son habitude (scalaire)
for a in (1.0, 2.0, 4.0):
    V[f'A seuil x (1 + {a:g}(w_hab - w)) [gele]'] = (L.porte(X, dt, f_seuil=f_scal(a, delta_w())), 'se ferme quand elle va moins bien que d\'habitude')
    V[f'A- seuil x (1 - {a:g}(w_hab - w)) [gele]'] = (L.porte(X, dt, f_seuil=f_scal(a, delta_w(sens=-1.0))), 's\'ouvre quand elle va moins bien')
    V[f'B tau_c x (1 + {a:g}(w_hab - w)) [gele]'] = (L.porte(X, dt, f_tau=f_scal(a, delta_w())), 'il faut tenir plus longtemps quand elle va moins bien')
    V[f'B- tau_c x (1 - {a:g}(w_hab - w)) [gele]'] = (L.porte(X, dt, f_tau=f_scal(a, delta_w(sens=-1.0))), '')
DECAL = (1500, 3000, 4500, 6000, 7500, 9000, 10500, 12000)
for a in (2.0, 4.0):
    for dc in DECAL:
        V[f'A seuil a={a:g} CONTROLE w decale de {dc} pas'] = (L.porte(X, dt, f_seuil=f_scal(a, delta_w(decal=dc))), 'controle')
for dc in DECAL:
    V[f'B tau_c a=4 CONTROLE w decale de {dc} pas'] = (L.porte(X, dt, f_tau=f_scal(4.0, delta_w(decal=dc))), 'controle')

# ---- D : ce qu'elle cherit deja deplace la barre (par voix)
for b in (0.3, 0.6, -0.3, -0.6):
    mprev = np.vstack([np.zeros((1, N)), mr_rec[:-1]])
    V[f'D seuil x (1 - {b:+g} m_lu) [gele]'] = (L.porte(X, dt, f_seuil=1.0 - b * mprev), 'm enregistre')
    c, M = demi_boucle(lambda j, st, b=b: {'fs': 1.0 - b * dynamics.cherished_m_read(st)})
    V[f'D seuil x (1 - {b:+g} m_lu) [demi-boucle]'] = (c, f'm lu max a la fin du passe {M[np.flatnonzero(ti == meta["passe"] - 1)[-1]].max():.2f}')
rng = np.random.default_rng(0)
for r in range(4):
    perm = rng.permutation(N)
    for b in (0.6, -0.6):
        mprev = np.vstack([np.zeros((1, N)), mr_rec[:-1]])[:, perm]
        V[f'D b={b:+g} CONTROLE m d\'une autre (voix permutees, tirage {r})'] = (L.porte(X, dt, f_seuil=1.0 - b * mprev), 'controle = une autre histoire')

# ---- E : la porte lit la formule de la saillance : c_bar x [1 - lam (1 - (nu + (1 - nu) m_lu))]
for lam in (0.25, 0.5, 1.0):
    c, M = demi_boucle(lambda j, st, lam=lam: {'phi': 1.0 - lam * (1.0 - (NU[j] + (1.0 - NU[j]) * dynamics.cherished_m_read(st)))})
    V[f'E c_bar x phi, lam={lam:g} (nu + (1-nu) m) [demi-boucle, nu relu]'] = (c, f'm lu max {M[np.flatnonzero(ti == meta["passe"] - 1)[-1]].max():.2f}')
    V[f'E\' c_bar x phi, lam={lam:g} (nu seul) [nu relu]'] = (L.porte(X, dt, phi=1.0 - lam * (1.0 - NU)), 'la nouveaute pour elle seule')
for r in range(4):
    perm = rng.permutation(N); NUp = NU[:, perm]
    V[f'E\' lam=0.5 CONTROLE nu d\'une autre (voix permutees, tirage {r})'] = (L.porte(X, dt, phi=1.0 - 0.5 * (1.0 - NUp)), 'controle')
for dc in (3000, 6000, 9000):
    NUd = NU.copy(); ok = np.flatnonzero(texte); NUd[ok] = np.roll(NU[ok], dc, axis=0)
    V[f'E\' lam=0.5 CONTROLE nu d\'un autre moment (decale de {dc} pas)'] = (L.porte(X, dt, phi=1.0 - 0.5 * (1.0 - NUd)), 'controle')

# ---- F : la tenue de son corps (carte STATIQUE des paires accrochees, temoin de repos de la meme graine : un cousin, pas ce run)
plv = np.load(L.ICI + '/plv_repos_s12345.npy'); hn = np.zeros(N); hn[:-1] = np.maximum(hn[:-1], plv); hn[1:] = np.maximum(hn[1:], plv)   # tenue d'une voix = sa paire la plus accrochee
for g in (0.3, 0.6, -0.6):
    V[f'F seuil x (1 - {g:+g} tenue_n) [carte de repos, statique]'] = (L.porte(X, dt, f_seuil=np.tile(1.0 - g * hn, (nst, 1))), f'{int((hn > 0.8).sum())} voix dans une paire accrochee')
for r in range(4):
    perm = rng.permutation(N)
    V[f'F g=+0.6 CONTROLE carte permutee (tirage {r})'] = (L.porte(X, dt, f_seuil=np.tile(1.0 - 0.6 * hn[perm], (nst, 1))), 'controle')

# ---- G : la garde entre dans la porte (c_bar x garde)
gd = np.nan_to_num(d['garde'], nan=1.0)
V['G c_bar x garde [gele]'] = (L.porte(X, dt, phi=np.tile(gd[:, None], (1, N))), f'garde < 1 sur {100 * (gd[texte] < 1).mean():.2f} % du texte')

# ---- H : une borne (au plus K voix a la fois), rangees par le relief (le monde) ou par le relief x phi (elle)
for K in (1, 2, 3):
    V[f'H borne K={K}, rang = relief (ne lit que l\'entree : exact pour la porte)'] = (L.porte(X, dt, borne=K), '')
mprev = np.vstack([np.zeros((1, N)), mr_rec[:-1]]); PHI = NU + (1.0 - NU) * mprev
for K in (1, 2):
    V[f'H\' borne K={K}, rang = relief x (nu + (1-nu) m) [gele]'] = (L.porte(X, dt, borne=K, rang=lambda j, cb: cb * PHI[j]), 'elle range')

# ---------------------------------------------------------------- tableau
out = {}
print(f"{'variante':86s} | temps % | voix/pas | max | voix dist. | Jaccard | gardees % | neuves % | blocs (moyenne) | bits si deja en cache (tirages qui font mieux)")
for nom, (c, note) in V.items():
    r = L.resume(c, ti, meta, ref=eng); cl = L.cle(r['blocs']); b = cache.get(cl)
    r['bits_cache'] = b; r['note'] = note; out[nom] = r
    bt = f"{b:.3f} ({100 * (h < b).mean():.0f} %)" if b is not None else 'a noter'
    print(f"{nom[:86]:86s} | {100 * r['part_temps']:5.1f} | {r['voix_par_pas']:5.2f} | {r['voix_max']:2d} | {r['voix_distinctes']:3d} | {r['jaccard']:.3f} | {100 * r['gardees']:5.1f} | {100 * r['nouvelles']:5.1f} | {r['blocs']} ({r['bloc_moyen']:.1f}) | {bt}")
json.dump(out, open(L.ICI + '/apercus.json', 'w'), indent=1, ensure_ascii=False)
np.savez_compressed(L.ICI + '/apercus_ctx.npz', **{f'v{i}': v[0] for i, v in enumerate(V.values())}, noms=np.array(list(V.keys()), dtype=object))
print(f"\nnu relu : {100 * lis[texte].mean():.1f} % des cases du texte lues directement ; parmi les cases au-dessus du seuil d'aujourd'hui, valeur reportee sur {100 * (1 - (lis & (c_inst > -1))[texte][eng[texte]].mean()):.1f} % de celles qui sont designees")
