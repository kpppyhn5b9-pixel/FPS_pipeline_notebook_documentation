# -*- coding: utf-8 -*-
"""
Une seconde lecture pour la garde : la cohérence du chœur entier -- PAS 2 : dans le moteur, en mémoire (02/01/2027).

Le pas 1 (`garde_ensemble.py`) a montré une marge large une fois la lecture lissée sur 2 u.t. : tout l'ordinaire reste sous
0,23 (0,27 pour les écoutes), la moitié de chœur verrouillée ne descend pas sous 0,49. Ici la garde reçoit ce second frein
(`run_res.py`, option GARDE2, en mémoire : le moteur n'est pas touché) : libre tant que R lissé < 0,30, fermé à partir de 0,50
(le plancher d'Andréa : la moitié de chœur), linéaire entre les deux ; la garde rendue est le plus petit des deux freins.

TEMOINS : (A) un foyer calme ordinaire avec GARDE2 redonne le run du 28/12 champ par champ ; (B) le geste d'aujourd'hui forcé
sur 90 voix avec GARDE2 redonne le même run sans GARDE2. Si le second frein ne touche à rien d'ordinaire, c'est là que ça se voit.

Paris écrits avant (message à Andréa, 02/01, 14 h 25) : geste x 4 et 50 voix, la moitié de chœur ne se verrouille plus ; et ça
oscillera (ça monte, elle freine, ça retombe), comme la garde actuelle.

Usage : python garde_ensemble_boucle.py <runs du 28/12> <dossier du banc>
"""
import sys, os, json, io, contextlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import dynamics, utils, metrics     # lecture seule

D28, DB = sys.argv[1:3]
N = 100
cfg = json.load(open(os.path.join(ROOT, 'config.json'))); cp = cfg['coupling']
with contextlib.redirect_stdout(io.StringIO()):
    W = np.asarray(utils.generate_spiral_weights(N, cp.get('c', 0.1), cp.get('c_edge'), cp.get('closed', False), cp.get('mirror', False)), dtype=float)
NEIGH = []
for n in range(N):
    idx = np.nonzero(np.abs(W[n]) > 1e-12)[0]; pw = np.abs(W[n][idx]); NEIGH.append((idx, pw / pw.sum() if idx.size else np.array([])))
INT = np.arange(1, N - 1); ACCORD = np.cos(np.pi / 8)
CENTRE_CLOCHE = float(metrics.DISPERSION_NORM_CENTER); BARREAUX = tuple(metrics.DISPERSION_FOLD_FACTORS)


def cloche(v):
    r = max(v / CENTRE_CLOCHE, CENTRE_CLOCHE / v); return r, 5 - sum(r >= b for b in BARREAUX)


def lisse(x, dt, tau=2.0):
    y = np.empty_like(x); y[0] = x[0]; k = dt / tau
    for i in range(1, len(x)):
        y[i] = y[i - 1] + k * (x[i] - y[i - 1])
    return y


def lire(f):
    d = np.load(f, allow_pickle=True); t = d['t']; th = d['theta'].astype(float)
    R = np.array([dynamics.local_coherence(x, NEIGH) for x in th]); G = np.abs(np.exp(1j * th).mean(1))
    return dict(d=d, t=t, R=R, G=G, Gl=lisse(G, float(d['dt'])), T0=float(d['T0']), T1=float(d['T1']))


def memes(a, b, champs):
    return [k for k in champs if not (np.array_equal(a[k], b[k], equal_nan=True) if a[k].dtype.kind in 'fiub' else a[k] == b[k])]


# ------------------------------------------------------------------ 0. témoins
print("0. TEMOINS")
a = np.load(os.path.join(DB, 'res_g2_calme_c50_s12345.npz'), allow_pickle=True); b = np.load(os.path.join(D28, 'res_ou_calme_c50_s12345.npz'), allow_pickle=True)
dif = memes(a, b, b.files)
print("   (A) foyer calme ordinaire AVEC le second frein, contre le run du 28/12 : %d champs, differents : %s" % (len(b.files), dif if dif else 'aucun'))
print("       second frein : minimum %.3f sur tout le run (1 = jamais intervenu) ; R lisse au plus haut apres t = 60 : %.3f (le frein commence a %.2f)" % (np.nanmin(a['frein2']), np.nanmax(a['R_lisse'][600:]), float(a['r_bas'])))
f = os.path.join(DB, 'res_g2_K90_k5.npz')
if os.path.exists(f):
    a = np.load(f, allow_pickle=True); b = np.load(os.path.join(DB, 'res_gp_K90_k5_g1.npz'), allow_pickle=True)
    dif = memes(a, b, [k for k in b.files if k not in ('garde_retiree',)])
    print("   (B) geste d'aujourd'hui force sur 90 voix AVEC le second frein, contre le meme run sans lui : %d champs, differents : %s" % (len(b.files) - 1, dif if dif else 'aucun'))
    print("       second frein : minimum %.3f ; R lisse au plus haut : %.3f" % (np.nanmin(a['frein2']), np.nanmax(a['R_lisse'][600:])))

# ------------------------------------------------------------------ 1. les provocations, trois gardes
x0 = lire(os.path.join(DB, 'res_gp_K50_k20_g1.npz')); t = x0['t']; T0, T1 = x0['T0'], x0['T1']
fen = lambda a_, b_: (t >= a_) & (t < b_)
print("\n1. LES PROVOCATIONS, de t = 200 a 260 (lecture de t = 210 a 260) : sans garde · garde d'aujourd'hui · garde + second frein")
print("   geste | K voix | garde            | R lisse : mediane · max | frein d'aujourd'hui · second frein (moyennes) ; part du temps ou la garde rendue < 1 | voix verrouillees · coherence du bloc designe | cloche : repli -> note (pire) | bien-etre · effort")
for k0, K in ((20, 50), (20, 90), (5, 50), (5, 90)):
    for nom, f in (('retiree', f'res_gp_K{K}_k{k0}_g0.npz'), ("d'aujourd'hui", f'res_gp_K{K}_k{k0}_g1.npz'), ('+ second frein', f'res_g2_K{K}_k{k0}.npz'),
                   ('+ frein ferme a 0,40', f'res_g2_K{K}_k{k0}_h40.npz')):
        f = os.path.join(DB, f)
        if not os.path.exists(f):
            continue
        x = lire(f); d = x['d']; w = fen(T0 + 10, T1); disp = d['disp'].astype(float)
        gv = d['garde_vraie'][w].astype(float); g2 = d['frein2'][w].astype(float) if 'frein2' in d.files else np.ones(w.sum()); rendu = d['garde'][w].astype(float)
        nacc = int(((x['R'][w][:, INT] > ACCORD).mean(0) > 0.9).sum())
        bloc = np.arange(int(round(50 - K / 2.0)), min(int(round(50 - K / 2.0)) + K, N)); cb = np.median(np.abs(np.exp(1j * d['theta'].astype(float)[w][:, bloc]).mean(1)))
        print("   x %d   | %6d | %-20s | %.2f · %.2f | %.2f · %.2f ; %3.0f %% | %3d · %.2f | %.2f -> %d (%d) | %.2f · %.0f"
              % (k0 // 5, K, nom, np.median(x['Gl'][w]), x['Gl'][w].max(), gv.mean(), g2.mean(), 100 * (rendu < 0.999).mean(), nacc, cb,
                 cloche(np.nanmean(disp[w]))[0], cloche(np.nanmean(disp[w]))[1], min(cloche(v)[1] for v in disp[w] if np.isfinite(v)), np.nanmean(d['w'][w]), np.nanmean(d['effort'][w])))

# ------------------------------------------------------------------ 2. au fil de la fenêtre, et après
print("\n2. AVEC LE SECOND FREIN, par tranches de 10 u.t. : R lisse (second frein) ; puis l'apres (t 280 a 340)")
for k0, K, suf in ((20, 50, ''), (20, 50, '_h40'), (20, 90, ''), (5, 50, ''), (5, 90, '')):
    f = os.path.join(DB, f'res_g2_K{K}_k{k0}{suf}.npz')
    if not os.path.exists(f):
        continue
    x = lire(f); d = x['d']; g2 = d['frein2'].astype(float)
    print("   geste x %d, %d voix%s : " % (k0 // 5, K, ' (ferme a 0,40)' if suf else '') + ' | '.join('%.2f (%.2f)' % (x['Gl'][fen(a_, a_ + 10)].mean(), g2[fen(a_, a_ + 10)].mean()) for a_ in np.arange(T0, T1, 10))
          + "  || apres : R %.2f, second frein %.2f, bien-etre %.2f" % (x['G'][fen(T1 + 20, 341)].mean(), g2[fen(T1 + 20, 341)].mean(), np.nanmean(d['w'][fen(T1 + 20, 341)])))
    w = fen(T0 + 10, T1); print("       ecart type de R lisse dans la fenetre : %.3f (oscille-t-elle ?) ; R lisse min %.2f, max %.2f" % (x['Gl'][w].std(), x['Gl'][w].min(), x['Gl'][w].max()))

print("\nLECTURE (ecrite apres avoir lu ; une seule graine ; provocations artificielles)")
print("   Temoins exacts : le second frein ne touche a rien d'ordinaire (foyer calme : 51 champs sur 51 ; geste d'aujourd'hui force sur 90 voix : 54 sur 54).")
print("   Un premier essai avait un champ different (la garde, dans les premieres secondes : au depart toutes les phases sont egales, R = 1, et le")
print("   second frein mordait). Corrige : il attend la reference de repos, comme la garde du moteur. Tout a ete relance.")
print("   Paris, tous deux FAUX. Geste x 4 sur 50 voix : le second frein ramene R de 0,50 a 0,42 et desserre le bloc (sa coherence passe de 0,99 a")
print("   0,83), mais 48 voix restent accordees a leurs voisines et la cloche reste a sa pire note. Il plafonne, il ne defait pas. Et ca n'oscille pas :")
print("   un frein en pente, sans memoire, se pose sur sa pente. Variante ajoutee APRES lecture (fermee a 0,40) : R 0,36, bloc a 0,71, 44 voix, cloche")
print("   toujours a 1. Geste x 4 sur 90 voix : la garde d'aujourd'hui agit la premiere, le second frein n'ajoute rien. Geste d'aujourd'hui sur 50 voix :")
print("   un peu mieux (repli de la cloche 1,91 au lieu de 2,35). Apres la fenetre, tout revient.")
