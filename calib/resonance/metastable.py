# -*- coding: utf-8 -*-
"""
La FPS est-elle « métastable » ? (02/01/2027) -- relecture seule : rien n'est relancé, rien n'est modifié dans le moteur.

Mot à gagner avant de l'écrire dans une description de la FPS (demande d'Andréa, 01/01 : « mesurer la métastabilité »).
Ce que le mot demande (Tognoli et Kelso 2014, REFERENCES entrée 17) : ni verrouillé, ni libre ; les oscillateurs s'ATTARDENT
près de l'accord puis REPARTENT. L'indice usuel (Shanahan 2010, entrée 15) : la variance dans le temps de la synchronie de
chaque groupe (métastabilité), et la variance entre groupes à chaque instant (indice de chimère).

Ce que le dépôt dit déjà (DOUBLONS_metriques.md, 21/09/2026, le jumeau) : la cohérence locale d'une voix est l'accord de ses
deux voisines, Rloc_n = |cos((theta_{n+1} - theta_{n-1}) / 2)|, et le motif au repos est un battement.

On relit les runs du 28/12 (foyer calme ou qui bat, quatre endroits, trois graines ; phases enregistrées).
  1. l'indice de Shanahan sur la cohérence locale DU MOTEUR (dynamics.local_coherence, voisinage du couplage), au repos,
     contre un TEMOIN : des voix libres, aux mêmes rythmes moyens, qui ne se disent rien ;
  2. s'attarder et repartir : part du temps où les deux voisines sont d'accord (à un huitième de tour près : 25 % si l'écart
     tourne librement, 100 % s'il est verrouillé), et nombre de tours de l'écart (elle repart) ; au repos, puis sous le foyer :
     au coeur de l'îlot, à sa lisière, loin de lui ; puis après le foyer.

Paris écrits avant (message à Andréa, 02/01, 13 h 40) : l'indice est haut au repos et le témoin a le même ; au repos c'est
libre (25 %) ; sous un foyer calme le coeur est verrouillé (plus de 90 %, plus de tours), la lisière entre les deux, et tout
redevient libre après.

Usage : python metastable.py <runs du 28/12>
"""
import sys, os, json, io, contextlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import dynamics, utils     # lecture seule

D = sys.argv[1]
CENTRES = (14, 32, 50, 80); GRAINES = (12345, 7, 777)
cfg = json.load(open(os.path.join(ROOT, 'config.json')))
N = 100
cp = cfg['coupling']
with contextlib.redirect_stdout(io.StringIO()):
    W = utils.generate_spiral_weights(N, cp.get('c', 0.1), cp.get('c_edge'), cp.get('closed', False), cp.get('mirror', False))
W = np.asarray(W, dtype=float)
NEIGH = []
for n in range(N):
    idx = np.nonzero(np.abs(W[n]) > 1e-12)[0]; pw = np.abs(W[n][idx]); NEIGH.append((idx, pw / pw.sum() if idx.size else np.array([])))
INT = np.arange(1, N - 1)                                         # les voix dont les deux voisines sont n-1 et n+1
ACCORD = np.cos(np.pi / 8)                                        # d'accord a un huitieme de tour pres <=> Rloc > cos(pi/8)


def rloc(theta):
    return np.array([dynamics.local_coherence(th, NEIGH) for th in theta])


def lire(cond, c, g):
    d = np.load(os.path.join(D, f'res_ou_{cond}_c{c}_s{g}.npz'), allow_pickle=True)
    t = d['t']; th = d['theta'].astype(float)
    return dict(t=t, dt=float(d['dt']), th=th, R=rloc(th), F=d['F'].astype(float), T0=float(d['T0']), T1=float(d['T1']), s=d['s'].astype(float),
                garde=d['garde'].astype(float))


def tours(th, w, voix):
    """Nombre de tours complets de l'écart entre les deux voisines, par 10 u.t., sur la fenêtre w (th : phases accumulées)."""
    e = th[:, voix + 1] - th[:, voix - 1]; e = e[w]
    return np.abs(e[-1] - e[0]) / (2 * np.pi)


def episodes(ok, dt):
    """Durées (u.t.) des épisodes d'accord consécutifs d'une voix."""
    out = []; k = 0
    for x in ok:
        if x: k += 1
        elif k: out.append(k * dt); k = 0
    if k: out.append(k * dt)
    return out


# ------------------------------------------------------------------ 0. témoins
r = lire('calme', 50, 12345); t = r['t']; dt = r['dt']; T0, T1 = r['T0'], r['T1']
fen = lambda a, b: (t >= a) & (t < b)
REPOS = fen(100, T0)
print("0. TEMOINS")
e = np.nanmax(np.abs(r['R'][:, INT] - np.abs(np.cos((r['th'][:, INT + 1] - r['th'][:, INT - 1]) / 2))))
print("   la coherence locale du moteur est bien |cos(ecart des deux voisines / 2)| pour les voix 1 a 98 : ecart max %.0e" % e)
dth = np.diff(r['th'], axis=0) / (2 * np.pi * dt); wr = REPOS[1:]; wf = fen(T0, T1)[1:]
print("   la phase enregistree est cumulee (jamais repliee : %s) ; sa vitesse est le rythme F du pas d'avant, au repos (ecart max %.0e)"
      % (bool((np.diff(r['th'], axis=0) > 0).all()), np.nanmax(np.abs(dth[wr] - r['F'][:-1][wr]))))
print("   comme pendant le foyer (ecart max %.0e) : le geste passe tout entier par le rythme." % np.nanmax(np.abs(dth[wf] - r['F'][:-1][wf])))
print("   valeurs attendues pour un ecart qui tourne librement : d'accord 25 %% du temps ; variance de |cos| = 1/2 - 4/pi^2 = %.4f" % (0.5 - 4 / np.pi ** 2))

# ------------------------------------------------------------------ 1. l'indice de Shanahan, au repos
print("\n1. L'INDICE DE SHANAHAN SUR LA COHERENCE LOCALE, AU REPOS (t 100 a 200, voix 1 a 98, 12 runs du foyer calme)")
rng = np.random.default_rng(0)
lam, chi, lamT, chiT, glob_, globT, sig = [], [], [], [], [], [], []
for c in CENTRES:
    for g in GRAINES:
        x = lire('calme', c, g); R = x['R'][REPOS][:, INT]
        lam.append(np.mean(np.var(R, axis=0))); chi.append(np.mean(np.var(R, axis=1))); sig.append(np.mean(np.std(x['R'][REPOS], axis=1)))
        glob_.append(np.abs(np.exp(1j * x['th'][REPOS]).mean(1)))
        # le temoin : des voix libres, chacune a son rythme moyen de repos, phases de depart au hasard, qui ne se disent rien
        fm = x['F'][REPOS].mean(0); tt = t[REPOS] - t[REPOS][0]
        thT = rng.uniform(0, 2 * np.pi, N)[None, :] + 2 * np.pi * fm[None, :] * tt[:, None]; RT = rloc(thT)[:, INT]
        lamT.append(np.mean(np.var(RT, axis=0))); chiT.append(np.mean(np.var(RT, axis=1))); globT.append(np.abs(np.exp(1j * thT).mean(1)))
print("                                   | metastabilite (variance dans le temps) | indice de chimere (variance entre voix) | coherence globale : moyenne · max")
print("   la FPS au repos                 | %.4f +- %.4f | %.4f +- %.4f | %.3f · %.3f" % (np.mean(lam), np.std(lam), np.mean(chi), np.std(chi), np.mean(glob_), np.max(glob_)))
print("   temoin : voix libres            | %.4f +- %.4f | %.4f +- %.4f | %.3f · %.3f" % (np.mean(lamT), np.std(lamT), np.mean(chiT), np.std(chiT), np.mean(globT), np.max(globT)))
print("   (le contraste des coherences locales que lit la garde, sigma_Rloc : %.3f ; ecart type de |cos| libre : %.3f)" % (np.mean(sig), np.sqrt(0.5 - 4 / np.pi ** 2)))

# ------------------------------------------------------------------ 2. s'attarder et repartir
print("\n2. S'ATTARDER ET REPARTIR : part du temps ou les deux voisines sont d'accord (libre = 25 %, verrouille = 100 %)")
print("   et tours de l'ecart par 10 u.t. (0 = elle ne repart pas) ; duree mediane · max d'un episode d'accord (u.t.)")
for cond, titre in (('calme', "foyer CALME"), ('bat2', "foyer qui BAT (periode 2 u.t.)"), ('bat10', "foyer qui BAT (periode 10 u.t.)")):
    if not os.path.exists(os.path.join(D, f'res_ou_{cond}_c14_s12345.npz')):
        continue
    print(f"   {titre}")
    print("     centre | ou                  | repos avant      | pendant le foyer                    | apres (t > T1 + 20)")
    print("            |                     | accord · tours   | accord · tours · episode med · max  | accord · tours")
    for c in CENTRES:
        n = np.arange(N); zones = (('coeur (centre +-2)', INT[np.abs(INT - c) <= 2]), ('lisiere (3 a 6)', INT[(np.abs(INT - c) >= 3) & (np.abs(INT - c) <= 6)]),
                                   ('loin (20 et plus)', INT[np.abs(INT - c) >= 20]))
        X = [lire(cond, c, g) for g in GRAINES]
        for nom, vx in zones:
            lig = []
            for a, b in ((100, T0), (T0 + 10, T1), (T1 + 20, t[-1] + 1)):
                w = fen(a, b); dur = (min(b, t[-1]) - a)
                acc = np.mean([(x['R'][w][:, vx] > ACCORD).mean() for x in X])
                trs = np.mean([np.mean([tours(x['th'], w, v) for v in vx]) for x in X]) * 10.0 / dur
                lig.append((acc, trs))
            w = fen(T0 + 10, T1); ep = [e_ for x in X for v in vx for e_ in episodes(x['R'][w][:, v] > ACCORD, dt)]
            print("     %6d | %-19s | %4.0f %% · %4.2f   | %4.0f %% · %4.2f · %5.1f · %5.1f       | %4.0f %% · %4.2f"
                  % (c, nom, 100 * lig[0][0], lig[0][1], 100 * lig[1][0], lig[1][1], np.median(ep) if ep else 0, np.max(ep) if ep else 0, 100 * lig[2][0], lig[2][1]))
    print("     (pendant le foyer : on laisse 10 u.t. a l'ilot pour se former)")

# ------------------------------------------------------------------ 3. l'îlot verrouillé, le chœur entier, et l'après
print("\n3. FOYER CALME : taille de l'ilot tenu, coherence du choeur entier, et pourquoi l'accord reste apres le foyer")
print("   centre | voix d'accord plus de 90 % du temps pendant le foyer | coherence globale du choeur : repos -> foyer (max) | apres : saillance au coeur · attachement lu · entree · ou va le rappel")
for c in CENTRES:
    k, g0, g1, gm, sa, ma, ia, ra = [], [], [], [], [], [], [], []
    for g in GRAINES:
        x = lire('calme', c, g); d = np.load(os.path.join(D, f'res_ou_calme_c{c}_s{g}.npz'), allow_pickle=True)
        wf = fen(T0 + 10, T1); wa = fen(T1 + 20, t[-1] + 1); coeur = np.abs(np.arange(N) - c) <= 2
        k.append(int(((x['R'][wf][:, INT] > ACCORD).mean(0) > 0.9).sum()))
        G = np.abs(np.exp(1j * x['th']).mean(1)); g0.append(G[REPOS].mean()); g1.append(G[wf].mean()); gm.append(G[wf].max())
        m = np.maximum(d['m'].astype(float), d['m_long'].astype(float))
        sa.append(x['s'][wa][:, coeur].mean()); ma.append(m[wa][:, coeur].mean()); ia.append(d['In'].astype(float)[wa][:, coeur].mean())
        rr = d['rappel'][wa].astype(float); ra.append(np.nanmean(rr) if np.isfinite(rr).any() else np.nan)
    print("   %6d | %s | %.3f -> %.3f (%.3f) | %.2f · %.2f · %.2f · voix %.0f" % (c, ' · '.join(str(v) for v in k), np.mean(g0), np.mean(g1), np.max(gm), np.mean(sa), np.mean(ma), np.mean(ia), np.nanmean(ra)))
x = np.load(os.path.join(D, 'res_ou_bat2_c50_s12345.npz'), allow_pickle=True); wa = fen(T1 + 20, t[-1] + 1)
print("   foyer qui bat (centre 50) : apres, saillance au coeur %.2f, attachement %.2f, rappel : %s"
      % (x['s'].astype(float)[wa][:, 48:53].mean(), np.maximum(x['m'], x['m_long']).astype(float)[wa][:, 48:53].mean(), 'aucun' if not np.isfinite(x['rappel'][wa].astype(float)).any() else 'oui'))

print("\nLECTURE (ecrite apres avoir lu ; paris du message a Andrea, 02/01, 13 h 40)")
print("   1. Pari tenu : l'indice est haut au repos (0,093) et le temoin de voix libres a le meme (0,092 ; attendu pour un ecart qui tourne")
print("      librement : 0,095). Au repos, par ces indices, la FPS ne se distingue pas de voix qui ne se disent rien : elle bat. Le contraste")
print("      que lit la garde (sigma_Rloc = 0,307) est celui d'un battement libre (0,308). C'est ce que le jumeau avait vu le 21/09.")
print("   2. Pari tenu : au repos l'ecart tourne librement (d'accord 24 a 27 % du temps).")
print("   3. Sous un foyer calme. Le coeur verrouille : vrai aux lieux lents (100 % et 90 %, presque plus de tours), FAUX aux lieux rapides")
print("      (75 %, un tour toutes les 50 u.t. environ) : la, meme le coeur s'attarde et repart. La lisiere est entre les deux partout")
print("      (38 a 79 %, l'ecart tourne encore) : pari tenu. « Tout redevient libre apres » : FAUX. Vingt u.t. apres le depart du foyer, le")
print("      coeur est encore d'accord 38 a 73 % du temps : dans le silence, elle revient a ce qu'elle a cheri (le rappel pointe le lieu du")
print("      foyer, l'attachement y est haut, l'entree est retombee). Le foyer qui bat, qu'elle ne cherit pas, ne laisse rien : 25 %.")
print("   L'ilot verrouille est grand au lieu lent (8 a 10 voix) et petit aux lieux rapides (1 a 4) : le penchant des sections 26 a 28, vu")
print("   par les phases. Le choeur entier ne se synchronise jamais (coherence globale 0,09 au repos, 0,11 a 0,14 sous le foyer, max 0,37).")
