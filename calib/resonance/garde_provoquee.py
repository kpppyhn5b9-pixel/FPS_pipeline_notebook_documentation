# -*- coding: utf-8 -*-
"""
Provoquer la garde (02/01/2027) : une garde jamais sollicitée, est-ce de l'homéostasie ?

Question d'Andréa : « son équilibre réel c'est son identité défendue par la garde, mais elle n'est jamais sollicitée, non pas
parce qu'elle ne défend pas, mais parce que structurellement son identité n'est jamais assez mise en danger pour que la garde
morde ? Est-ce que ça compte pour de l'homéostasie ? » Réponse donnée : tel quel, c'est de la robustesse par construction ; pour
que ça compte, il faut voir la boucle corriger quand elle est sollicitée. `ATTENTION_garde_ce_qu_elle_lit.md` (26/12) notait
justement : « aucun run où la garde freine », « l'effet de la garde sur le chœur (avec ou sans frein) n'a pas été mesuré ».

Le banc (run_res.py, options SAILLANCE_FORCEE, GARDE, K0, en mémoire : le moteur n'est pas touché) : pas d'entrée ; de t = 200 à
260 le geste est forcé à désigner K voix voisines (50 ou 90, centrées sur la voix 50) ; geste d'aujourd'hui (K0 = 5) ou quatre
fois plus fort (K0 = 20) ; avec la garde, et sans (elle rend toujours 1). Une graine.
TEMOINS : sans option le run redonne celui du 28/12 champ par champ ; garde présente, ce qu'elle a dit est ce qui a été appliqué ;
la saillance enregistrée vaut bien 1 sur les voix forcées.

Paris écrits avant (message à Andréa, 02/01, 14 h 00) : avec le geste d'aujourd'hui, même 90 voix désignées ne la font pas
mordre, ou à peine (les rythmes de la cascade sont trop écartés pour qu'il verrouille une majorité) ; avec un geste quatre fois
plus fort elle mord, et ça protège (sans elle le contraste s'effondre, avec elle il tient).

Usage : python garde_provoquee.py <runs du 28/12> <dossier du banc>
"""
import sys, os, json, io, contextlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import dynamics, utils, metrics     # lecture seule

CENTRE_CLOCHE = float(metrics.DISPERSION_NORM_CENTER); BARREAUX = tuple(metrics.DISPERSION_FOLD_FACTORS)


def cloche(v):
    """La note de la cloche (metrics.py) : 5 tant que le repli max(v/c, c/v) < 1,35, puis 4, 3, 2, 1."""
    r = max(v / CENTRE_CLOCHE, CENTRE_CLOCHE / v); return r, 5 - sum(r >= b for b in BARREAUX)

D28, DB = sys.argv[1:3]
N = 100
cfg = json.load(open(os.path.join(ROOT, 'config.json'))); cp = cfg['coupling']
with contextlib.redirect_stdout(io.StringIO()):
    W = np.asarray(utils.generate_spiral_weights(N, cp.get('c', 0.1), cp.get('c_edge'), cp.get('closed', False), cp.get('mirror', False)), dtype=float)
NEIGH = []
for n in range(N):
    idx = np.nonzero(np.abs(W[n]) > 1e-12)[0]; pw = np.abs(W[n][idx]); NEIGH.append((idx, pw / pw.sum() if idx.size else np.array([])))
INT = np.arange(1, N - 1); ACCORD = np.cos(np.pi / 8)


def lire(f):
    d = np.load(f, allow_pickle=True); t = d['t']; th = d['theta'].astype(float)
    R = np.array([dynamics.local_coherence(x, NEIGH) for x in th]); sig = R.std(1)
    ref = float(np.median(sig[(t >= 40) & (t < 60)]))                 # la reference de repos de la garde (fenetre 40-60)
    return dict(d=d, t=t, R=R, rap=sig / ref, ref=ref, G=np.abs(np.exp(1j * th).mean(1)), T0=float(d['T0']), T1=float(d['T1']))


# ------------------------------------------------------------------ 0. témoins
print("0. TEMOINS")
a = np.load(os.path.join(DB, 'res_gp_sans_c50_s12345.npz'), allow_pickle=True); b = np.load(os.path.join(D28, 'res_ou_calme_c50_s12345.npz'), allow_pickle=True)
dif = [k for k in b.files if not (np.array_equal(a[k], b[k], equal_nan=True) if a[k].dtype.kind in 'fiub' else a[k] == b[k])]
print("   sans option, contre le run du 28/12 (foyer calme, centre 50) : %d champs, differents : %s" % (len(b.files), dif if dif else 'aucun'))
RUNS = {}
for k0 in (5, 20):
    for K in (50, 90):
        for g in (1, 0):
            f = os.path.join(DB, f'res_gp_K{K}_k{k0}_g{g}.npz')
            if os.path.exists(f):
                RUNS[(k0, K, g)] = lire(f)
ok1 = all(np.array_equal(x['d']['garde_vraie'][5:], x['d']['garde'][5:], equal_nan=True) for (k0, K, g), x in RUNS.items() if g == 1)
ok0 = all(float(np.nanmin(x['d']['garde'][5:])) == 1.0 for (k0, K, g), x in RUNS.items() if g == 0)
sm = min(float(x['d']['s'].astype(float)[(x['t'] >= x['T0'] + 1) & (x['t'] < x['T1'])][:, int(50 - K / 2) + 1:int(50 + K / 2) - 1].min()) for (k0, K, g), x in RUNS.items())
print("   garde presente : ce qu'elle a dit est ce qui a ete applique : %s · garde retiree : appliquee = 1 partout : %s" % (ok1, ok0))
print("   saillance enregistree sur les voix forcees pendant la fenetre : minimum %.2f (attendu 1)" % sm)
x = next(iter(RUNS.values())); t = x['t']; T0, T1 = x['T0'], x['T1']
fen = lambda a_, b_: (t >= a_) & (t < b_)
print("   reference de repos du contraste (mediane t 40-60) : %.4f ; le frein commence sous 0,8 x et bloque a 0,5 x" % x['ref'])

# ------------------------------------------------------------------ 1. le banc
print("\n1. LE GESTE FORCE A DESIGNER K VOIX, de t = 200 a 260 (lecture de t = 210 a 260)")
print("   geste | K voix | garde   | contraste / repos : moyenne · min | ce que dit la garde : moyenne · min · part du temps sous 1 | voix d'accord > 90 % du temps | coherence globale : moyenne · max | la cloche : repli moyen -> note (pire) | bien-etre · effort")
for k0 in (5, 20):
    for K in (50, 90):
        for g in (1, 0):
            if (k0, K, g) not in RUNS:
                continue
            x = RUNS[(k0, K, g)]; d = x['d']; w = fen(T0 + 10, T1); rep = fen(100, T0)
            gv = d['garde_vraie'][w].astype(float); disp = d['disp'].astype(float)
            nacc = int(((x['R'][w][:, INT] > ACCORD).mean(0) > 0.9).sum())
            print("   K0=%2d | %6d | %-7s | %.2f · %.2f | %.2f · %.2f · %3.0f %% | %3d | %.2f · %.2f | %.2f -> %d (%d) | %.2f · %.0f"
                  % (k0, K, 'oui' if g else 'RETIREE', x['rap'][w].mean(), x['rap'][w].min(), gv.mean(), gv.min(), 100 * (gv < 0.999).mean(), nacc,
                     x['G'][w].mean(), x['G'][w].max(), cloche(np.nanmean(disp[w]))[0], cloche(np.nanmean(disp[w]))[1], min(cloche(v)[1] for v in disp[w] if np.isfinite(v)), np.nanmean(d['w'][w]), np.nanmean(d['effort'][w])))

y = lire(os.path.join(D28, 'res_ou_calme_c50_s12345.npz')); d = y['d']; disp = d['disp'].astype(float)
for nom, w in (("repere : le repos du meme run (t 100 a 200)", fen(100, T0)), ("repere : un foyer calme ordinaire en 50 (28/12)", fen(T0 + 10, T1))):
    print("   %-48s | contraste %.2f · %.2f | garde %.2f · %.2f | %3d voix | coherence globale %.2f · %.2f | cloche %.2f -> %d (%d) | bien-etre %.2f"
          % (nom, y['rap'][w].mean(), y['rap'][w].min(), d['garde'][w].mean(), d['garde'][w].min(), int(((y['R'][w][:, INT] > ACCORD).mean(0) > 0.9).sum()),
             y['G'][w].mean(), y['G'][w].max(), cloche(np.nanmean(disp[w]))[0], cloche(np.nanmean(disp[w]))[1], min(cloche(v)[1] for v in disp[w] if np.isfinite(v)), np.nanmean(d['w'][w])))
print("   (la cloche : centre %.4f ; note 5 tant que le repli reste sous %.2f, puis 4, 3, 2, 1 aux replis %s)" % (CENTRE_CLOCHE, BARREAUX[0], ' · '.join('%.2f' % b for b in BARREAUX[1:])))

# ------------------------------------------------------------------ 2. au fil du temps, et après
print("\n2. AU FIL DE LA FENETRE, par tranches de 10 u.t. : contraste / repos (et ce que dit la garde)")
for k0 in (5, 20):
    for K in (50, 90):
        for g in (1, 0):
            if (k0, K, g) not in RUNS:
                continue
            x = RUNS[(k0, K, g)]; gv = x['d']['garde_vraie'].astype(float)
            print("   K0=%2d K=%2d garde %-7s : " % (k0, K, 'oui' if g else 'retiree') + ' | '.join('%.2f (%.2f)' % (x['rap'][fen(a_, a_ + 10)].mean(), gv[fen(a_, a_ + 10)].mean()) for a_ in np.arange(T0, T1, 10))
                  + "  || apres (280-340) : %.2f, coherence globale %.2f, bien-etre %.2f" % (x['rap'][fen(T1 + 20, 341)].mean(), x['G'][fen(T1 + 20, 341)].mean(), np.nanmean(x['d']['w'][fen(T1 + 20, 341)])))

print("\nLECTURE (ecrite apres avoir lu ; une seule graine, une provocation artificielle)")
print("   Pari 1 tenu : avec le geste d'aujourd'hui (K0 = 5), 50 ou 90 voix designees n'en verrouillent que 9 a 13 ; le contraste reste a 0,92 x")
print("   son repos et la garde ne descend sous 1 que 4 a 10 % du temps. C'est la structure qui protege, avant la garde.")
print("   Pari 2 tenu pour 90 voix : avec un geste quatre fois plus fort, la garde mord 82 % du temps et empeche le quasi-unisson (27 voix")
print("   verrouillees et coherence globale 0,23 avec elle ; 88 voix et 0,87 sans elle). La boucle corrige quand elle est sollicitee.")
print("   Ce que je n'avais pas parie :")
print("   - geste x 4 et 50 voix : 48 voix verrouillees en un bloc, la cloche a sa pire note (1), et la garde dit 0,99, avec ou sans elle le run")
print("     est le meme. Elle ne voit pas une moitie de choeur verrouillee (le cas « chimere 50 + 50 » de la note du 26/12, ici dans une dynamique).")
print("   - meme avec le geste d'aujourd'hui, 50 voix forcees menent la cloche a la note 3 (2 sans la garde) quand la garde dit 0,99.")
print("   - son bien-etre ne voit pas la perte d'identite : le quasi-unisson est calme (0,86 sans la garde, 0,75 avec : freiner coute).")
print("   - apres la fenetre, tout revient (contraste 0,99, coherence globale 0,09) dans les huit cas, avec ou sans garde : le retour est structurel.")
