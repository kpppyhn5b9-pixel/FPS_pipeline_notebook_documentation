"""Question 6 : ce que la garde lit vraiment au repos. Temoins enregistres, fonctions du moteur, hors ligne.
 (1) structure fixe ou battement : decomposition de la variance de Rloc(t, n) ;
 (2) les paires de voisines accrochees du repos (PLV) et ce que Rloc en voit ;
 (3) substitut : chaque voix decalee dans le temps independamment (toutes les relations entre voix detruites) ;
 (4) excursions spontanees de sigma / repos vers le seuil 0.8, temps de correlation ;
 (5) phases au hasard a N = 100 et N = 30 : part des tirages ou la garde freinerait.
usage : python3 q6_repos.py           (ecrit q6_repos.txt a cote)"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import numpy as np
from lib_garde import build_neigh, rloc_series, rloc, replay_guard, load, guard_of

neigh, _, _ = build_neigh(12345)
lines = []; P = lines.append
rng = np.random.default_rng(7)
def plv(th, lag):
    return np.abs(np.exp(1j * (th[:, :-lag] - th[:, lag:])).mean(axis=0))

P("(1) Repos, t dans [100, 200) : la dispersion de Rloc vient-elle d'une carte fixe (des voix toujours coherentes, d'autres jamais) ou d'un battement (chaque voix passe de 0 a 1) ?")
P("graine | variance totale de Rloc(t, n) | part 'carte fixe' = variance entre voix des moyennes dans le temps | part 'battement' = moyenne sur les voix de la variance dans le temps | "
  "Rloc moyen dans le temps, par voix : min, centiles 10 50 90, max | voix a moyenne > 0.9 | voix a moyenne < 0.3 | sigma_Rloc instantane moyen | sigma des moyennes par voix (ce que lirait une garde lissee sur 100 u.t.)")
keep = {}
for seed in (12345, 7, 777):
    d = load(f'tem_s{seed}'); t = d['t']; m = (t >= 100) & (t < 200); th = d['theta'][m]
    R = rloc_series(th, neigh); keep[seed] = (d, t, th, R)
    Rv = R[:, :99]                                    # la voix 99 (sans voisine, Rloc = 1 par convention) est mise a part
    tot = Rv.var(); fixe = Rv.mean(axis=0).var(); bat = Rv.var(axis=0).mean(); mt = Rv.mean(axis=0)
    q = np.percentile(mt, [10, 50, 90])
    P(f"{seed:6d} | {tot:.4f} | {100 * fixe / tot:4.1f} % | {100 * bat / tot:4.1f} % | {mt.min():.2f}, {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}, {mt.max():.2f} | {int((mt > 0.9).sum())} | {int((mt < 0.3).sum())} | {R.std(axis=1).mean():.4f} | {R.mean(axis=0).std():.4f}")

P("\n(2) Les accrochages du repos, t dans [100, 200) : paires de voisines (n, n+1), et paires (n-1, n+1) — les seules que Rloc_n lit")
P("graine | paires (n, n+1) a PLV > 0.8 (sur 99) | paires (n-1, n+1) a PLV > 0.8 (sur 98) | voix n dont (n-1,n) ET (n,n+1) sont accrochees | pour les voix dans une paire accrochee : Rloc moyen, variance dans le temps | pour les autres voix : Rloc moyen, variance dans le temps | "
  "sigma_Rloc instantane moyen : toutes les voix / seulement les voix d'une paire accrochee / seulement les autres")
for seed in (12345, 7, 777):
    d, t, th, R = keep[seed]
    p1 = plv(th, 1); p2 = plv(th, 2)
    L1 = p1 > 0.8; inpair = np.zeros(100, bool); inpair[:-1] |= L1; inpair[1:] |= L1; inpair[99] = False
    both = np.zeros(100, bool); both[1:99] = L1[:-1] & L1[1:]
    oth = ~inpair; oth[99] = False
    P(f"{seed:6d} | {int(L1.sum())} | {int((p2 > 0.8).sum())} | {int(both.sum())} | {R[:, inpair].mean():.3f}, {R[:, inpair].var(axis=0).mean():.4f} ({int(inpair.sum())} voix) | {R[:, oth].mean():.3f}, {R[:, oth].var(axis=0).mean():.4f} ({int(oth.sum())} voix) | "
      f"{R.std(axis=1).mean():.4f} / {R[:, inpair].std(axis=1).mean():.4f} / {R[:, oth].std(axis=1).mean():.4f}")
    if seed == 12345:
        P(f"         (graine 12345 : paires accrochees n = {np.nonzero(L1)[0].tolist()} ; voix au centre d'un triplet accroche : {np.nonzero(both)[0].tolist()} ; "
          f"Rloc moyen de ces voix : {', '.join('%.2f' % R[:, n].mean() for n in np.nonzero(both)[0])})")

P("\n(3) Substitut : chaque voix garde sa propre trajectoire de phase mais est decalee dans le temps d'un delai tire au hasard (0 a 100 u.t., circulaire sur [100, 200)) ;")
P("    toutes les relations entre voix (paires accrochees comprises) sont detruites, les rythmes propres restent. 20 substituts par graine.")
P("graine | paires (n, n+1) a PLV > 0.8 : reel / substitut | sigma_Rloc moyen : reel / substitut (moyenne ± ecart-type entre substituts) | sigma x repos : reel / substitut | mu_Rloc : reel / substitut | garde moyenne : reel / substitut")
for seed in (12345, 7, 777):
    d, t, th, R = keep[seed]; ref = float(np.load(f'{_OUT}/sig_tem_s{seed}.npz')['ref'])
    ss = []; mus = []; npairs = []; gs = []
    for _ in range(20):
        sh = rng.integers(0, th.shape[0], 100); ths = np.stack([np.roll(th[:, n], sh[n]) for n in range(100)], axis=1)
        Rs = rloc_series(ths, neigh); sg = Rs.std(axis=1); ss.append(sg.mean()); mus.append(Rs.mean()); npairs.append(int((plv(ths, 1) > 0.8).sum())); gs.append(np.mean([guard_of(x, ref) for x in sg]))
    sg0 = R.std(axis=1)
    P(f"{seed:6d} | {int((plv(th, 1) > 0.8).sum())} / {np.mean(npairs):.1f} | {sg0.mean():.4f} / {np.mean(ss):.4f} ± {np.std(ss):.4f} | {sg0.mean() / ref:.3f} / {np.mean(ss) / ref:.3f} | {R.mean():.3f} / {np.mean(mus):.3f} | "
      f"{np.mean([guard_of(x, ref) for x in sg0]):.4f} / {np.mean(gs):.4f}")

P("\n(4) Excursions spontanees du temoin (aucun stimulus), t >= 60 (2800 pas) : sigma x repos")
P("graine | moyenne | ecart-type | centiles 0.1 1 5 | minimum (t) | pas sous 0.85 | pas sous 0.80 | distance du seuil 0.8 en ecarts-types | temps de correlation de sigma (autocorrelation tombee a 1/e), en u.t.")
for seed in (12345, 7, 777):
    z = np.load(f'{_OUT}/sig_tem_s{seed}.npz'); t = z['t']; x = (z['sig'] / z['ref'])[t >= 60]; tt = t[t >= 60]
    y = x - x.mean(); ac = np.correlate(y, y, 'full')[len(y) - 1:]; ac = ac / ac[0]; k = int(np.argmax(ac < 1 / np.e))
    q = np.percentile(x, [0.1, 1, 5])
    P(f"{seed:6d} | {x.mean():.4f} | {x.std():.4f} | {q[0]:.3f} {q[1]:.3f} {q[2]:.3f} | {x.min():.4f} ({tt[np.argmin(x)]:.1f}) | {int((x < 0.85).sum())} | {int((x < 0.8).sum())} | {(x.mean() - 0.8) / x.std():.2f} | {k * 0.1:.1f}")
z = np.load((_OUT + '/sig_tem_s12345.npz')); t = z['t']; sg = z['sig']
k80 = int(np.argmax(sg >= 0.8 * float(z['ref'])))
P(f"   depart (graine 12345) : sigma = {sg[0]:.4f} a t = 0 (toutes les phases egales), passe 0.8 x repos pour la premiere fois a t = {t[k80]:.1f} ; "
  f"sur [0, 40) : moyenne {sg[:400].mean():.4f} ; sur [20, 40) : moyenne {sg[200:400].mean():.4f}, min {sg[200:400].min():.4f} ; la reference est prise sur [40, 60) : min {sg[400:600].min():.4f}, mediane {np.median(sg[400:600]):.4f}, max {sg[400:600].max():.4f}")

P("\n(5) Phases tirees au hasard (aucune structure), voisinages du moteur : part des tirages ou la garde lirait moins de 1, selon N (reference = mediane des tirages)")
P("N | sigma_Rloc : moyenne, ecart-type | sigma / mediane : centile 1, minimum | tirages sous 0.8 (garde < 1) | tirages sous 0.65 (garde < 0.5)")
for N in (100, 30):
    ng, _, _ = build_neigh(12345, N); S = np.array([np.std(rloc(rng.uniform(0, 2 * np.pi, N), ng)) for _ in range(100000)]); r = S / np.median(S)
    P(f"{N:3d} | {S.mean():.4f}, {S.std():.4f} | {np.percentile(r, 1):.3f}, {r.min():.3f} | {100 * np.mean(r < 0.8):.3f} % | {100 * np.mean(r < 0.65):.4f} %")
open((_OUT + '/q6_repos.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
