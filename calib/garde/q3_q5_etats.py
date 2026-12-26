"""Questions 3 et 5 : etats construits, lus par les fonctions du moteur (voisinages du moteur, dynamics.local_coherence,
dynamics.attention_guard), et a cote d'autres lectures simples (R global, amas de phase, indice de chimere, parois).
Aucune simulation : des tirages de phases (graine fixe) et, pour (e), les theta enregistres des temoins au repos.
usage : python3 q3_q5_etats.py            (ecrit q3_q5_etats.txt a cote)"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import numpy as np
from lib_garde import build_neigh, rloc, load, guard_of

N = 100; TWO = 2 * np.pi
neigh, state, _ = build_neigh(12345)
phi_sig = np.array([float(s['phi']) for s in state])            # signatures pentagonales 2pi(n mod 5)/5
REF = {s: float(np.load(f'{_OUT}/sig_tem_s{s}.npz')['ref']) for s in (12345, 7, 777)}
REF0 = REF[12345]
rng = np.random.default_rng(20261226)
NDRAW = 4000


# ---------- lectures ----------
def R_global(th):
    return float(np.abs(np.mean(np.exp(1j * th))))

def n_parois(th, tol=0.5):
    """Nombre de paires de voisines (n, n+1) dont l'ecart de phase depasse tol rad (parois de domaine le long de la chaine)."""
    d = np.angle(np.exp(1j * np.diff(th)))
    return int(np.sum(np.abs(d) > tol))

def amas(th, tol=0.2, nmin=3):
    """Amas de phase sur le cercle : voix reliees de proche en proche (ecart <= tol rad). Renvoie (nombre d'amas d'au moins nmin
    voix ET de largeur <= 1 rad, part des voix dans le plus gros de ces amas)."""
    p = np.sort(np.mod(th, TWO)); gaps = np.diff(np.concatenate([p, [p[0] + TWO]]))
    cuts = np.nonzero(gaps > tol)[0]
    if len(cuts) == 0:
        return (1, 1.0) if (TWO - gaps.max()) <= 1.0 else (0, 0.0)
    k = len(p); start = (cuts[-1] + 1) % k; q = np.roll(p, -start); g = np.roll(gaps, -start)   # commence juste apres une coupure
    sizes = []; widths = []; i0 = 0
    for i in range(k):
        if g[i] > tol:
            sizes.append(i - i0 + 1); widths.append(float(np.sum(g[i0:i]))); i0 = i + 1
    ok = [(s, w) for s, w in zip(sizes, widths) if s >= nmin and w <= 1.0]
    return (len(ok), (max(s for s, _ in ok) / k) if ok else 0.0)

def chimere_blocs(th, L):
    """Indice de chimere instantane (Shanahan 2010, version a un instant) : variance, entre communautes (blocs de L voix
    contigues), du parametre d'ordre local rho_c = |moyenne e^{i theta}| du bloc. Renvoie (moyenne des rho_c, variance ddof=1)."""
    rho = np.abs(np.exp(1j * th).reshape(N // L, L).mean(axis=1))
    return float(rho.mean()), float(rho.var(ddof=1))

def lire(th):
    r = rloc(th, neigh); sig = float(np.std(r)); na, pa = amas(th)
    m10, c10 = chimere_blocs(th, 10); m5, c5 = chimere_blocs(th, 5)
    return dict(sig=sig, mu=float(r.mean()), ratio=sig / REF0, garde=guard_of(sig, REF0), R=R_global(th), parois=n_parois(th),
                amas=na, part=pa, rho10=m10, chi10=c10, rho5=m5, chi5=c5, hi=float(np.mean(r > 0.95)), lo=float(np.mean(r < 0.30)), rl=r)


# ---------- etats construits ----------
def unisson():
    return np.full(N, rng.uniform(0, TWO))

def unisson_phase_integree():
    """Toutes les phases INTEGREES egales ; theta lu par la garde = phase integree + signature pentagonale."""
    return rng.uniform(0, TWO) + phi_sig

def amas_contigus(K, jitter=0.0):
    off = rng.uniform(0, TWO, K); th = np.repeat(off, N // K)
    return th + (rng.normal(0, jitter, N) if jitter > 0 else 0.0)

def amas_alternes(K):
    """K amas coherents, voix distribuees en alternance (n mod K) : amas non contigus."""
    off = rng.uniform(0, TWO, K); return off[np.arange(N) % K]

def amas_hasard(K):
    """K amas coherents, appartenance tiree au hasard voix par voix (amas sans lieu)."""
    off = rng.uniform(0, TWO, K); return off[rng.integers(0, K, N)]

def chimere(ncoh):
    th = rng.uniform(0, TWO, N); th[:ncoh] = rng.uniform(0, TWO); return th

def hasard():
    return rng.uniform(0, TWO, N)

def gradient(q):
    return rng.uniform(0, TWO) + q * np.arange(N)

def stat(gen, nd=NDRAW):
    L = [lire(gen()) for _ in range(nd)]
    out = {k: np.array([x[k] for x in L]) for k in L[0] if k != 'rl'}
    out['rl'] = np.concatenate([x['rl'] for x in L]); return out

def ligne(nom, S):
    q = np.percentile(S['rl'], [5, 25, 50, 75, 95]); g = S['garde']
    return (f"{nom:44s} | {S['rl'].mean():.3f} | {q[0]:.2f} {q[1]:.2f} {q[2]:.2f} {q[3]:.2f} {q[4]:.2f} | {100 * S['hi'].mean():3.0f} % | {100 * S['lo'].mean():3.0f} % | "
            f"{S['sig'].mean():.4f} ± {S['sig'].std():.4f} | {S['ratio'].mean():.3f} [{np.percentile(S['ratio'], 5):.2f} ; {np.percentile(S['ratio'], 95):.2f}] | "
            f"{g.mean():.3f} | {100 * np.mean(g <= 0):3.0f} % | {100 * np.mean(g >= 1):3.0f} %")

def ligne5(nom, S):
    return (f"{nom:44s} | {S['sig'].mean():.3f} | {S['garde'].mean():.2f} | {S['mu'].mean():.3f} | {S['R'].mean():.3f} [{np.percentile(S['R'], 5):.2f} ; {np.percentile(S['R'], 95):.2f}] | "
            f"{S['amas'].mean():5.1f} | {100 * S['part'].mean():3.0f} % | {S['parois'].mean():5.1f} | {S['rho10'].mean():.3f} | {S['chi10'].mean():.4f} | {S['rho5'].mean():.3f} | {S['chi5'].mean():.4f}")

etats = [
    ('(a) unisson', unisson, 200),
    ("(a') phases integrees egales + signatures", unisson_phase_integree, 200),
    ('(b) 2 amas contigus de 50', lambda: amas_contigus(2), NDRAW),
    ('(b) 4 amas contigus de 25', lambda: amas_contigus(4), NDRAW),
    ('(b) 10 amas contigus de 10', lambda: amas_contigus(10), NDRAW),
    ('(b) 10 amas de 10, bruit interne 0.2 rad', lambda: amas_contigus(10, 0.2), NDRAW),
    ('(b) 2 amas alternes (pairs / impairs)', lambda: amas_alternes(2), NDRAW),
    ('(b) 4 amas, appartenance au hasard', lambda: amas_hasard(4), NDRAW),
    ('(c) chimere : 50 coherentes + 50 au hasard', lambda: chimere(50), NDRAW),
    ('(d) phases au hasard', hasard, NDRAW),
    ('(+) gradient constant 1 rad / voix', lambda: gradient(1.0), 200),
]
res = {}
lines = []
P = lines.append
P(f"reference de repos de la garde (mediane de sigma_Rloc sur t dans [40, 60), rejouee = moteur) : graine 12345 {REF[12345]:.4f} · graine 7 {REF[7]:.4f} · graine 777 {REF[777]:.4f}")
P(f"les rapports et la garde ci-dessous sont calcules contre {REF0:.4f} (graine 12345) ; {NDRAW} tirages par etat aleatoire\n")
P("TABLE 3 — ce que la garde lit")
P("etat | Rloc moyen | Rloc : centiles 5 25 50 75 95 | voix a Rloc > 0.95 | voix a Rloc < 0.30 | sigma_Rloc (moyenne ± ecart-type entre tirages) | sigma / repos [5 % ; 95 %] | garde moyenne | tirages garde = 0 | tirages garde = 1")
for nom, gen, nd in etats:
    res[nom] = stat(gen, nd); P(ligne(nom, res[nom]))

# (e) repos reel : chaque pas de t dans [100, 200) des trois temoins est un "tirage"
def repos(seed):
    d = load(f'tem_s{seed}'); t = d['t']; m = (t >= 100) & (t < 200)
    L = [lire(th) for th in d['theta'][m]]
    out = {k: np.array([x[k] for x in L]) for k in L[0] if k != 'rl'}; out['rl'] = np.concatenate([x['rl'] for x in L])
    out['ratio'] = out['sig'] / REF[seed]; out['garde'] = np.array([guard_of(s, REF[seed]) for s in out['sig']]); return out
for s in (12345, 7, 777):
    nom = f'(e) repos reel, graine {s}, t 100-200'; res[nom] = repos(s); P(ligne(nom, res[nom]))

P("\nTABLE 5 — les memes etats, d'autres lectures a cote de sigma_Rloc (moyennes sur les tirages)")
P("etat | sigma_Rloc | garde | mu_Rloc | R global [5 % ; 95 %] | amas de phase (>= 3 voix, largeur <= 1 rad) | part des voix dans le plus gros amas | parois (voisines a plus de 0.5 rad) | "
  "rho moyen par blocs de 10 | indice de chimere blocs de 10 (variance entre blocs) | rho moyen blocs de 5 | indice de chimere blocs de 5")
for nom in res:
    P(ligne5(nom, res[nom]))

# ---------- balayage : taille des amas contigus ----------
P("\nTABLE 3b — amas contigus coherents couvrant tout le choeur, decalages au hasard : taille de l'amas contre voisinage (2 voisines, n-1 et n+1)")
P("taille L | nombre d'amas | part des voix dont le voisinage enjambe une frontiere (mesuree : Rloc < 0.999) | sigma_Rloc | sigma / repos | garde moyenne | tirages garde = 0 | tirages garde = 1 | R global moyen")
for L in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 17, 20, 25, 34, 50, 100):
    def gen(L=L):
        K = int(np.ceil(N / L)); off = rng.uniform(0, TWO, K); return np.repeat(off, L)[:N]
    S = [lire(gen()) for _ in range(2000)]
    sig = np.array([x['sig'] for x in S]); g = np.array([x['garde'] for x in S]); fr = np.mean([np.mean(x['rl'] < 0.999) for x in S]); Rg = np.mean([x['R'] for x in S])
    P(f"{L:4d} | {int(np.ceil(N / L)):3d} | {100 * fr:3.0f} % | {sig.mean():.4f} | {sig.mean() / REF0:.3f} | {g.mean():.3f} | {100 * np.mean(g <= 0):3.0f} % | {100 * np.mean(g >= 1):3.0f} % | {Rg:.3f}")

# ---------- balayage : un bloc coherent de n voix, le reste au hasard ----------
P("\nTABLE 3c — un seul bloc coherent de n voix (0..n-1), les autres au hasard : a partir de quelle part coherente la garde freine")
P("voix coherentes | sigma_Rloc | sigma / repos | garde moyenne | tirages garde = 0 | tirages garde = 1 | R global moyen | mu_Rloc")
for n in (0, 6, 12, 14, 20, 30, 40, 50, 60, 66, 70, 75, 80, 85, 90, 95, 100):
    S = [lire(chimere(n)) for _ in range(2000)]
    sig = np.array([x['sig'] for x in S]); g = np.array([x['garde'] for x in S])
    P(f"{n:4d} | {sig.mean():.4f} | {sig.mean() / REF0:.3f} | {g.mean():.3f} | {100 * np.mean(g <= 0):3.0f} % | {100 * np.mean(g >= 1):3.0f} % | {np.mean([x['R'] for x in S]):.3f} | {np.mean([x['mu'] for x in S]):.3f}")

# ---------- formule fermee de controle ----------
m_, v_ = 2 / np.pi, 0.5 - 4 / np.pi ** 2
P(f"\ncontrole analytique : pour une difference de phase uniforme, |cos(d/2)| a pour moyenne 2/pi = {m_:.4f} et ecart-type sqrt(1/2 - 4/pi^2) = {np.sqrt(v_):.4f} ;")
P("si une part p des voix lit une difference au hasard et le reste lit 1 : sigma^2 = p·v + p(1-p)(1-m)^2")
for p in (1.0, 0.99, 0.86, 0.5, 0.34, 0.19, 0.113, 0.07, 0.03):
    s = np.sqrt(p * v_ + p * (1 - p) * (1 - m_) ** 2); P(f"   p = {p:.3f} -> sigma = {s:.4f}, sigma / repos = {s / REF0:.3f}, garde = {guard_of(s, REF0):.3f}")

# faux freinages : probabilite qu'un tirage de phases au hasard passe sous 0.8 x repos
big = np.array([np.std(rloc(rng.uniform(0, TWO, N), neigh)) for _ in range(100000)]) / REF0
P(f"\nphases au hasard, 100 000 tirages : sigma / repos moyenne {big.mean():.4f}, ecart-type {big.std():.4f}, min {big.min():.4f} ; part des tirages sous 0.8 : {100 * np.mean(big < 0.8):.4f} % ; sous 0.85 : {100 * np.mean(big < 0.85):.3f} %")
open((_OUT + '/q3_q5_etats.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
