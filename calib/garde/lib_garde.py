"""Outils communs (lecture seule du moteur) pour l'etude de la garde.
- reconstruit les voisinages `_rloc_neigh` exactement comme simulate.py l.217-225, a partir de init.init_strates ;
- rejoue hors ligne sigma_Rloc, la reference de repos et la garde a partir des `theta` enregistres.
Rien n'est ecrit dans le depot ; aucune simulation n'est lancee."""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import sys, os, io, json, random, contextlib, tempfile, shutil, warnings
import numpy as np
sys.dont_write_bytecode = True   # ne rien ecrire dans le depot (pas de .pyc)

ROOT = os.environ.get('FPS_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
RES = os.environ.get('FPS_RES', '.')
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    import init, dynamics  # noqa: E402


def build_neigh(seed=12345, N=100):
    """Voisinages du moteur pour une graine donnee (copie des lignes 217-225 de simulate.py)."""
    cfg = json.load(open(os.path.join(ROOT, 'config.json')))
    cfg['system']['seed'] = seed; cfg['system']['N'] = N
    tmp = tempfile.mkdtemp(); p = os.path.join(tmp, 'cfg.json'); json.dump(cfg, open(p, 'w'))
    np.random.seed(seed); random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        c = init.load_config(p); state = init.init_strates(c)
    shutil.rmtree(tmp, ignore_errors=True)
    neigh = []
    for _n in range(N):
        _w = np.asarray(state[_n].get('w', []), dtype=float) if state and len(state) > _n else np.array([])
        _idx = np.nonzero(np.abs(_w) > 1e-12)[0] if _w.size else np.array([], dtype=int)
        if _idx.size:
            _pw = np.abs(_w[_idx]); _pw = _pw / _pw.sum()
        else:
            _pw = np.array([])
        neigh.append((_idx, _pw))
    return neigh, state, c


def rloc(theta, neigh):
    """Rloc par voix, par la fonction du moteur."""
    return dynamics.local_coherence(theta, neigh)


def rloc_series(theta_TN, neigh):
    """Rloc (pas x voix) par la fonction du moteur, pas a pas."""
    return np.array([dynamics.local_coherence(th, neigh) for th in theta_TN])


def replay_guard(t, sig, ref_t0=40.0, ref_t1=60.0):
    """Rejoue simulate.py l.518-522 : reference = mediane de sigma sur [ref_t0, ref_t1), posee au premier pas t >= ref_t1."""
    buf = []; ref = None; g = np.empty(len(t))
    for k in range(len(t)):
        if ref_t0 <= t[k] < ref_t1:
            buf.append(sig[k])
        elif t[k] >= ref_t1 and ref is None and buf:
            ref = float(np.median(buf))
        g[k] = dynamics.attention_guard(sig[k], ref)
    return g, ref, len(buf)


def load(name):
    return np.load(os.path.join(RES, name if name.endswith('.npz') else f'res_{name}.npz'))


def guard_of(sig, ref):
    return dynamics.attention_guard(float(sig), ref)
