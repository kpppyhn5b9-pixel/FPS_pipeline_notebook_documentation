"""Question 2, temoin renforce : ce que le MOTEUR passe lui-meme a attention_guard (sigma, sigma_ref), lu en memoire.
Meme montage que calib/resonance/run_res.py pour le temoin (graine donnee, T = 340, aucun foyer), mais le processus
s'arrete apres NSTOP pas (t = 0 .. (NSTOP-1)*dt) : seul le debut du run est rejoue (~25 s), assez pour voir la reference
se poser (t >= 60). Le moteur n'est pas modifie : deux fonctions de dynamics sont enveloppees en memoire, comme le banc.
Sortie : <FPS_OUT>/moteur_debut_s<seed>.npz (theta, sigma et ref vus par le moteur, garde renvoyee).
usage : python3 q2b_temoin_moteur.py [seed] [NSTOP]"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import sys, os, json, io, contextlib, tempfile, shutil, random
sys.dont_write_bytecode = True
import numpy as np
ROOT = os.environ.get('FPS_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))); sys.path.insert(0, ROOT)
OUT = _OUT
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 12345
NSTOP = int(sys.argv[2]) if len(sys.argv) > 2 else 650
with contextlib.redirect_stdout(io.StringIO()):
    import simulate, init, dynamics
cfg = json.load(open(os.path.join(ROOT, 'config.json'))); cfg['system']['T'] = 340; cfg['system']['seed'] = seed
cfg['analysis'] = {**cfg.get('analysis', {}), 'compare_kuramoto': False}
C = {'theta': [], 'sig': [], 'ref': [], 'g': []}
tmp = tempfile.mkdtemp(dir=OUT, prefix='tmp_run_')
_lc = dynamics.local_coherence
def lc(theta, neigh):
    C['theta'].append(np.asarray(theta, dtype=float).copy()); return _lc(theta, neigh)
dynamics.local_coherence = lc
_ag = dynamics.attention_guard
def ag(sigma, sigma_ref):
    g = _ag(sigma, sigma_ref)
    C['sig'].append(float(sigma)); C['ref'].append(np.nan if sigma_ref is None else float(sigma_ref)); C['g'].append(g)
    if len(C['g']) >= NSTOP:
        np.savez_compressed(f'{OUT}/moteur_debut_s{seed}.npz', theta=np.array(C['theta']), sig=np.array(C['sig']), ref=np.array(C['ref']), garde=np.array(C['g']))
        sys.stderr.write(f'arret volontaire apres {NSTOP} pas ; appels local_coherence {len(C["theta"])}, attention_guard {len(C["g"])}\n')
        os.chdir(OUT); shutil.rmtree(tmp, ignore_errors=True); os._exit(0)
    return g
dynamics.attention_guard = ag
os.chdir(tmp); json.dump(cfg, open('cfg.json', 'w'))
np.random.seed(seed); random.seed(seed)
with contextlib.redirect_stdout(io.StringIO()):
    c = init.load_config('cfg.json'); st = init.init_strates(c); lg = init.setup_logging(c, mode_suffix='FPS')
    simulate.run_fps_simulation(c, st, lg, False)
