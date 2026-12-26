"""Deux petits fichiers dont p1 et p2 ont besoin, tires d'un temoin sans entree du banc de resonance (run_res.py) :
  plv_repos_s<graine>.npy  accrochage des paires de voisines (n, n+1) au repos, sur t dans [100, 200)
  f_repos_s<graine>.npy    rythme moyen de chaque voix sur la meme fenetre
usage : FPS_RES=<dossier des res_*.npz> FPS_OUT=<dossier de travail> python carte_repos.py [graine]"""
import os, sys, numpy as np
RES = os.environ.get('FPS_RES', '.'); OUT = os.environ.get('FPS_OUT', '.'); g = int(sys.argv[1]) if len(sys.argv) > 1 else 12345
d = np.load(f'{RES}/res_tem_s{g}.npz'); t = d['t']; m = (t >= 100) & (t < 200); th = d['theta'][m]
np.save(f'{OUT}/plv_repos_s{g}.npy', np.abs(np.exp(1j * (th[:, 1:] - th[:, :-1])).mean(0)))
np.save(f'{OUT}/f_repos_s{g}.npy', d['F'][m].mean(0).astype(np.float32))
print('ecrit', f'{OUT}/plv_repos_s{g}.npy', f'{OUT}/f_repos_s{g}.npy')
