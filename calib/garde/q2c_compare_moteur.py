"""Question 2, temoin renforce (lecture) : compare ce que le moteur a passe a attention_guard pendant les NSTOP premiers pas
(moteur_debut_s<seed>.npz, produit par q2b_temoin_moteur.py) a (i) theta enregistre dans res_tem_s<seed>.npz,
(ii) sigma et reference rejoues hors ligne.  usage : python3 q2c_compare_moteur.py [seed]"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import sys, numpy as np
from lib_garde import build_neigh, rloc_series, replay_guard, load
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 12345
m = np.load(f'{_OUT}/moteur_debut_s{seed}.npz'); d = load(f'tem_s{seed}')
n = len(m['sig']); t = d['t'][:n]
neigh, _, _ = build_neigh(seed)
e_th = float(np.max(np.abs(m['theta'] - d['theta'][:n])))
sig_off = rloc_series(d['theta'][:n], neigh).std(axis=1)
g_off, ref_off, nref = replay_guard(t, sig_off)
e_sig = float(np.max(np.abs(sig_off - m['sig'])))
k_first = int(np.argmax(~np.isnan(m['ref']))); ref_eng = float(m['ref'][k_first])
print(f'graine {seed} · {n} pas rejoues (t = 0 .. {t[-1]:.1f})')
print(f'(i)   theta vu par le moteur ici  vs  theta enregistre dans res_tem_s{seed}.npz : ecart max {e_th:.3e}  ->', 'PASS' if e_th < 1e-9 else 'FAIL')
print(f'(ii)  sigma passe a attention_guard par le moteur  vs  std(local_coherence(theta enregistre)) : ecart max {e_sig:.3e}  ->', 'PASS' if e_sig < 1e-12 else 'FAIL')
print(f'(iii) reference : None jusqu\'au pas {k_first - 1} (t = {t[k_first - 1]:.1f}), posee au pas {k_first} (t = {t[k_first]:.1f}) ; moteur {ref_eng:.12f}  vs  hors ligne {ref_off:.12f} (mediane de {nref} valeurs, t dans [40, 60)) : ecart {abs(ref_eng - ref_off):.3e}  ->', 'PASS' if abs(ref_eng - ref_off) < 1e-12 else 'FAIL')
print(f'      reference constante ensuite : {bool(np.all(m["ref"][k_first:] == ref_eng))}')
e_g = float(np.max(np.abs(g_off - m['garde'])))
print(f'(iv)  garde renvoyee par le moteur vs rejouee : ecart max {e_g:.3e} ; garde journalisee (res) sur ces pas : ecart max {float(np.max(np.abs(d["garde"][:n] - m["garde"]))):.3e}  ->', 'PASS' if e_g < 1e-12 else 'FAIL')
print(f'      sigma sur [40,60) : min {sig_off[400:600].min():.4f}  mediane {np.median(sig_off[400:600]):.4f}  max {sig_off[400:600].max():.4f} ; sigma sur [0,40) : min {sig_off[:400].min():.4f} max {sig_off[:400].max():.4f}')
