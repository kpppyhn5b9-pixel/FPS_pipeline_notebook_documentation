"""Question 2 : temoin. Recalcule Rloc, sigma_Rloc, la reference de repos et la garde hors ligne depuis `theta` enregistre,
et compare a la colonne `garde` journalisee par le moteur. Tous les fichiers res_*.npz sont passes (les 3 temoins d'abord).
usage : python3 q2_temoin.py"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import glob, os, numpy as np
from lib_garde import build_neigh, rloc_series, replay_guard, load, RES

neigh, _, _ = build_neigh(12345)
out = {}
print('fichier | cond | graine | ref rejouee (mediane sigma sur [40,60), n points) | sigma/ref : min, mediane, max sur t>=60 | garde rejouee min | garde journalisee min | ecart max | verdict')
names = ['tem_s12345', 'tem_s7', 'tem_s777'] + sorted(os.path.basename(f)[4:-4] for f in glob.glob(RES + '/res_*.npz') if '_tem_s' not in os.path.basename(f) or '2f' in f)
allok = True
for nm in names:
    d = load(nm); t = d['t']; th = d['theta']; g_log = d['garde']
    R = rloc_series(th, neigh); sig = R.std(axis=1)
    g, ref, nref = replay_guard(t, sig)
    m = t >= 60.0; ratio = sig[m] / ref
    err = float(np.max(np.abs(g - g_log)))
    ok = err < 1e-9; allok &= ok
    out[nm] = dict(ref=ref, sig=sig)
    print(f"{nm:18s} | {str(d['cond']):8s} | {int(d['seed']):5d} | {ref:.6f} ({nref}) | {ratio.min():.4f}, {np.median(ratio):.4f}, {ratio.max():.4f} | {g.min():.4f} | {np.nanmin(g_log):.4f} | {err:.2e} | {'PASS' if ok else 'FAIL'}")
    np.savez_compressed(f'{_OUT}/sig_{nm}.npz', t=t, sig=sig, ref=ref, mu=R.mean(axis=1), garde=g)
print('TOUS PASS' if allok else 'AU MOINS UN FAIL')
print("\nPuissance du temoin : la garde journalisee vaut 1.0 a tous les pas de tous les fichiers ; l'accord dit donc seulement")
print("que sigma/ref rejoue ne passe jamais sous 0.8. Marge la plus etroite (min de sigma/ref sur t>=60, tous fichiers) :")
print('  ', min((float((out[n]['sig'][600:] / out[n]['ref']).min()), n) for n in out))
