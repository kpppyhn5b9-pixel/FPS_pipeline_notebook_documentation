"""Question 4, complement leger : ou tombent les creux de sigma x repos (les moments les plus proches du seuil 0.8) ?
Lit les series sig_*.npz ecrites par q2_temoin.py (aucun recalcul de Rloc).
usage : python3 q4b_creux.py           (ecrit q4b_creux.txt a cote)"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import numpy as np
G = _OUT
lines = []; P = lines.append
runs = ['tem_s12345', 'l6_tenu_s12345', 'l6_disp_s12345', 'bal_c14_s12345', 'bal_c26_s12345', 'bal_c38_s12345', 'bal_c44_s12345', 'bal_c50_s12345', 'bal_c72_s12345', 'ep_c50_s12345',
        'tem_s7', 'l6_tenu_s7', 'l6_disp_s7', 'ep_c50_s7', 'tem_s777', 'l6_tenu_s777', 'l6_disp_s777', 'ep_c50_s777']
def episodes(mask):
    """Nombre d'episodes (suites de pas consecutifs) ou mask est vrai."""
    m = np.asarray(mask, int); return int(np.sum(np.diff(np.concatenate([[0], m])) == 1))
P("run | minimum de sigma x repos sur t >= 60 (instant) | pendant le stimulus [200,260) : minimum (instant), pas sous 0.85, episodes sous 0.85 | hors stimulus (t >= 60) : pas sous 0.85, episodes | sur tout t >= 60 : pas sous 0.80")
tot = {'in': [0, 0], 'out': [0, 0], 'tem': [0, 0]}
for nm in runs:
    z = np.load(f'{G}/sig_{nm}.npz'); t = z['t']; x = z['sig'] / float(z['ref'])
    a = t >= 60; s = (t >= 200) & (t < 260); o = a & ~s
    k = np.argmin(np.where(a, x, 9)); ks = np.argmin(np.where(s, x, 9))
    P(f"{nm:16s} | {x[k]:.4f} (t = {t[k]:.1f}) | {x[ks]:.4f} (t = {t[ks]:.1f}), {int((x[s] < 0.85).sum())} pas, {episodes(x[s] < 0.85)} episode(s) | {int((x[o] < 0.85).sum())} pas, {episodes(x[o] < 0.85)} episode(s) | {int((x[a] < 0.8).sum())}")
    if nm.startswith('tem'):
        tot['tem'][0] += int((x[a] < 0.85).sum()); tot['tem'][1] += int(a.sum())
    else:
        tot['in'][0] += int((x[s] < 0.85).sum()); tot['in'][1] += int(s.sum()); tot['out'][0] += int((x[o] < 0.85).sum()); tot['out'][1] += int(o.sum())
P(f"\ncumul des pas sous 0.85 : temoins, t >= 60 : {tot['tem'][0]} sur {tot['tem'][1]} ({100 * tot['tem'][0] / tot['tem'][1]:.2f} %) ; runs avec stimulus, pendant [200,260) : {tot['in'][0]} sur {tot['in'][1]} ({100 * tot['in'][0] / tot['in'][1]:.2f} %) ; "
  f"memes runs hors stimulus : {tot['out'][0]} sur {tot['out'][1]} ({100 * tot['out'][0] / tot['out'][1]:.2f} %) ; phases au hasard (q3_q5) : 0.37 %")
P("attention : les runs d'une meme graine sont identiques avant t = 200 (leurs creux d'avant 200 sont le meme evenement compte plusieurs fois) ; les pas d'un meme episode ne sont pas independants (temps de correlation 0.7 u.t.).")
open(f'{G}/q4b_creux.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
