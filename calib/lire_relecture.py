"""(05/12) Lire une relecture : A, silence, puis X. Ce que la seconde passe fait aux états de la FPS, comparé à la première.
Pour chaque npz : accroissement de m par strate pendant la 1re lecture et pendant la 2de passe (corrélation : 0.86 = même texte,
−0.01 = sac tenu, nuit du 22/11) ; m max et nombre de lieux (m ≥ 0.3) à la fin de chaque passe ; rappel, soi, porte, silence
pendant la 2de passe ; et la ressemblance entre l'état O moyen des deux passes."""
import sys, json, numpy as np
def passes(d, f):
    tok = d['tok']; rl = json.load(open(f[:-4] + '.json')).get('relecture')
    if not rl: idx = np.where(tok >= 0)[0]; return (idx[0], idx[-1]), None
    n1 = rl['tokens_texte']; n2 = n1 + rl['tokens_silence_entre']
    i1 = np.where((tok >= 0) & (tok < n1))[0]; i2 = np.where(tok >= n2)[0]; return (i1[0], i1[-1]), (i2[0], i2[-1])
if __name__ == '__main__':
    for f in sys.argv[1:]:
      d = np.load(f, allow_pickle=True); m = d['m']; O = d['O']; t = d['t']
      p1, p2 = passes(d, f); nom = f.split('/')[-1].replace('ecoute_modele_L12_', '').replace('_12345.npz', '')
      dm1 = m[p1[1]] - m[p1[0]]; n1 = int((m[p1[1]] >= 0.3).sum())
      if p2 is None: print(f"{nom:52s} 1re passe {t[p1[0]]:.0f}–{t[p1[1]]:.0f} u.t. : m max {m[p1[1]].max():.2f}, lieux {n1}"); continue
      dm2 = m[p2[1]] - m[p2[0]]; n2 = int((m[p2[1]] >= 0.3).sum())
      c = float(np.corrcoef(dm1, dm2)[0, 1]) if dm1.std() > 0 and dm2.std() > 0 else float('nan')
      w2 = slice(p2[0], p2[1] + 1); w1 = slice(p1[0], p1[1] + 1)
      cO = float(np.corrcoef(O[w1].mean(0), O[w2].mean(0))[0, 1])
      rap = float(d['rappel'][w2].mean()); sil = float(d['silence'][w2].mean()); soi = float(d['soi'][w2].mean()); porte = float(np.nanmean(d['porte'][w2]))
      print(f"{nom:52s} 1re {t[p1[0]]:.0f}–{t[p1[1]]:.0f} m max {m[p1[1]].max():.2f} lieux {n1:2d} | 2de {t[p2[0]]:.0f}–{t[p2[1]]:.0f} m max {m[p2[1]].max():.2f} lieux {n2:2d} | corr Δm {c:+.2f} | corr O moyen {cO:+.2f} | 2de passe : rappel {rap:.2f} silence {sil:.2f} soi {soi:.2f} porte {porte:.2f}")
