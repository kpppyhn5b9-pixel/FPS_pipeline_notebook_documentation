# -*- coding: utf-8 -*-
"""
« Homéostasie » : le second mot à gagner (02/01/2027) -- relecture seule : rien n'est relancé, rien n'est modifié.

Ce que le mot promet, au sens fort : une grandeur (ici son bien-être) qu'elle DEFEND : elle sort peu de sa plage quand on la
bouscule, elle y revient, et c'est dû à un geste correcteur (sans lui, ce serait pire).

Ce que nos notes disaient déjà (relu avant de mesurer) :
  - G et gamma sont inertes : avec ou sans G, même réponse à un trouble (REGULATION_etat_des_lieux.md, 20/12, sections 2 et 3) ;
  - le geste d'attention ne change presque ni le coût ni ce qu'elle chérit (ATTENTION_resonance_du_corps.md, 27/12, section 8) ;
  - la garde n'a jamais freiné dans 33 runs, et sa référence est le niveau de hasard de sa mesure (ATTENTION_garde_ce_qu_elle_lit.md, 26/12).
Ce qui restait à lire : la boucle qui régule, lentement, par l'attachement. Revenir dans le silence à ce qu'elle a chéri lui
coûte-t-il ? Et la garde a-t-elle mordu dans ce qui a été enregistré depuis le 26/12 ?

  1. la garde dans tous les enregistrements des dossiers donnés ;
  2. son bien-être et son effort avant, pendant, après un foyer calme (qu'elle chérit et rappelle) ou qui bat (qu'elle ne chérit pas) ;
  3. dans l'après du foyer calme : en rappel contre hors rappel ;
  4. ce qu'elle chérit contre ce que le foyer lui a coûté (la règle : l'attachement vise une cible tirée du bien-être).

Pari écrit avant de lire 2 et 3 (message à Andréa, 02/01, 13 h 55) : y revenir lui coûte un peu. (Le point 1 avait déjà été
regardé en préparant ; ce n'est pas un pari.)

Usage : python homeostasie.py <runs du 28/12> [<dossier d'enregistrements> ...]
"""
import sys, os, glob
import numpy as np
from scipy.stats import spearmanr

D = sys.argv[1]; DOSSIERS = sys.argv[2:]
CENTRES = (14, 32, 50, 80); GRAINES = (12345, 7, 777)

# ------------------------------------------------------------------ 1. la garde, partout
if DOSSIERS:
    n = 0; sous = 0; pire = 1.0; part = 0.0
    for dos in DOSSIERS:
        for f in sorted(glob.glob(os.path.join(dos, '*.npz'))):
            try:
                d = np.load(f, allow_pickle=True)
                if 'garde' not in d.files:
                    continue
                g = np.asarray(d['garde'], dtype=float)
            except Exception:
                continue
            if g.ndim != 1 or g.size < 10:
                continue
            g = g[np.isfinite(g)]
            if not g.size:
                continue
            n += 1; pire = min(pire, float(g.min())); p = float((g < 0.999).mean()); part = max(part, p); sous += int(g.min() < 0.999)
    print("1. LA GARDE DANS %d ENREGISTREMENTS (%d dossiers de travail, runs et ecoutes du 20/12 au 02/01)" % (n, len(DOSSIERS)))
    print("   elle passe sous 1 dans %d enregistrements ; au pire %.1f %% du temps d'un enregistrement ; valeur la plus basse : %.2f" % (sous, 100 * part, pire))
    print("   (0 = geste bloque, 1 = libre ; le frein commence quand le contraste des coherences locales tombe sous 0,8 fois son repos)")
else:
    print("1. LA GARDE : aucun dossier donne")


def lire(cond, c, g):
    d = np.load(os.path.join(D, f'res_ou_{cond}_c{c}_s{g}.npz'), allow_pickle=True); t = d['t']; T0 = float(d['T0']); T1 = float(d['T1'])
    f = lambda a, b: (t >= a) & (t < b); w = d['w'].astype(float); ef = d['effort'].astype(float)
    coeur = np.abs(np.arange(100) - c) <= 2; s = d['s'].astype(float); rap = np.isfinite(d['rappel'].astype(float))
    m = np.maximum(d['m'].astype(float), d['m_long'].astype(float)); ap = f(T1 + 20, t[-1] + 1)
    return dict(w0=np.nanmean(w[f(100, T0)]), w1=np.nanmean(w[f(T0 + 10, T1)]), w2=np.nanmean(w[ap]), w2min=np.nanmin(w[ap]),
                e0=np.nanmean(ef[f(100, T0)]), e1=np.nanmean(ef[f(T0 + 10, T1)]), e2=np.nanmean(ef[ap]),
                s2=s[ap][:, coeur].mean(), rap=rap[ap].mean(), m_fin=m[f(T1 - 5, T1)][:, coeur].mean(),
                w_rap=np.nanmean(w[ap][rap[ap]]) if rap[ap].any() else np.nan, w_hors=np.nanmean(w[ap][~rap[ap]]) if (~rap[ap]).any() else np.nan)


# ------------------------------------------------------------------ 2. avant, pendant, après
print("\n2. SON BIEN-ETRE ET SON EFFORT : repos (t 100 a 200) -> pendant le foyer -> apres (20 u.t. apres son depart, jusqu'a la fin)")
print("   foyer | centre | bien-etre : repos -> pendant -> apres (min) | effort : repos -> pendant -> apres | apres : saillance au coeur · part du temps en rappel")
R = {}
for cond in ('calme', 'bat2', 'bat10'):
    if not os.path.exists(os.path.join(D, f'res_ou_{cond}_c14_s12345.npz')):
        continue
    for c in CENTRES:
        X = [lire(cond, c, g) for g in GRAINES]; R[(cond, c)] = X; m = lambda k: np.mean([x[k] for x in X])
        print("   %-5s | %4d | %.3f -> %.3f -> %.3f (%.2f) | %4.0f -> %4.0f -> %4.0f | %.2f · %3.0f %%"
              % (cond, c, m('w0'), m('w1'), m('w2'), min(x['w2min'] for x in X), m('e0'), m('e1'), m('e2'), m('s2'), 100 * m('rap')))

# ------------------------------------------------------------------ 3. revenir coûte-t-il ?
print("\n3. REVENIR A CE QU'ELLE A CHERI LUI COUTE-T-IL ?  bien-etre apres le foyer")
print("   centre | apres un foyer calme (elle y revient) | apres un foyer qui bat (elle ne revient a rien) | ecart | dans l'apres du foyer calme : en rappel · hors rappel")
for c in CENTRES:
    a = np.mean([x['w2'] for x in R[('calme', c)]]); b = np.mean([x['w2'] for x in R[('bat2', c)]])
    print("   %6d | %.3f | %.3f | %+.3f | %.3f · %.3f" % (c, a, b, a - b, np.nanmean([x['w_rap'] for x in R[('calme', c)]]), np.nanmean([x['w_hors'] for x in R[('calme', c)]])))

# ------------------------------------------------------------------ 4. ce qu'elle chérit contre ce que ça lui a coûté
X = [(x['w1'], x['m_fin']) for c in CENTRES for x in R[('calme', c)]]; X = np.array(X); r, p = spearmanr(X[:, 0], X[:, 1])
print("\n4. CE QU'ELLE CHERIT CONTRE CE QUE LE FOYER LUI A COUTE (12 foyers calmes)")
print("   bien-etre pendant le foyer : %.2f a %.2f ; attachement au coeur a la fin du foyer : %.2f a %.2f ; rho de Spearman = %+.2f (p = %.4f)"
      % (X[:, 0].min(), X[:, 0].max(), X[:, 1].min(), X[:, 1].max(), r, p))
print("   par lieu (14 · 32 · 50 · 80) : bien-etre pendant " + ' · '.join('%.2f' % np.mean([x['w1'] for x in R[('calme', c)]]) for c in CENTRES)
      + " ; attachement " + ' · '.join('%.2f' % np.mean([x['m_fin'] for x in R[('calme', c)]]) for c in CENTRES))
print("   Ce n'est pas une decouverte : c'est la regle (dynamics.cherished_attach : m va vers une cible tiree du bien-etre), verifiee en boucle.")

print("\nLECTURE (ecrite apres avoir lu)")
print("   Pendant un foyer, son bien-etre tombe tant que l'entree dure (0,94 -> 0,47 a 0,82 selon le foyer et le lieu). Il remonte apres")
print("   (0,88 a 0,97), pareil qu'elle revienne ou non a quelque chose. Pari « y revenir lui coute un peu » : pas vu (ecarts de -0,01 a")
print("   +0,02, sans signe constant ; en rappel contre hors rappel : -0,02 a +0,03). Ce que le bien-etre fait : il ecrit ce qu'elle")
print("   cherit (moins la ou ca coute plus). Elle ne le DEFEND pas : aucun geste correcteur n'agit dessus aujourd'hui.")
