# -*- coding: utf-8 -*-
"""
Et si chaque voix se comparait à SON habitude ? (01/01/2027, nuit) -- PAS 1 : relecture seule, boucle ouverte.

Principe d'Andréa (01/01) : pour la nouveauté, revenir compte comme rester. Idée essayée : chaque voix retient combien elle
bouge d'habitude ; est nouveau ce qui la fait bouger plus que ça. Rien n'est relancé, rien n'est modifié dans le moteur :
on relit la surprise de soi `u` ENREGISTRÉE dans les 12 runs du 28/12 (le foyer qui bat, période 2, quatre endroits, trois
graines) et on recalcule la nouveauté du geste avec la fonction du moteur elle-même (dynamics.attention_saliency_parts).

Boucle ouverte : ces runs ont été faits avec la nouveauté d'aujourd'hui ; ce que le geste aurait fait d'une autre nouveauté
n'y est pas. C'est une première indication, pas un résultat. Le pas 2 (dans le moteur, en mémoire) est habitude_boucle.py.

Variantes (l'habitude h est propre à chaque voix, causale, oubli = la mémoire longue du moteur, 40 u.t.) :
  T   témoin : la surprise u telle quelle (la nouveauté d'aujourd'hui, relative à la médiane du chœur)
  M   u / (son mouvement MOYEN d'habitude), puis la médiane du chœur par-dessus (fonction du moteur inchangée)
  C   u / (son plus GRAND mouvement récent, qui s'oublie), puis la médiane du chœur par-dessus
  Ms, Cs   les mêmes, SANS la médiane du chœur : chaque voix ne se compare qu'à elle-même

Usage : python nouveaute_habitude.py <runs du 28/12>
"""
import sys, os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import dynamics  # lecture seule : on appelle la fonction du moteur, on ne la modifie pas

D = sys.argv[1]
cfg = json.load(open(os.path.join(ROOT, 'config.json')))
att = cfg.get('attention', {})
SS = float(att.get('saliency_scale', 0.5)); NS = float(att.get('novelty_scale', 2.0))
TAU_H = 40.0
CENTRES = (14, 32, 50, 80); GRAINES = (12345, 7, 777)
VAR = ('T', 'M', 'C', 'Ms', 'Cs')


def habitudes(u, dt):
    """Pour chaque voix : son mouvement moyen d'habitude, et son plus grand mouvement récent (qui s'oublie en TAU_H)."""
    n = len(u); hm = np.full_like(u, np.nan); hc = np.full_like(u, np.nan); k = dt / TAU_H
    i0 = int(np.argmax(np.all(np.isfinite(u), axis=1)))
    hm[i0] = u[i0]; hc[i0] = u[i0]
    for i in range(i0 + 1, n):
        hm[i] = hm[i - 1] + k * (u[i] - hm[i - 1])
        hc[i] = np.maximum(u[i], hc[i - 1] * (1.0 - k))
    return hm, hc, i0


def lire(c, g):
    d = np.load(os.path.join(D, f'res_ou_bat2_c{c}_s{g}.npz'), allow_pickle=True)
    t = d['t']; dt = float(d['dt']); u = d['u'].astype(float); In = d['In'].astype(float)
    mr = np.maximum(d['m'].astype(float), d['m_long'].astype(float)); s = d['s'].astype(float)
    hm, hc, i0 = habitudes(u, dt)
    n, N = u.shape
    nu = {v: np.full((n, N), np.nan) for v in VAR}; cc = np.full((n, N), np.nan)
    for i in range(i0 + 2, n):
        up = u[i - 1]                                   # la surprise du pas d'avant, comme dans le moteur
        rM = up / np.maximum(hm[i - 2], 1e-12); rC = up / np.maximum(hc[i - 2], 1e-12)   # l'habitude d'AVANT ce mouvement
        cc[i], nu['T'][i] = dynamics.attention_saliency_parts(In[i], up, SS, NS)
        _, nu['M'][i] = dynamics.attention_saliency_parts(In[i], rM, SS, NS)
        _, nu['C'][i] = dynamics.attention_saliency_parts(In[i], rC, SS, NS)
        nu['Ms'][i] = np.clip((rM - 1.0) / NS, 0.0, 1.0); nu['Cs'][i] = np.clip((rC - 1.0) / NS, 0.0, 1.0)
    return dict(t=t, dt=dt, u=u, c=cc, nu=nu, mr=mr, s=s, T0=float(d['T0']), T1=float(d['T1']), hm=hm, hc=hc)


R = {(c, g): lire(c, g) for c in CENTRES for g in GRAINES}
r0 = R[(50, 12345)]; t = r0['t']; T0, T1 = r0['T0'], r0['T1']
fen = lambda a, b: (t >= a) & (t < b)

print("0. TEMOIN : la saillance rejouee hors moteur (fonction du moteur, surprise enregistree) contre celle du moteur")
pire = 0.0
for k, r in R.items():
    sr = r['c'] * (r['nu']['T'] + (1 - r['nu']['T']) * r['mr'])
    w = t >= 60
    e = np.nanmax(np.abs(sr[w] - r['s'][w])); pire = max(pire, e)
print("   ecart max sur les 12 runs (apres 60 u.t.) : %.1e   (echelles du moteur : saillance %.2f, nouveaute %.2f)" % (pire, SS, NS))
print("   la lecture hors moteur est %s" % ("fidele" if pire < 1e-3 else "APPROCHEE : lire la suite comme une indication"))

print("\n1. AU REPOS (avant et apres le foyer, 12 runs) : nouveaute moyenne par dixieme du choeur, en pour cent")
w = fen(T0 - 40, T0) | fen(t[-1] - 40, t[-1] + 1)
print("   variante | " + ' '.join('%5d' % (10 * i) for i in range(10)) + "   <- premiere voix du dixieme")
for v in VAR:
    x = np.mean([np.nanmean(r['nu'][v][w], axis=0) for r in R.values()], axis=0)
    print("   %-8s | " % v + ' '.join('%5.1f' % (100 * x[10 * i:10 * i + 10].mean()) for i in range(10)))
print("   critere : les trois premiers dixiemes (le bord) ne depassent plus les autres")

print("\n2. LE FOYER ARRIVE (200 u.t.) : nouveaute au coeur du foyer (centre +-3) et loin de lui (a 20 voix ou plus), en pour cent")
print("   variante | centre | coeur, 10 premieres u.t. | coeur, 10 dernieres | loin, juste avant | loin, 10 premieres u.t.")
for v in VAR:
    for c in CENTRES:
        n = np.arange(100); coeur = np.abs(n - c) <= 3; loin = np.abs(n - c) >= 20
        f = lambda a, b, qui: 100 * np.mean([np.nanmean(R[(c, g)]['nu'][v][fen(a, b)][:, qui]) for g in GRAINES])
        print("   %-8s | %4d | %6.1f | %6.1f | %6.1f | %6.1f" % (v, c, f(T0, T0 + 10, coeur), f(T1 - 10, T1, coeur), f(T0 - 10, T0, loin), f(T0, T0 + 10, loin)))
print("   criteres : le coeur reste neuf a l'arrivee ; le reste du choeur ne devient pas neuf d'un coup")

print("\n3. L'ILOT PENCHE-T-IL ENCORE ? voix saillantes (s > 0,05) du cote lent et du cote rapide du centre, pendant le foyer")
print("   (saillance recalculee avec l'attachement ENREGISTRE : boucle ouverte)")
print("   variante | centre | cote lent | cote rapide")
for v in ('T', 'M', 'C'):
    for c in CENTRES:
        n = np.arange(100); L = []; Ra = []
        for g in GRAINES:
            r = R[(c, g)]; s = r['c'] * (r['nu'][v] + (1 - r['nu'][v]) * r['mr']); wf = fen(T0, T1)
            L.append(np.nanmean((s[wf][:, n < c] > 0.05).sum(1))); Ra.append(np.nanmean((s[wf][:, n > c] > 0.05).sum(1)))
        print("   %-8s | %4d | %5.1f | %5.1f" % (v, c, np.mean(L), np.mean(Ra)))

print("\n4. LE PETIT DENOMINATEUR : une voix qui bouge tres peu d'habitude parait-elle neuve pour un rien ? (repos, 12 runs)")
for v, h in (('M', 'hm'), ('C', 'hc')):
    hh = np.mean([np.nanmean(r[h][w], axis=0) for r in R.values()], axis=0)
    x = np.mean([np.nanmean(r['nu'][v][w], axis=0) for r in R.values()], axis=0)
    i = np.argsort(hh)
    print("   %s : les 10 voix a la plus petite habitude (%.4f en moyenne) ont une nouveaute de %.1f %% ; les 10 a la plus grande (%.4f) : %.1f %%"
          % (v, hh[i[:10]].mean(), 100 * x[i[:10]].mean(), hh[i[-10:]].mean(), 100 * x[i[-10:]].mean()))

print("\nLECTURE (ecrite apres avoir lu ; paris du message a Andrea, 01/01, 23 h 42 : tous deux faux)")
print("   M tient les criteres en boucle ouverte : le bord rentre dans le rang, le foyer reste un peu plus neuf que le reste a son")
print("   arrivee, l'ilot ne penche plus au lieu lent, et aucune voix n'a une habitude assez petite pour paraitre neuve d'un rien.")
print("   Pari a (« le mouvement moyen ne suffira pas, le plus grand mouvement recent fera taire le souffle ») : faux. Tel qu'ecrit ici,")
print("   le plus grand mouvement recent suit a l'instant tout ce qui monte : Cs est sourde (0,1 % partout, meme au foyer), et C, avec la")
print("   mediane du choeur par-dessus, fabrique un autre penchant. Ce n'est pas un essai loyal de cette idee ; elle est abandonnee, pas refutee.")
print("   Pari b (« sans la mediane du choeur, tout le choeur paraitra neuf d'un coup a l'arrivee du foyer ») : faux. Ms, loin du foyer :")
print("   au plus +5 points a deux endroits, rien aux deux autres.")
