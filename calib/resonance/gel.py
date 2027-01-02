# -*- coding: utf-8 -*-
"""
Le côté « gel » de la cloche (02/01/2027) -- relecture seule : rien n'est relancé, rien n'est modifié.

La cloche (metrics.py) note la dispersion du signal, std(somme des sorties) / racine de N, autour d'un centre (0,0157) : 5 dans
la bande, et elle baisse des DEUX côtés. Côté haut : l'emballement (sections 31 et 32). Côté bas : le « gel », par deux chemins
d'après la note du code : la chute d'amplitude, ou l'annulation des voix entre elles (opposition de phase).
Nos notes ne contiennent aucune étude de ce côté (relu avant : seulement sa définition).

On relit tous les enregistrements des dossiers donnés :
  1. la cloche est-elle déjà passée SOUS sa bande (repli centre / valeur >= 1,35) ? combien de temps, jusqu'où, dans quoi ?
  2. dans les runs où l'amplitude est enregistrée : l'amplitude moyenne du chœur est-elle tombée sous son repos ?
  3. quand la cloche est basse, lequel des deux chemins : l'amplitude a baissé, ou les voix s'annulent (somme plus petite que
     pour des voix indépendantes de même amplitude) ?

Pari écrit avant (message à Andréa, 02/01, 15 h 02) : jamais en usage ; s'il y a un gel quelque part, du côté des entrées très
agitées, où l'enveloppe pourrait rabattre l'amplitude.

Usage : python gel.py <dossier> [<dossier> ...]
"""
import sys, os, glob, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import metrics     # lecture seule : le centre et les barreaux de la cloche

CENTRE = float(metrics.DISPERSION_NORM_CENTER); BARREAUX = tuple(metrics.DISPERSION_FOLD_FACTORS)
DOSSIERS = sys.argv[1:]


def note_bas(v):
    """La note de la cloche pour une valeur SOUS le centre (repli = centre / valeur)."""
    r = CENTRE / v; return 5 - sum(r >= b for b in BARREAUX)


par = collections.defaultdict(list); bas = []; amp = []; chem = []; ecoutes = []; vus = set()
for dos in DOSSIERS:
    k = os.path.basename(os.path.normpath(dos))
    for f in sorted(glob.glob(os.path.join(dos, '*.npz'))):
        try:
            d = np.load(f, allow_pickle=True)
        except Exception:
            continue
        fs = set(d.files)
        if 'disp' not in fs or 't' not in fs:
            continue
        t = np.asarray(d['t'], dtype=float); v = np.asarray(d['disp'], dtype=float)
        if v.ndim != 1 or len(v) != len(t) or len(t) < 700:
            continue
        dt = float(d['dt']) if 'dt' in fs else float(t[1] - t[0]); ok = np.isfinite(v) & (t >= 60)
        if not ok.any():
            continue
        x = v[ok]; mn = float(x.min()); sous = x < CENTRE / BARREAUX[0]
        par[k].append((os.path.basename(f), mn / CENTRE, float(sous.mean()), float(np.median(x)) / CENTRE, float(x.max()) / CENTRE))
        if sous.any():
            bas.append((k, os.path.basename(f), mn / CENTRE, note_bas(mn), sous.sum() * dt, str(d['cond']) if 'cond' in fs else ''))
            if 'O' in fs and getattr(d['O'], 'ndim', 0) == 2 and os.path.basename(f) not in vus:      # une ecoute : le chemin se lit sur les sorties
                vus.add(os.path.basename(f)); O = d['O'].astype(float); w = int(round(10.0 / dt)); L = []
                for a in range(int(60 / dt), len(t) - w + 1, w):
                    X = O[a:a + w]; indep = np.sqrt(X.var(0).mean()); reel = X.sum(1).std() / np.sqrt(X.shape[1])
                    L.append((t[a], np.nanmin(v[a:a + w]) / CENTRE, indep / CENTRE, reel / indep))
                ecoutes.append((os.path.basename(f), np.array(L), float(d['t_debut']) if 't_debut' in fs else np.nan, float(d['T_text']) if 'T_text' in fs else np.nan))
        if 'A' in fs and 'theta' in fs and getattr(d['A'], 'ndim', 0) == 2 and 'T0' in fs:
            A = d['A'].astype(float); T0 = float(d['T0']); rep = (t >= 100) & (t < T0); st = t >= T0; am = np.nanmean(A, axis=1)
            if rep.sum() > 10:                           # le chœur frémit au repos : on compare creux à creux, dans le même run
                amp.append((k, os.path.basename(f), float(np.nanmin(am[st]) / np.nanmin(am[rep])), float(np.nanmean(am[st & (t < float(d['T1']))]) / np.nanmean(am[rep]))))
            # le chemin : la cloche attendue pour des voix INDEPENDANTES de meme amplitude vaut rms(A) / racine de 2
            w = int(round(10.0 / dt)); O = A * np.sin(d['theta'].astype(float))
            for a in range(int(60 / dt), len(t) - w + 1, w):
                if np.isfinite(v[a + w - 1]):
                    indep = np.sqrt(np.nanmean(A[a:a + w] ** 2) / 2.0); reel = O[a:a + w].sum(1).std() / np.sqrt(A.shape[1])
                    chem.append((reel / CENTRE, indep / CENTRE, reel / indep))

n = sum(len(v) for v in par.values())
print("1. LA CLOCHE EST-ELLE DEJA PASSEE SOUS SA BANDE ?  %d enregistrements (runs et ecoutes), a partir de t = 60" % n)
print("   centre %.4f ; sous la bande = valeur < centre / %.2f = %.4f (note 4) ; notes 3, 2, 1 sous centre / %s" % (CENTRE, BARREAUX[0], CENTRE / BARREAUX[0], ' · '.join('%.2f' % b for b in BARREAUX[1:])))
print("   dossier   | fichiers | valeur la plus basse / centre | mediane des medianes / centre | valeur la plus haute / centre | fichiers passes sous la bande")
for k in sorted(par):
    L = par[k]
    print("   %-9s | %4d | %.2f | %.2f | %.2f | %d" % (k, len(L), min(x[1] for x in L), np.median([x[3] for x in L]), max(x[4] for x in L), sum(x[2] > 0 for x in L)))
tous = [x for L in par.values() for x in L]
print("   en tout : la valeur la plus basse vaut %.2f x le centre (la bande commence a %.2f) ; %d enregistrements sur %d sont passes sous la bande"
      % (min(x[1] for x in tous), 1 / BARREAUX[0], len(bas), n))
if bas:
    print("   les plus bas :")
    for k, f, r, nt, dur, cond in sorted(bas, key=lambda x: x[2])[:12]:
        print("     %-9s %-34s | %.2f x le centre, note %d | %.1f u.t. sous la bande | %s" % (k, f, r, nt, dur, cond))

print("\n2. L'AMPLITUDE MOYENNE DU CHOEUR dans les %d runs ou elle est enregistree : son creux pendant ou apres le stimulus / son creux au repos du meme run" % len(amp))
if amp:
    a = np.array([(x[2], x[3]) for x in amp])
    print("   mediane %.2f ; runs ou le creux descend sous 0,9 x celui du repos : %d ; sous 0,8 x : %d ; amplitude moyenne pendant le stimulus / au repos : mediane %.2f"
          % (np.median(a[:, 0]), (a[:, 0] < 0.9).sum(), (a[:, 0] < 0.8).sum(), np.median(a[:, 1])))
    for x in sorted(amp, key=lambda y: y[2])[:3]:
        print("     %.2f  %s / %s" % (x[2], x[0], x[1]))

print("\n3. LEQUEL DES DEUX CHEMINS ?  par fenetres de 10 u.t., dans les runs : cloche reelle contre cloche attendue pour des voix independantes")
if chem:
    c = np.array(chem)
    print("   %d fenetres ; rapport reel / independantes : mediane %.2f, centile 1 : %.2f, minimum %.2f (1 = ni accord ni annulation ; < 1 = les voix s'annulent)"
          % (len(c), np.median(c[:, 2]), np.quantile(c[:, 2], 0.01), c[:, 2].min()))
    b = c[c[:, 0] < 1 / BARREAUX[0]]
    print("   fenetres ou la cloche reelle (non lissee) est sous la bande : %d sur %d" % (len(b), len(c)))

print("\n4. LES ECOUTES PASSEES SOUS LA BANDE : lequel des deux chemins ? (lu sur les sorties, par fenetres de 10 u.t.)")
for nom, L, t0, T in ecoutes:
    rep = L[L[:, 0] < max(t0 - 10, 70)] if np.isfinite(t0) and t0 > 80 else L[:1]
    print("   %s (texte de t = %.0f a %.0f) ; avant : voix independantes %.2f x le centre" % (nom, t0, t0 + T, np.median(rep[:, 2])))
    for x in L[L[:, 1] < 0.80]:
        print("     t = %3.0f | cloche du moteur %.2f x le centre | attendue pour des voix independantes de meme amplitude %.2f | reel / independantes %.2f" % tuple(x))
print("   (reel / independantes proche de 1 : les voix ne s'annulent pas ; c'est l'amplitude qui a baisse)")

print("\nLECTURE (ecrite apres avoir lu)")
print("   Pari tenu : en usage, la cloche ne passe jamais sous sa bande. Sur 547 enregistrements, seules deux ecoutes distinctes y passent (note 4,")
print("   au plus bas 0,67 x le centre, 7 a 14 u.t.), toutes deux avec une VARIANTE DU PONT essayee les 27 et 28/12 : une scene lente (SCENE = 40 ou 10),")
print("   des directions voisines (VOISINES = 6), sans habitude. Ce n'est pas une entree plus forte (son maximum par mot est plus petit que l'ordinaire) :")
print("   c'est sa forme. Le chemin : l'amplitude, qui y baisse de pres de moitie pendant une trentaine d'u.t. puis revient ; les voix ne s'annulent pas.")
print("   Dans les runs, aucun creux sous")
print("   la bande ; l'amplitude ne baisse (creux a 0,80 x) que dans le quasi-unisson provoque de la section 31. L'annulation entre voix n'a ete")
print("   vue nulle part de facon tenue (reel / independantes : 0,95 en mediane, jamais sous 0,70 sur 10 u.t.).")
print("   Non verifie : par ou l'amplitude baisse sous cette variante du pont (l'enveloppe, qui lit l'ecart entre l'attendu et la sortie, est une piste).")
