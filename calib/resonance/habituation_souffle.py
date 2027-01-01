# -*- coding: utf-8 -*-
"""
La mémoire de soi s'habitue-t-elle à ce qui REVIENT ? (01/01/2027, nuit)

Relecture seule : rien n'est relancé, rien n'est modifié dans le moteur.
Vient de la lecture de Borisyuk et al. (2001), où « familier » veut dire « un rythme déjà appris »
(docs/REFERENCES_litterature.md, entrée 35). Question posée à nos propres runs : le souffle des rythmes
revient à l'identique toutes les 20 u.t. ; la part « rythme » de la surprise de soi finit-elle par s'éteindre ?

Lit le run témoin du banc SURPRISE (bord_spirale.py), identique au run du 28/12 (51 champs sur 51).

Usage : python habituation_souffle.py <dossier du banc SURPRISE>
"""
import sys, os
import numpy as np

D = sys.argv[1]
d = np.load(os.path.join(D, 'res_sp_tout_c50_s12345.npz'), allow_pickle=True)
t = d['t']; dt = float(d['dt']); T0 = float(d['T0']); T1 = float(d['T1'])
F = d['F'].astype(float); uf = d['uf'].astype(float); uA = d['uA'].astype(float); u = d['u'].astype(float)
f = F / F.mean(1, keepdims=True)                      # le rythme relatif au chœur, comme le lit la mémoire de soi
VOIX = (0, 2, 6, 10, 14, 30, 50, 80)
TAU_S, TAU_L, PERIODE = 2.0, 40.0, 20.0               # config : mémoire courte, longue ; période du souffle


def fen(a, b):
    return (t >= a) & (t < b)


def periode(x):
    x = x - x.mean(); sp = np.abs(np.fft.rfft(x)); fr = np.fft.rfftfreq(len(x), dt)
    return 1.0 / fr[1 + int(np.argmax(sp[1:]))]


print("0. TEMOIN")
ok = np.nanmax(np.abs(np.abs(uA) + np.abs(uf) - u))
print("   |uA| + |uf| = u (les deux parts sont bien celles du moteur) : ecart max %.1e" % ok)
print("   foyer entre %g et %g u.t. ; on ne lit que le repos, avant et apres" % (T0, T1))

print("\n1. LA PART RYTHME DE LA SURPRISE S'ETEINT-ELLE ?  |uf| moyen par souffle (tranches de 20 u.t.), pour mille")
bords = np.arange(20.0, t[-1], PERIODE)
for n in (0, 6, 14, 50):
    v = [1000 * np.abs(uf[fen(a, a + PERIODE), n]).mean() for a in bords]
    print("   voix %2d : %s" % (n, ' '.join('%3.0f' % x for x in v)))
print("   (souffles 2 a %d ; le foyer occupe les souffles %d a %d)" % (len(bords) + 1, int(T0 // PERIODE) + 1, int(T1 // PERIODE)))

print("\n2. QUELLE PART DU MOUVEMENT PASSE ?  repos tot [%g, %g[ puis repos tard [%g, fin]" % (T0 - 40, T0, t[-1] - 40))
print("   voix | rythme relatif, creux a crete | |uf| demi-amplitude | part qui passe | periode de uf | attendu (calcul a la main)")
om = 2 * np.pi / PERIODE
for nom, w in (('tot ', fen(T0 - 40, T0)), ('tard', fen(t[-1] - 40, t[-1] + dt))):
    for n in VOIX:
        x = f[w, n]; y = uf[w, n]
        ond = (x.max() - x.min()) / x.mean(); demi = (y.max() - y.min()) / 2
        Fm = F[:, n].mean()
        # la regle du moteur : present lisse sur une periode propre (1/F), courte (tau_s), longue (tau_l) qui suit la courte
        gain = abs(1 / (1 + 1j * om / Fm) * 1 / (1 + 1j * om * TAU_S) * (1 - 1 / (1 + 1j * om * TAU_L)))
        print("   %s v%2d | %5.1f %% | %.4f | %3.0f %% | %5.1f | %3.0f %%" % (nom, n, 100 * ond, demi, 100 * demi / (ond / 2), periode(y), 100 * gain))

print("\n   Lecture : la part rythme de la surprise ne s'eteint pas. Elle bat a la periode du souffle et en laisse passer")
print("   les deux tiers aux quatre cinquiemes, autant au dernier souffle qu'au deuxieme. La memoire de soi s'habitue a")
print("   ce qui RESTE (un niveau nouveau s'efface en une memoire longue), pas a ce qui REVIENT.")
print("   Note de mesure : « creux a crete » vaut 2,83 fois l'ecart type donne section 27 (16,8 % pour la voix 0).")
