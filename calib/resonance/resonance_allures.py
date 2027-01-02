# -*- coding: utf-8 -*-
"""
Répond-elle plus fort quand l'allure d'un battement tombe sur le rythme propre du lieu ? (02/01/2027) -- relecture seule.

Le fil : le « quand », une mémoire du rythme (la note à contretemps d'Andréa ; la porte qui compte ce qui revient pour moitié ;
son idée pour gamma : s'accorder à ce qui est régulier et qui compte). Spéculation de départ : son chœur est déjà une banque de
rythmes ; une entrée qui bat à un rythme pourrait être reconnue par les voix qui battent au même, par résonance.

DEJA FAIT, relu avant : la section « le signal dit-il où » (28/12) a cherché cette résonance sur UNE mesure, la tenue (part du
temps où son geste écarte), avec les allures 0,4 et 0,2 choisies au pas des voix 32 et 80. Conclusion : pas de résonance.
Ce script relit les mêmes 72 runs (rien n'est relancé) pour ce que le 28/12 n'a pas regardé :
  1. TEMOIN : le tableau de la tenue du 28/12 est redonné ;
  2. la réponse elle-même, par lieu et par allure : amplitude, surprise de soi, rythme, coût ; avec, pour chaque mesure, ce
     qui reste une fois ôtés l'effet du lieu et celui de l'allure, lu aux trois cases où l'allure tombe sur le rythme du lieu ;
  3. l'accord direct : le rythme du coeur se déplace-t-il vers celui du battement ? sa phase se cale-t-elle sur l'horloge du
     battement (avec un témoin : une horloge fausse) ?

Pari écrit avant (message à Andréa, 02/01, 16 h 40) : non, nulle part ; l'entrée arrive par l'amplitude, rien ne porte son
rythme jusqu'à la phase d'une voix ; un motif aux allures rapides ferait d'abord soupçonner le pas de temps.

Usage : python resonance_allures.py <runs du 28/12>
"""
import sys, os
import numpy as np

D = sys.argv[1]
CENTRES = (14, 32, 50, 80); GRAINES = (12345, 7, 777)
ALLURES = (('bat10', 10.0), ('bat2', 2.0), ('bat06', 0.6), ('bat04', 0.4), ('bat02', 0.2))
N = 100


def lire(cond, c, g):
    f = os.path.join(D, f'res_ou_{cond}_c{c}_s{g}.npz'); d = np.load(f, allow_pickle=True)
    t = d['t']; dt = float(d['dt']); T0 = float(d['T0']); T1 = float(d['T1']); P = float(d['periode'])
    r = d['lect_resserrement'][(t >= T0) & (t < T1)]; ok = np.isfinite(r)          # la tenue, lue comme dans les bancs precedents (bord_spirale.lire)
    x = dict(ecarte=100.0 * np.mean(r[ok] > 1.0))
    coeur = np.abs(np.arange(N) - c) <= 2; rep = (t >= 100) & (t < T0); foy = (t >= T0 + 10) & (t < T1)
    A = d['A'].astype(float); F = d['F'].astype(float); u = d['u'].astype(float); th = d['theta'].astype(float)
    x.update(P=P, a=np.nanmean(A[foy][:, coeur]) / np.nanmean(A[rep][:, coeur]),
             mod=np.nanmean(A[foy][:, coeur].std(0) / A[foy][:, coeur].mean(0)),
             u=np.nanmean(u[foy][:, coeur]) / np.nanmean(u[rep][:, coeur]),
             f_rep=float(np.nanmean(F[rep][:, c])), dF=float(np.nanmean(F[foy][:, coeur]) - np.nanmean(F[rep][:, coeur])),
             w_=float(np.nanmean(d['w'][foy])), eff=float(np.nanmean(d['effort'][foy])))
    if P > 0:
        fb = 1.0 / P
        x['vers'] = float(np.mean(np.abs(np.nanmean(F[foy][:, coeur], 0) - fb) - np.abs(np.nanmean(F[rep][:, coeur], 0) - fb)))
        # la phase se cale-t-elle sur l'horloge du battement ? (et sur une horloge fausse, 1,37 fois plus lente : le temoin)
        def cale(w, per):
            return float(np.mean(np.abs(np.exp(1j * (th[w][:, coeur] - 2 * np.pi * t[w][:, None] / per)).mean(0))))
        x.update(plv=cale(foy, P), plv_rep=cale(rep, P), plv_faux=cale(foy, P * 1.37))
    return x


R = {(a, c, g): lire(a, c, g) for a, _ in ALLURES + (('calme', 0.0),) for c in CENTRES for g in GRAINES}
moy = lambda a, c, k: float(np.mean([R[(a, c, g)][k] for g in GRAINES]))
propre = {c: 1.0 / moy('calme', c, 'f_rep') for c in CENTRES}
# les cases ou l'allure tombe sur le rythme propre du lieu (la plus proche de chaque lieu, si elle est a moins de 25 %)
CASES = []
for c in CENTRES:
    a, P = min(ALLURES, key=lambda x: abs(np.log(x[1] / propre[c])))
    if abs(np.log(P / propre[c])) < np.log(1.25):
        CASES.append((a, c))

print("0. LES LIEUX ET LES ALLURES")
print("   periode propre des voix au repos : " + ' · '.join('lieu %d : %.2f' % (c, propre[c]) for c in CENTRES) + "  (elle ondule de +- 25 % avec le souffle)")
print("   allures du battement : " + ' · '.join('%g' % P for _, P in ALLURES) + " u.t. ; pas de temps 0,1 u.t. : l'allure 0,2 tient en deux pas, 0,4 en quatre")
print("   cases ou l'allure tombe sur le rythme du lieu : " + ' · '.join('(lieu %d, periode %g)' % (c, dict(ALLURES)[a]) for a, c in CASES))

print("\n1. TEMOIN : la tenue (part du temps lisible ou son geste ecarte, %), comme le 28/12")
print("   allure        | " + ' | '.join('lieu %2d' % c for c in CENTRES))
for a, P in (('calme', 0.0),) + ALLURES:
    print("   %-13s | " % ('calme' if P == 0 else 'periode %g' % P) + ' | '.join('%7.0f' % moy(a, c, 'ecarte') for c in CENTRES))
print("   (tableau du 28/12 : calme 1 · 3 · 10 · 9 ; 10 : 23 · 47 · 50 · 44 ; 2 : 19 · 54 · 65 · 67 ; 0,6 : 14 · 56 · 64 · 61 ; 0,4 : 14 · 56 · 65 · 64 ; 0,2 : 14 · 60 · 65 · 59)")


def table(k, titre, fmt='%7.2f'):
    M = np.array([[moy(a, c, k) for c in CENTRES] for a, _ in ALLURES])
    Rz = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()          # ce qui reste, lieu et allure otes
    print("   " + titre)
    for i, (a, P) in enumerate(ALLURES):
        print("     periode %-4g | " % P + ' | '.join(fmt % v for v in M[i]) + "   || reste : " + ' '.join('%+6.2f' % v for v in Rz[i]))
    s = Rz.std(); cs = [Rz[[x[0] for x in ALLURES].index(a), CENTRES.index(c)] for a, c in CASES]
    print("     aux cases ou l'allure tombe sur le rythme du lieu, le reste vaut : " + ' · '.join('%+.2f' % v for v in cs) + "  (ecart type de tous les restes : %.2f)" % s)
    return cs, s


print("\n2. LA REPONSE ELLE-MEME, au coeur du foyer (centre +- 2), de t = 210 a 260, trois graines ; colonnes : lieux 14 · 32 · 50 · 80")
VU = []
for k, titre in (('a', "amplitude moyenne, rapportee au repos"), ('mod', "battement de l'amplitude (ecart type / moyenne)"), ('u', "surprise de soi, rapportee au repos"),
                 ('dF', "rythme : allume moins repos (cycles par u.t.)"), ('w_', "son bien-etre pendant le foyer"), ('ecarte', "la tenue : son geste ecarte (%)")):
    VU.append((titre, table(k, titre, '%7.2f' if k != 'ecarte' else '%7.0f')))

print("\n3. L'ACCORD DIRECT")
print("   a) le rythme du coeur se deplace-t-il VERS celui du battement ? (negatif = il s'en rapproche ; cycles par u.t.)")
table('vers', "ecart au rythme du battement : pendant moins au repos")
print("   b) la phase du coeur se cale-t-elle sur l'horloge du battement ? (0 = pas du tout, 1 = tout a fait)")
print("     allure        | " + ' | '.join('lieu %2d : pendant · repos · horloge fausse' % c for c in CENTRES))
for a, P in ALLURES:
    print("     periode %-5g | " % P + ' | '.join('       %.2f · %.2f · %.2f          ' % (moy(a, c, 'plv'), moy(a, c, 'plv_rep'), moy(a, c, 'plv_faux')) for c in CENTRES))
print("     aux cases ou l'allure tombe sur le rythme du lieu : " + ' · '.join('(lieu %d, %g) %.2f contre %.2f au repos' % (c, dict(ALLURES)[a], moy(a, c, 'plv'), moy(a, c, 'plv_rep')) for a, c in CASES))

print("\nLECTURE (ecrite apres avoir lu)")
print("   Temoin : le tableau de la tenue du 28/12 est redonne case pour case.")
print("   Pari tenu : pas de resonance, sur aucune mesure. Aux trois cases ou l'allure tombe sur le rythme du lieu, ce qui reste une fois otes le lieu et")
print("   l'allure ne depasse pas ce qui reste ailleurs (amplitude +0,01 · 0,00 · +0,01 ; surprise +0,06 · -0,02 · -0,13 ; bien-etre +0,01 · -0,03 · -0,02).")
print("   Pas d'accord direct non plus : la phase ne se cale pas sur l'horloge du battement (0,07 a 0,14 aux cases accordees, contre 0,04 a 0,07 au repos et")
print("   jusqu'a 0,15 pour une horloge fausse de periode voisine : c'est ce que donne une frequence proche, sans lien ; un vrai calage donnerait pres de 1).")
print("   Le fait le plus net : le deplacement du rythme pendant le foyer est le meme pour les cinq allures, au centieme (-0,06 · -0,08 · -0,11 · -0,16 selon")
print("   le lieu). L'allure de l'entree ne laisse AUCUNE trace dans le rythme des voix : elle passe par l'amplitude, qui en fait une moyenne.")
print("   En passant : l'allure 0,2 (deux pas de temps) est celle qui coute le plus partout (bien-etre 0,46 a 0,62) ; a lire avec prudence, c'est la limite du pas.")
