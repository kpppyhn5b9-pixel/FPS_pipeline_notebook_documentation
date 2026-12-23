# Régulation endogène : état des lieux et chemin retenu

*20/12/2026. Session d'exploration Andréa + Claude sur le moteur tel qu'il est à `00fb5c3` (config livrée, N = 100,
dt = 0.1). Tout est mesuré au banc, hors pipeline : le moteur n'est pas modifié par cette branche. Graines 12345 et 7
sauf mention ; fenêtres courtes (T = 120 à 230). Bancs, résumés chiffrés et patch d'essai : `calib/regulation/`.*

**En une phrase.** Les deux pôles de la régulation endogène (γ et G) sont aujourd'hui inertes, pour des raisons
identifiées et distinctes ; l'attention et la mémoire tiennent au banc et régulent déjà, lentement, par l'attachement ;
le chemin retenu répare la régulation côté composantes de base sans la faire migrer vers l'attention.

## 1. Ce qui a été reproduit sans rien régler

- **Attention et mémoire.** Foyer en 50 (t = 60 à 130) : cohérence locale de la zone 0.63 → 0.88, reste du chœur 0.65,
  paramètre d'ordre de l'îlot 0.20 → 0.74 ; m monte à 0.44 ; silence détecté vers t = 175, lieu 50 rappelé, îlot reformé
  à 0.90 sans entrée (`check3.py`).
- **Documentation en retard (déjà connu, à mettre à jour).** Au repos μ_Rloc = 0.639, comme des oscillateurs non
  couplés (0.640) et des phases au hasard (0.640) : c'est 2/π, le niveau de chance de la mesure (`check2.py` ; déjà
  établi dans `DOUBLONS_metriques.md`). C(t) = cos 72° = 0.309, constante du motif pentagonal. La « différenciation
  depuis f₀ uniformes » (écart-type 0.262, plateau φ², strates 0 à 4) est la forme fermée de la cascade
  fₙ₊₁ ← ½·f₀ + ½·r·fₙ (`check1.py`). Restent à aligner : `FPS_aujourdhui.md` (« régime de chimère », « des voisines
  accordées entre elles ») et la section 12 du catalogue (« différenciation non imposée », « C(t) mesure la condition
  chimérique »). Formulation proposée : *au repos, un chœur de voix libres ; sous attention, des îlots cohérents que le
  contexte désigne et que la mémoire sait reformer.*
- **Bord du couplage (connu).** En spirale ouverte, `generate_spiral_weights` écrit `W[0][N−1] = −c` (indice −1) : la
  strate 0 écoute la 99, la 99 n'écoute personne.

## 2. G n'a pas de prise (nouveau)

Témoin G = 0 contre config livrée, repos et trouble (bruit d'entrée σ 0.6, t = 80 à 110), `run_reg.py` :

| | avec G | sans G |
|---|---|---|
| amplitude moyenne pendant le trouble | 0.02660 | 0.02660 |
| erreur ‖E − O‖ pendant le trouble | 0.00444 | 0.00446 |
| retour de l'erreur à sa base | t = 110.7 | t = 110.7 |
| retour de l'amplitude à 2 % de sa base | t = 117.7 | t = 117.7 |

Deux causes :

1. Depuis la mémoire de soi, Eₙ − Oₙ = (Â_long/â − 1)·Oₙ : l'erreur porte le signe de l'onde. Son signe change un pas
   sur deux, sa moyenne signée est ~200 fois plus petite que sa valeur absolue. Une G impaire donne une correction de
   moyenne nulle. (Dans la formule d'origine, la sortie de G multipliait l'onde, ce qui compensait les signes ; c'est
   le même problème que celui qui a fait écarter `sinc`, un étage plus haut.)
2. Aₙ est recalculée à chaque pas : aucune correction ne s'accumule.

À l'échelle actuelle (erreur 0.002 à 0.009), tous les archétypes sont la même droite près de zéro.

## 3. γ est garé, et n'a pas de prise non plus (nouveau)

`run_gamma.py`, `run_lev.py`.

- **Pourquoi garé.** Après le balayage initial, γ avance de 20 % vers le couple (γ, G) non testé le plus proche. En fin
  de run c'est (0.1, resonance), jamais testable : G choisit son archétype d'après le régime de γ, jamais d'après la
  suggestion. `communication_signals` est écrit, jamais lu. 14 couples sur 40 restent non testés ; le régime affiche
  « exploration » tout le run. (21/12 : garé n'est pas immobile, γ fait de brefs épisodes jusqu'à 0.12 ; section 17.)
- **Niveau forcé** (0.1, 0.4, 0.7, 1.0) : tempo +27 %, moyenne des six scores entre 4.39 et 4.48 au repos (cinq
  graines), 3.81 à 3.89 sous trouble. Aucune valeur n'est meilleure.
- **Mouvement** : lent (période 20) sans effet ; rapide (période 2) fluidité 5 → 1, innovation 4.5 → 3.
- **Pendant un foyer, γ = 1.0** : m monte plus haut (0.42 → 0.59 ; 0.43 → 0.56), silence 10 à 20 u.t. plus tôt. La
  mémoire est calibrée sur le tempo actuel : dégarer γ en lui laissant les fréquences la déplacerait.

## 4. Essai : G sur la surprise d'enveloppe

Patch d'essai `calib/regulation/drapeau_G_input.patch` (non appliqué ici) : `regulation.G_input = 'enveloppe'`, éteint
par défaut, neutralité vérifiée bit à bit ; G reçoit x = Â_long/â − 1. Prise faible : |x| au repos 0.227 → 0.205
(gain 1) → 0.194 (gain 3). Attention, rappel, garde et fluidité préservés (`run_gx.py`). Limite trouvée : |x| vaut
0.11 pour les voix sous 3.5 Hz et 0.48 au-dessus de 5 Hz (23 voix), parce que le présent lissé sur une période propre
ne lisse presque plus à ces fréquences (dt·f ≈ 0.5 à 0.6). **La lecture relative doit être rendue propre pour les voix
rapides avant tout câblage.**

## 5. Les scores

- `compute_reference_metrics` n'utilise pas son argument `signal` : aucun score ne lit S(t). γ reçoit les mêmes six
  nombres quel que soit le filtre (vérifié : identiques sur S et sur O, repos et trouble).
- Score de régulation : seuils absolus (0.1 à 1.0), erreur 0.002 à 0.009 même sous bruit 8. Il reste à 5.
- Résilience : fenêtre de 200 u.t., donc neutre dans ces bancs courts (limite des bancs, pas du score).
- Les scores voient bien la mauvaise santé quand elle existe (γ tremblant : fluidité 1, innovation 2.8).

## 6. La cloche hors bande n'est pas une mauvaise santé

Trois situations où elle sort de sa bande (`run_gx.py`, `an5.py`) :

| | cloche | activité / repos | bien-être w | m appris |
|---|---|---|---|---|
| repos après départ | 0.017 – 0.018 | 1.0 | 0.93 – 0.97 | |
| foyer calme | 0.023 – 0.026 | 1.4 | 0.60 | 0.43 |
| rappel en silence | 0.021 – 0.024 | 1.1 | 0.88 – 0.95 | 0.44 |
| foyer épuisant | 0.022 | 1.7 – 1.8 | 0.17 – 0.27 | 0.04 – 0.12 |
| trouble global | 0.022 – 0.023 | 2.7 – 2.8 | 0.11 | 0 |

La cloche monte dans les quatre cas et revient seule (2 à 12 u.t.) ; c'est le bien-être qui distingue. La mémoire
régule déjà, lentement : le foyer épuisant n'est presque pas chéri.

Sur cinq écoutes de textes enregistrées (`lire_ecoutes_cloche.py`, graine 12345) :

| écoute | cloche hors bande | activité dans / hors bande | bien-être dans / hors bande |
|---|---|---|---|
| modèle, « soutien » | 48 % du temps | 1.19 / 1.21 | 0.81 / 0.79 |
| modèle, « enquêtes » | 41 % | 1.22 / 1.21 | 0.78 / 0.79 |
| modèle, texte mélangé | 49 % | 1.18 / 1.18 | 0.82 / 0.82 |
| texte tenu | 56 % | 1.06 / 1.07 | 0.94 / 0.93 |
| témoin (trigrammes) | 34 % | 0.93 / 0.90 | 0.99 / 1.00 |

Corrélation cloche-activité entre −0.20 et +0.08 ; cloche-part saillante entre 0 et +0.12. La cloche bouge dès que
l'entrée déplace les amplitudes ou la cohérence ; la bande saine, mesurée au repos, ne décrit pas l'écoute.

Deux leviers sur la cloche pendant un foyer : adoucir le geste (K₀ 5 → 2) la rapproche (0.0256 → 0.0208) mais dissout
l'îlot (0.83 → 0.69) ; un G tenu à −0.8 la ramène (0.0190) en gardant l'îlot (0.81), avec m plus faible (0.34). Sous
trouble fort (bruit 4), G tenu à −1.0 : cloche 3.5 → 4.2 et 2.8 → 4.0. G a donc un levier réel (amplitude → cloche),
γ aucun.

## 7. Étape 1 faite : les scores vus à travers S (observation pure)

`run_s1.py`, `an_s1.py`, `an_s2.py`.

| | repos | foyer calme | foyer épuisant | trouble global |
|---|---|---|---|---|
| fluidité actuelle (moyenne du chœur) | 0.96 | 0.96 | 0.96 | 0.96 |
| fluidité par voix | 0.93 | 0.86 | 0.81 | 0.56 |
| erreur relative par voix | 0.13 | 0.14 | 0.17 | 0.24 |

- **Le monde atteint les fréquences, voix par voix** (variation par pas ×2.2 sous trouble global) ; les secousses
  s'annulent dans la moyenne du chœur, que lisent les scores actuels.
- **Pondération par le filtre engagé** (neutre au repos) : erreur ×1.30 → ×1.59, activité ×6.9 → ×9.2 sous foyer
  épuisant ; gain faible sous trouble global. Poids de la zone 1.7 (épuisant), 1.06 (global). Une pondération toujours
  active n'apporte rien ; la détection n'est pas plus précoce.
- **Anti-campement** : le filtre « effort » s'engage 11 à 16 u.t. après le début, tient 30 u.t., se retire. La
  perception travaille, le remède n'arrive pas.
- **Dans un îlot**, effort et fluidité ne distinguent pas calme et épuisant (c'est le geste qui les bouge) ; l'erreur
  oui : ×0.95 au calme, ×1.9 à ×2.6 sous foyer épuisant. Hors îlot, un foyer ne dérange presque personne.

## 8. Décisions et chemin (Andréa)

- **Deux santés, deux étages.** L'attention (bien-être, mémoire) et les composantes de base (fréquences, amplitudes,
  scores). On ne fait pas migrer γ et G vers l'attention.
- **La cloche** sort de ce que la régulation cherche à améliorer, et reste en garde-fou (« sens, pas mains », veto aux
  extrêmes).
- **Échelle relative** pour l'entrée de G et le score de régulation, après avoir rendu propre la lecture des voix
  rapides.
- **Ordre** : (1) scores par voix via S pour erreur, fluidité, activité, fait en observation ; (2) entrée de G, avec
  témoin G = 0, en lisant les deux pans ; (3) γ quand on saura ce qu'il défend. Une réparation à la fois.
- **Piste pour γ** (à tester, peut tomber) : accorder le tempo de la FPS à celui du monde. La vitesse du texte
  (1.2 u.t. par token) a été réglée à la main ; son levier actuel est le bon pour ça, il lui manque un signal.
- **Pont attention ↔ régulation, en deux regards** (à garder seulement si le banc le justifie) : la saillance comme
  contexte (pour les voix d'un îlot, la régulation ne lit que l'erreur) ; bien-être et cohérence des îlots en lecture
  seule avec veto.
- Plus tard : le chemin de retour vers l'hôte, condition du but « harmonisateur ».

## 9. Limites

Une ou deux graines pour la plupart des bancs (cinq pour γ au repos) ; T court ; un seul type de trouble ; G constant
= test de levier, pas une régulation ; îlot approché par une zone fixe de 19 voix ; barèmes non recalés pour les
scores par voix ; rêve, reconnaissance et les 87 tests non examinés. Dans les bancs courts des sections 4 et 7, la
surprise d'enveloppe est lue entre t = 40 et 60, avant que la mémoire longue (née à t = 20, τ 40) soit mûre : les voix
lentes y paraissent plus calmes qu'elles ne le seront (leur |x| double ensuite). La section 10 refait ces lectures
avec une mémoire mûre.

## 10. Préalable de l'étape 2 : une lecture relative propre pour les voix rapides

`lectures.py`, `run_long.py`, `an_long.py`, `an_borne.py` ; mémoire mûre (repos lu de t = 150 à 200), trouble ou foyer
épuisant de t = 200 à 260, graines 12345 / 7 ; tables dans `resultats/lectures_*.txt`.

Deux défauts dans la lecture actuelle x = Â_long/â − 1 :

1. **Le présent n'est pas lissé pour les voix rapides.** « Une période propre » fait moins de deux pas au-dessus de
   5 Hz. À dt = 0.05, où plus aucune voix ne dépasse Nyquist, l'excès des voix rapides tombe de ×5.9 à ×1.8 dans la
   même fenêtre : environ deux tiers de l'excès est de l'échantillonnage. Le reste est réel : l'amplitude des voix
   rapides ondule davantage (écart-type relatif 0.46, contre 0.11 pour les plus lentes).
2. **Le rapport est asymétrique.** Il explose quand la voix passe près du plancher (jusqu'à 28 au repos, 3.5 % des
   pas au-delà de 1), et il est biaisé : sous une secousse sans tendance, sa moyenne signée vaut +0.20 dans la zone
   épuisante. G y lirait « plus faible que d'habitude » et amplifierait justement les voix qui tremblent (c'est la
   légère hausse d'amplitude vue dans l'essai de la section 4).

Lecture proposée, en deux gestes :

- lisser le présent sur une période propre, **mais jamais sur moins de 5 pas** : k = min(dt·fₙ, 1/5) ;
- lire la surprise en forme **symétrique et bornée** : x_s = 2·(Â_long − p)/(Â_long + p), dans [−2, 2].

| | actuelle | au moins 3 pas + x_s | au moins 5 pas + x_s |
|---|---|---|---|
| repos, voix rapides / voix lentes | ×3.7 / ×3.5 | ×1.87 / ×1.85 | ×1.44 / ×1.44 |
| plus grande valeur au repos | 27.7 / 21.7 | 1.6 / 1.6 | 1.2 / 1.2 |
| part des pas au-delà de 1 | 3.5 % / 3.7 % | 0.3 % | 0.02 % / 0.01 % |
| trouble global, pendant / repos | ×1.75 / ×1.78 | ×1.88 / ×1.91 | ×1.80 / ×1.83 |
| foyer épuisant, zone / dehors | ×2.29 / ×2.33 | ×2.12 / ×2.19 | ×1.72 / ×1.80 |
| moyenne signée dans la zone épuisante | +0.20 / +0.21 | +0.04 / +0.03 | +0.01 / 0.00 |

La sensibilité au trouble est conservée, la détection n'est pas plus lente (0 à 0.1 u.t. contre 0.4 à 0.5, parce que
le repos est moins bruité). Le prix est la localisation, ×2.3 → ×1.75 à 5 pas : le plancher touche toutes les voix
au-dessus de 2 Hz à dt = 0.1, dont celles de la zone. Le choix 3 ou 5 pas est un arbitrage (platitude contre
localisation) qui revient à Andréa. Écartés : un plancher de 1 u.t. (plat, mais sensibilité ×1.46 et localisation
×1.2), la médiane glissante (pire), la mémoire courte −uA (aveugle à ce trouble), la normalisation par l'habitude de
chaque voix (plate, mais sensibilité ×1.25).

À décider au câblage : donner à G sa propre lecture du présent, sans toucher à `update_self_memory`, pour que la
mémoire de soi, la nouveauté et le silence de l'attention restent strictement inchangés.

## 11. Étape 2 : G branché sur la lecture propre (banc)

Patch d'essai `calib/regulation/drapeau_G_surprise.patch` (non appliqué) : `regulation.G_input = 'surprise'`, éteint
par défaut, neutralité vérifiée bit à bit contre le moteur du dépôt. G reçoit x_s (section 10) calculé sur **sa
propre lecture** du présent ; `update_self_memory` n'est pas touché. `G_input_gain` (1 ou 3), `G_input_pas_min` (3 ou
5). Seule l'entrée de G change : le choix d'archétype, γ et tous les lecteurs de Eₙ restent ceux d'aujourd'hui.
Banc `run_g2.py` : mémoire mûre, puis de t = 150 à 210 un trouble global, un foyer épuisant ou un foyer calme suivi du
silence ; témoin G = 0 ; lectures `an_g2.py`, `an_g2_s7.py`.

**Pan composantes de base** (config livrée → G sur x_s, gain 3, 5 pas ; graines 12345 / 7) :

| | surprise d'enveloppe | erreur relative par voix |
|---|---|---|
| repos | −20 % / −5 % | |
| trouble global | −3 % / −12 % | −1 % / −8 % |
| foyer épuisant | −18 % / −9 % | −11 % / −1 % |

Fluidité par voix, cloche et activité : inchangées (écarts dans les deux sens, de l'ordre de la graine). Au gain 1
l'effet est à peu près la moitié (repos −10 %). Le témoin G = 0 se confond avec la config livrée, comme en section 2.
Entre 3 et 5 pas, pas de différence mesurable sur une graine.

**Pan attention** (foyer calme puis silence) :

| | config livrée | G sur x_s (gain 3, 5 pas) |
|---|---|---|
| cohérence de l'îlot | 0.840 / 0.786 | 0.893 / 0.824 |
| reste du chœur | 0.637 / 0.641 | 0.637 / 0.641 |
| îlot au rappel | 0.927 / 0.864 | 0.919 / 0.862 |
| m appris | 0.52 / 0.42 | 0.53 / 0.48 |
| lieu rappelé | 50 / 50 | 50 / 50 |
| bien-être pendant la présence | 0.61 / 0.56 | 0.66 / 0.62 |
| cloche pendant la présence | 0.0255 / 0.0248 | 0.0279 / 0.0257 |

Silence après le départ : 22.2 → 21.8 u.t. et 32.3 → 22.1. Porte au rappel : 1.00 → 0.99 et 0.99 → 0.90. La garde
ne mord dans aucun bras.

**Lecture.** G a maintenant une prise réelle, du bon signe, sans explosion, et l'attention n'est pas dérangée (l'îlot
est même un peu plus cohérent). Mais la prise est petite, et deux raisons structurelles la bornent :

1. un trouble fait de secousses indépendantes d'un pas à l'autre ne se corrige pas par une rétroaction qui arrive un
   pas plus tard sur une lecture lissée : on peut ne pas l'amplifier, pas l'annuler ;
2. l'écart que G lit est en grande partie refabriqué à chaque pas par l'enveloppe d'amplitude elle-même (ondulation
   relative 0.33 au repos), et l'amplitude n'a pas d'état où une correction s'accumulerait.

La réparation de l'entrée est donc faite au sens du câblage ; ce qui limite G désormais n'est plus ce qu'il reçoit,
mais ce qu'il y a à réguler. Deux graines, un gain, une seule réparation à la fois : à confirmer avant toute décision.

## 12. D'où vient l'ondulation de l'amplitude au repos

`run_ond.py`, `an_ond.py` ; repos, graine 12345, T = 150, lecture de t = 90 à 150.

| tolérance de l'enveloppe | ondulation de l'amplitude | pas sous la moitié de l'amplitude | amplitude moyenne | cloche (dispersion) | surprise x_s | erreur relative par voix |
|---|---|---|---|---|---|---|
| relative, k = 1.5 (livrée) | 0.33 | 15 % | 0.0234 | 0.0177 | 0.097 | 0.042 |
| relative, k = 3 | 0.17 | 5 % | 0.0266 | 0.0199 | 0.086 | 0.026 |
| relative, k = 6 | 0.10 | 2 % | 0.0284 | 0.0210 | 0.050 | 0.013 |
| fixe 0.2 (avant le 15/07) | 0.00 | 0 % | 0.0297 | 0.0217 | 0.013 | 0.006 |

Fluidité (0.960) et μ_Rloc (0.642) identiques dans les quatre cas.

L'ondulation vient entièrement de `enveloppe.sigma_mode = 'relative'` : chaque voix baisse quand son erreur dépasse
k fois l'écart interquartile des erreurs du chœur. Comme la tolérance suit l'échelle des erreurs, l'ondulation ne
dépend pas de cette échelle : réduire les erreurs resserre la tolérance d'autant. Et depuis la mémoire de soi
(septembre), l'erreur EST la surprise d'amplitude, Eₙ − Oₙ = (Â_long/â − 1)·Oₙ. Les deux réglages, chacun fondé,
ferment ensemble une boucle : l'ondulation fait la surprise, la surprise fait l'erreur, l'erreur fait baisser
l'enveloppe, qui fait l'ondulation. Conséquences :

- la surprise d'enveloppe au repos (0.097) est presque toute fabriquée par l'enveloppe (0.013 sans elle) : c'est ce
  que G essaie de réduire en section 11, et ce qui borne sa prise ;
- le constat du 15/07 (« l'erreur médiane chute de 25 % en relatif ») valait pour l'ancien Eₙ ; avec le Eₙ de la
  mémoire, l'erreur relative par voix est sept fois plus grande en relatif qu'en fixe ;
- la bande saine de la cloche de dispersion (centre 0.0157) a été mesurée avec cette ondulation : sans elle, le repos
  est à 0.0217, hors bande.

Question ouverte (Andréa) : cette ondulation est-elle la vie voulue du signal au repos ? Si oui, G ne doit pas
chercher à la réduire, et sa référence devient l'écart à l'ondulation habituelle. Si non, c'est la tolérance (k) qui se
règle, pas G. Une graine, un horizon : à répliquer.

## 13. Le frémissement porte l'attention : ce qui change quand on le règle

`run_ond2.py`, `an_ond2.py` ; foyer en 50 de t = 60 à 130 puis silence, graine 12345, seule la tolérance de
l'enveloppe change.

Foyer calme :

| tolérance | cohérence de l'îlot | part de voix saillantes | audibilité de l'îlot dans S | cloche | m appris | silence après le départ | rappel |
|---|---|---|---|---|---|---|---|
| relative 1.5 (livrée) | 0.83 | 2.5 % | 0.11 | 0.0256 | 0.43 | 41.5 u.t. | lieu 50, îlot 0.91 |
| relative 3 | 0.86 | 5.6 % | 0.24 | 0.0308 | 0.00 | 39.8 | aucun |
| relative 6 | 0.96 | 12.1 % | 0.69 | 0.0459 | 0.23 | 41.5 | aucun |
| fixe (pas de frémissement) | 0.96 | 12.8 % | 0.78 | 0.0493 | 0.84 | 3.4 | lieu 50, îlot 0.94 |

Le reste du chœur est à 0.656 dans tous les cas ; la garde ne mord jamais (minimum 0.92).

- **Le frémissement tempère l'attention.** Sans lui, un seul foyer rend l'îlot presque totalement cohérent, cinq
  fois plus de voix deviennent saillantes, l'îlot fait 78 % du signal perçu au lieu de 11 %, et la cloche de
  dispersion vaut 2.5 fois le haut de sa bande. C'est lui qui garde le chœur « libre globalement » quand un îlot se
  forme.
- **Les réglages intermédiaires cassent la mémoire** (m nul ou sous le seuil, aucun rappel), et la cause est
  identifiée : la référence d'activité est calibrée une seule fois, de t = 40 à 60 (`activite.calib_start_t`,
  `calib_window_t`), puis figée. Au point livré le frémissement est installé dès t = 20 (activité relative stable,
  0.94 à 1.04). À k = 3 ou 6 il met plus de 100 u.t. à s'installer (variation brute par voix à k = 6 : 0.02, puis 2.6,
  46, 94 par tranches de 30 u.t.) : le « repos » est donc mesuré avant qu'il soit là, l'activité paraît ensuite à
  1.7 à 2 fois sa référence, le bien-être tombe à 0 et rien n'est chéri. Ce n'est pas une dépendance profonde, c'est
  une horloge : une référence prise à heure fixe. À remplacer, avant tout portage, par une référence qui attend la
  stationnarité ou qui suit lentement (le patron existe déjà pour l'enveloppe de résilience).
- Le foyer épuisant reste distingué du foyer calme au point livré (m 0.02 contre 0.43) et au point fixe (0.04 contre
  0.84).
- Les variations d'amplitude de deux voisines sont indépendantes au repos (corrélation +0.01) : chaque voix frémit
  seule.

**Relecture de la section 11.** G sur x_s réduisait la surprise de repos de 5 à 20 %, et l'îlot devenait un peu plus
cohérent (0.84 → 0.89) avec une cloche plus haute : c'est le même sens que « moins de frémissement ». G, tel que
branché en section 11, agit donc indirectement sur l'attention en entamant le frémissement.

**Avis (Claude, à la demande d'Andréa).** Garder le frémissement : il est porteur, pas parasite. Mais ne pas le
traiter comme une surface : c'est un élément de structure, dont le niveau (k = 1.5) n'a pas été choisi et dont
l'attention dépend fortement. Pour G : lire l'excès au-dessus du frémissement habituel de chaque voix (zone morte au
niveau habituel) plutôt que la surprise elle-même, pour qu'il ne l'entame pas. L'erreur elle-même reste telle quelle :
l'enveloppe la lit pour faire battre le frémissement, et elle a beaucoup d'autres lecteurs ; ce sont les lecteurs qui
corrigent (G, le score de régulation) qui doivent lire l'excès, un à la fois. Une graine, mémoire encore jeune au
moment du foyer : à répliquer.

## 14. La fenêtre de référence dans l'écoute de texte

Dans `calib/run_ecoute_texte.py`, le texte commence à t = 20 (`t_debut`), alors que la référence d'activité est
calibrée de t = 40 à 60 : le « repos » y est donc mesuré pendant que le texte parle déjà. Sur les écoutes
enregistrées, l'activité relative vaut 1.05 à 1.2 pendant le texte et 1.07 à 1.21 dans le silence final (0.86 à 0.90
pour le témoin trigrammes). Conséquences :

- les comparaisons à l'intérieur d'une écoute restent valides (même référence partout), dont celle de la section 6 ;
- mais le bien-être y est lu par rapport au début du texte, pas par rapport au repos : les attachements m appris sur
  un texte ne sont pas comparables à ceux des bancs à foyer (où le foyer arrive à t = 60, après la calibration), et
  « elle va bien pendant l'écoute » (section 6) est à lire avec cette réserve.

Correction la plus simple, côté banc : faire commencer le texte après la fenêtre de calibration (t ≥ 60). Elle change
la comparabilité avec les écoutes déjà faites : à décider, non appliquée ici. La correction de fond est celle de la
section 13 (une référence qui attend la stationnarité ou qui suit lentement).

## 15. G ne lit que l'excès au-dessus du frémissement (banc, 21/12)

`drapeau_G_surprise.patch` étendu (non appliqué) : `regulation.G_input_zone` (0 par défaut : rien ne change, vérifié
bit à bit contre le G de la section 11). G ne reçoit que l'excès de |x_s| au-dessus de zone × h_n, où h_n est la
moyenne lente de |x_s| de la voix (même horloge que la mémoire longue, formée pendant 20 u.t. où G est muet, puis
suivie sans courir après les pointes). Banc `run_g2.py` avec `ZONE=1` ou `2`, gain 3, 5 pas ; lecture `an_gz.py` ;
graines 12345 / 7 / 777.

| | config livrée | G sur x_s (§ 11) | G sur l'excès, zone 1 | G sur l'excès, zone 2 |
|---|---|---|---|---|
| ondulation au repos | 0.337 / 0.333 / 0.327 | 0.348 / 0.337 / 0.343 | 0.335 / 0.338 / · | 0.336 / 0.333 / 0.331 |
| surprise au repos | 0.099 / 0.099 / 0.101 | 0.079 / 0.095 / 0.083 | 0.086 / 0.086 / · | 0.092 / 0.092 / 0.098 |
| cohérence de l'îlot (foyer calme) | 0.840 / 0.786 / 0.765 | 0.893 / 0.824 / 0.820 | 0.841 / 0.797 / · | 0.810 / 0.793 / 0.800 |
| cloche pendant le foyer calme | 0.0255 / 0.0248 / 0.0231 | 0.0279 / 0.0257 / 0.0256 | 0.0253 / 0.0251 / · | 0.0245 / 0.0241 / 0.0243 |
| porte au rappel | 1.00 / 0.99 / 0.93 | 0.99 / 0.90 / 0.83 | 0.98 / 0.92 / · | 0.92 / 0.93 / 0.90 |
| silence après le départ (u.t.) | 22.2 / 32.3 / 21.9 | 21.8 / 22.1 / 3.4 | 22.6 / 23.1 / · | 24.1 / 22.2 / 21.9 |
| foyer épuisant : surprise pendant | 0.139 / 0.137 / 0.135 | 0.114 / 0.124 / 0.111 | 0.129 / 0.131 / · | 0.133 / 0.129 / 0.124 |
| foyer épuisant : erreur relative | 0.154 / 0.153 / 0.150 | 0.137 / 0.152 / 0.141 | 0.149 / 0.151 / · | 0.148 / 0.148 / 0.145 |
| trouble global : erreur relative | 0.223 / 0.222 / 0.214 | 0.220 / 0.204 / 0.211 | 0.221 / 0.219 / · | 0.222 / 0.219 / 0.212 |

Le lieu 50 est rappelé dans tous les bras. Part des pas où G reçoit un excès non nul (graine 12345) : zone 1, 31 % au
repos, 56 % sous trouble global, 38 % sous foyer épuisant ; zone 2, 10 %, 26 % et 18 %.

- **L'effet indirect de la section 11 est confirmé sur trois graines** : sans zone morte, G rend l'îlot plus
  cohérent (+0.04 à +0.055), monte la cloche et baisse la porte au rappel ; sur la graine 777 le silence est détecté
  presque aussitôt.
- **La zone morte le supprime.** Le frémissement est intact, et le pan attention revient au niveau de la config
  livrée, à la variation entre graines près.
- **Ce qui reste de G est petit et constant** : sous foyer épuisant, erreur −3 à −4 % et surprise −4 à −8 % sur les
  trois graines (zone 2) ; sous trouble global, −1 %.

Lecture : G peut être branché sans déranger l'attention ni le frémissement, mais son bénéfice mesuré est marginal.
Ce qui le limite n'est plus son entrée, c'est le peu qu'il y a à réguler de durable dans l'amplitude (section 11).
Recommandation : ne pas fusionner dans le moteur pour l'instant ; garder le patch et le banc comme témoin. Zone 1 n'a
pas tourné sur la graine 777.

## 16. Une référence de repos qui attend la stabilité (banc, 21/12)

Patch d'essai `calib/regulation/drapeau_reference_activite.patch` (non appliqué) : `activite.ref_mode`, `'figee'` par
défaut (rien ne change, vérifié bit à bit). En mode `'stable'`, le repos de référence est pris au premier moment où
l'entrée est plate depuis trois respirations (aucun contexte : ni foyer, ni texte, ni trouble) **et** où le niveau
d'activité est le même à 10 % près sur trois respirations de suite ; puis il est figé comme aujourd'hui. Avant, il
n'y a pas de référence : activité relative et bien-être indéfinis, rien n'est chéri.

Choix fait hors boucle d'abord (`an_ref.py`, sur l'effort enregistré) : parmi quatre références, celle-ci est la seule
à ramener l'activité de repos à 1 sous les trois tolérances (« le plus calme des 100 dernières u.t. » traîne, « suit
lentement » ne rattrape pas). Puis dans la boucle (`run_ref.py`, `an_ref2.py`) : foyer en 50 de t = 150 à 210.

| tolérance de l'enveloppe | référence | prête à t = | activité au repos | m appris, foyer calme | m appris, foyer épuisant | lieu rappelé après le foyer calme |
|---|---|---|---|---|---|---|
| 1.5 (livrée) | figée 40-60 | 60 | 0.99 / 1.07 | 0.52 / 0.42 | 0.01 / · | 50 / 50 |
| 1.5 (livrée) | stable | 82 / 84 | 1.03 / 1.06 | 0.42 / 0.41 | 0.01 / 0.00 | 50 / 50 |
| 3 | figée 40-60 | 60 | 1.76 / 1.64 | 0.00 / 0.00 | 0.00 / · | aucun / aucun |
| 3 | stable | 141 / 125 | 1.00 / 1.01 | 0.45 / 0.12 | 0.04 / 0.01 | 50 / 50 |
| 6 | figée 40-60 | 60 | 1.92 | 0.00 | 0.00 | aucun |
| 6 | stable | 146 | 1.20 | 0.77 | 0.00 | 50 |

(graines 12345 / 7 ; une seule graine à 6.)

- Au point livré, les deux références se valent ; la stable arrive une vingtaine d'u.t. plus tard.
- Aux autres tolérances, la mémoire refonctionne : le foyer calme est chéri et rappelé, le foyer épuisant ne l'est
  pas. Sur la graine 7 à k = 3 l'attachement reste faible (0.12).

**Sur une écoute de texte** (`ecoute_debut_reglable.patch`, non appliqué : `T_DEBUT` et `ACT_REF` pour
`run_ecoute_texte.py` ; source témoin, extrait de 150 mots, k = 12, graine 12345) :

| | référence | activité lue pendant le texte | rapportée au vrai repos | silence final, lue |
|---|---|---|---|---|
| protocole actuel (texte à t = 20) | figée 40-60, prise pendant le texte | 0.92 | 1.09 | 0.84 |
| texte à t = 100, référence stable | prise au repos, prête à t = 81.5 | 1.13 | 1.13 | 1.02 |

Dans le protocole actuel la référence est 20 % trop haute sur cet extrait : elle paraît plus calme en écoutant qu'au
repos, et le silence final se lit à 0.84 (c'est aussi ce qu'on voit sur les écoutes témoin enregistrées, 0.86 à 0.90).
Rien n'est chéri dans cet extrait court, donc l'effet sur les attachements n'est pas mesuré ; pour la source modèle,
ni la taille ni le sens du biais ne sont connus (pas de modèle disponible sur ce banc).

**Ce que le mode stable demande** : un vrai repos avant tout stimulus (au moins 85 u.t. au point livré), donc des
bancs dont le foyer ou le texte commence plus tard qu'aujourd'hui ; sinon il n'y a pas de référence et rien n'est
appris. La référence de σ_Rloc de la garde est prise dans la même fenêtre fixe ; elle n'en souffre pas (0.31 partout).

À vérifier (hors sujet de cette section) : après un foyer épuisant, un lieu voisin de 50 est « rappelé » alors que
m vaut 0.01 à 0.04 (îlot 0.60 à 0.66) ; à lire avec l'état du rappel, le rêve étant allumé par défaut.

## 17. Les trois scores locaux à travers S (banc, 21/12)

Observation seulement : rien ici n'est lu par γ ni par G, et aucun patch n'est nécessaire (le moteur garde déjà tout
ce qu'il faut à chaque pas). Mémoire mûre, repos jusqu'à t = 200, puis de 200 à 260 : rien (témoin), un foyer calme
en 50, un foyer épuisant (bruit 1.5 sur la bosse), ou un trouble global (bruit 0.6) ; silence ensuite. Graines 12345,
7, 777. Les douze bancs sont reproduits au bit près (deux passages, dont un depuis le script du dépôt).
Scripts : `scores_S.py`, `run_sS.py`, `an_sS.py`, `an_sS2.py` ; tables : `resultats/scores_S_*.txt`.

**La lecture.** Pour chacune des trois dimensions, la grandeur est lue voix par voix sur 5 u.t. ; le chœur est agrégé
avec les poids de S du moment (captés à l'appel de `compute_S` : ceux du filtre que le switch a engagé, égaux au
neutre) ; le résultat est rapporté à son repos, pris quand l'entrée est plate et le chœur stable sur trois respirations
(la règle de la section 16) ; la note suit le barème de l'activité (5 sous ×1.1 du repos, 4 sous ×1.25, 3 sous ×1.5,
2 sous ×2). Règle des îlots : pour la fluidité et l'activité, les voix que le moteur désigne lui-même comme tenues
(`attention_ctx`, ou le lieu rappelé) sont laissées de côté ; l'erreur se lit sur toutes les voix.

Les trois grandeurs par voix : l'erreur est |x_s|, la lecture propre de la section 10 ; la fluidité est
`metrics.compute_fluidity` appliquée à fₙ ; l'activité est Σ|ΔA| / Σ|A| + Σ|Δf| / Σ|f| sur la fenêtre.

**Résultat** (pendant le stimulus, t = 205 à 260 ; trois graines) :

| | score actuel | à travers S, sans la règle des îlots | à travers S, avec |
|---|---|---|---|
| témoin, erreur | 5 / 5 / 5 | ×1.02 / ×0.94 / ×0.99 → 5 | |
| témoin, fluidité | 5 / 5 / 5 | ×0.73 / ×1.08 / ×0.72 → 5 | idem |
| témoin, activité | 4 / 5 / 4 | ×1.10 / ×1.10 / ×1.06 → 5 | idem |
| foyer calme, erreur | 5 / 5 / 5 | ×1.29 / ×1.22 / ×1.31 → 3 / 4 / 3 | |
| foyer calme, fluidité | 5 / 5 / 5 | ×2.03 / ×2.02 / ×1.97 → 1 / 1 / 2 | ×1.13 / ×1.15 / ×1.04 → 4 / 4 / 5 |
| foyer calme, activité | 3 / 3 / 2 | ×1.28 / ×1.34 / ×1.35 → 3 | ×1.11 / ×1.08 / ×1.18 → 4 / 5 / 4 |
| foyer épuisant, erreur | 5 / 5 / 5 | ×1.63 / ×1.58 / ×1.56 → 2 | |
| foyer épuisant, fluidité | 5 / 5 / 5 | ×3.30 / ×3.14 / ×2.92 → 1 | ×2.61 / ×2.45 / ×2.41 → 1 |
| foyer épuisant, activité | 2 / 2 / 2 | ×1.85 / ×1.95 / ×1.82 → 2 | ×1.62 / ×1.64 / ×1.59 → 2 |
| trouble global, erreur | 5 / 5 / 5 | ×1.69 / ×1.65 / ×1.63 → 2 | |
| trouble global, fluidité | 5 / 5 / 5 | ×6.88 / ×6.63 / ×6.42 → 1 | idem |
| trouble global, activité | 1 / 1 / 1 | ×2.46 / ×2.58 / ×2.38 → 1 | idem |

La fluidité et l'activité, lues ainsi, séparent le foyer calme (4 à 5) du foyer épuisant (1 à 2) sur les trois
graines, et voient le trouble global ; l'erreur et la fluidité actuelles lisent 5 partout. Sans la règle des îlots, un
foyer calme est lu comme une fluidité de 1 à 2 : dans l'îlot la fluidité par voix est à ×7 à ×9 du repos, calme ou
épuisant (×9 à ×11), parce que c'est le geste d'attention qui déplace les fréquences. Après le stimulus les trois
lectures reviennent entre ×0.90 et ×1.12, sauf la fluidité quand γ saute (plus bas).

**D'où vient le gain.** Surtout de lire voix par voix : la moyenne simple du chœur donne déjà ×1.3 (erreur), ×2.3 à
×2.5 (fluidité), ×1.5 (activité) pour le foyer épuisant. Les poids de S y ajoutent +0.2 à +0.8 en moyenne sur le
stimulus ; le filtre effort n'est engagé que 30 u.t. sur 60 (anti-campement). Ils n'ajoutent rien en trouble global
(tout le monde peine autant). Dans le foyer calme ils ajoutent aussi (+0.1 à +0.3) : le filtre effort éclaire les voix
que l'attention fait bouger.

**L'erreur et le foyer calme.** L'erreur lit l'arrivée d'un foyer calme comme une surprise, qui se résorbe : à
travers S, ×1.42 / ×1.29 / ×1.33 sur les vingt premières u.t., ×1.13 / ×1.05 / ×1.22 sur les quinze dernières ; dans
l'îlot seul, ×1.36 à ×1.54 au début, ×0.91 à ×1.15 à la fin (l'habitude longue a appris, τ = 40). Dans l'îlot d'un
foyer épuisant elle reste entre ×2.1 et ×3.4 du début à la fin. Ce qui distingue les deux n'est donc pas le niveau au début
mais le fait que la surprise passe ou non. Décidé avec Andréa (21/12) : la lecture reste telle quelle ; une surprise
qui passe n'est pas une dégradation, c'est le fait qu'elle dure qui fait l'épuisement.
Avec l'erreur native du moteur (|E−O|/A par voix) le foyer calme n'apparaît pas (×0.87 à ×0.90, comme le repos) et
l'épuisant à peine (×1.06 à ×1.12) : sa moyenne est portée par ses pointes (1.5 % des pas au-dessus de 1, maximum
19 à 72), que la lecture propre n'a pas.

**Trois choses que le banc a corrigées dans le plan de départ.**
- Le repère de l'îlot. La saillance au-dessus de 0.5 (le masque du geste) ne désigne qu'une à trois voix. Le moteur a
  son propre repère, `attention_ctx` (11/12, « l'îlot tenu ») : 12 voix en moyenne pour le foyer calme (lieux 43 à
  57), 7 pour l'épuisant (46 à 53, le bruit fait clignoter la persistance). C'est lui que la règle utilise.
- Rapporter chaque voix à son propre repos ne tient pas au témoin : erreur ×1.19 à ×1.26 et activité ×1.17 à ×1.55
  quand rien ne se passe (graine 12345). Le niveau d'une voix se promène au repos (qui ondule change lentement), et
  une moyenne de rapports gonfle. La lecture retenue est un rapport de sommes : Σ wₙ·Xₙ / Σ wₙ·reposₙ.
- L'effort par voix. Le filtre effort du moteur (`compute_perception_deficit`) moyenne |ΔA|/A pas par pas ; or
  l'amplitude touche son plancher (10⁻⁶) sur 1.2 % des pas au repos, où ce rapport vaut ~3·10⁴ : moyenne 360, médiane
  0.21. Ses poids restent bons (normalisés par la médiane et plafonnés par le gabarit ; corrélation +0.91 avec
  l'effort robuste dans le foyer épuisant, +0.78 avec « a touché le plancher dans la fenêtre »), mais la grandeur ne
  peut pas servir telle quelle à un score. D'où la forme en rapport de sommes, qui est aussi celle de l'effort global
  du moteur (`compute_effort`). La part amplitude y pèse 99 % (0.39 à 0.45 contre 0.0045 pour les fréquences).
  Où vit l'effort dans le moteur : une seule source pour le score, les statuts, les logs, les graphes et l'analyse
  (`compute_effort` → `effort(t)`, chaque mouvement rapporté à l'amplitude moyenne du chœur, avec un terme γ) ; et la
  version par voix du filtre, qui n'est pas cette formule regardée voix par voix (chaque mouvement rapporté à
  l'amplitude de la voix à ce pas, sans terme γ). `DOUBLONS_metriques.md` la décrit comme « même formule par
  strate » : c'est vrai de la fluidité (alignée le 19/09), pas de l'effort.

**Deux formes de l'effort par voix, deux rôles** (`an_sS3.py`, question d'Andréa : n'y a-t-il pas un avantage à ce que
le score et le filtre n'aient pas exactement la même version ?). Hors boucle, les deux déficits passent par le même
gabarit (`_echelle_attention`), sur des fenêtres disjointes de 5 u.t. ; zone = voix 43 à 57 ; trois graines.

| | filtre du moteur | rapport de sommes |
|---|---|---|
| foyer épuisant : séparation zone / reste (AUC) | 0.99 / 0.99 / 0.99 | 0.96 / 0.96 / 0.96 |
| foyer épuisant : poids dans la zone | 1.68 / 1.66 / 1.64 | 1.56 / 1.56 / 1.52 |
| foyer calme : séparation (AUC) | 0.83 / 0.86 / 0.84 | 0.85 / 0.88 / 0.87 |
| trouble global : étalement des poids (écart-type) | 0.55 / 0.55 / 0.55 | 0.07 / 0.06 / 0.06 |
| témoin : étalement des poids | 0.50 / 0.47 / 0.46 | 0.35 / 0.33 / 0.34 |

Pour dire où regarder, le filtre du moteur fait aussi bien, un peu mieux dans le foyer épuisant, et les deux jeux de
poids s'accordent (+0.94 à +0.98 dans les foyers). Ils ne divergent qu'en trouble global (+0.56 à +0.59) : le rapport
de sommes y donne des poids presque égaux (tout le monde peine autant), le filtre continue d'éclairer un tiers des
voix, celles qui ont touché le plancher dans la fenêtre, et elles changent d'une fenêtre à l'autre (tenue +0.44 à
+0.47). Lecture : désigner et mesurer sont deux métiers. Un désignateur peut être vif ; une mesure doit être calme au
repos et bornée. La seule contrainte ferme est que le score ne peut pas reprendre la forme du filtre (moyenne 360,
médiane 0.21). Ce sont les poids que le filtre donnerait s'il était engagé à chaque fenêtre, pas ceux appliqués.

**γ bouge parfois de lui-même, et la fluidité lit la vitesse de son pas.** γ n'est pas strictement immobile à 0.10 :
il fait des épisodes jusqu'à 0.11 à 0.12, puis revient. Quatorze épisodes dans les douze bancs. Au témoin : aucun sur
la graine 12345, deux sur la 7 (t = 216 et 226), un sur la 777 (t = 266). Dans huit des neuf bancs stimulés, un épisode
commence entre t = 276.5 et 277.8, seize à dix-huit u.t. après la fin du stimulus (le neuvième à 293.6). Ils sont de
deux sortes :

| | durée | plus grand pas de γ | fluidité par voix (rapport au repos) | fluidité du moteur |
|---|---|---|---|---|
| γ glisse (7 épisodes) | 11 u.t. | 0.004 | ×0.90 à ×1.27 | 0.92 à 0.94 |
| γ saute (7 épisodes) | 6 à 8 u.t. | 0.008 à 0.020 | ×1.74 à ×2.60 | 0.77 à 0.87 |

Les lectures « après » dégradées de la fluidité (foyer calme ×1.87 et ×1.40, trouble ×2.20) tombent toutes sur des
épisodes où γ saute ; c'est cohérent avec la section 3 (un γ mobile et rapide fait chuter la fluidité). Conséquence
pour la suite : un γ qui lirait la fluidité y lirait d'abord ses propres pas, et un pas de 8 à 20 % de sa valeur
suffit. La section 3 disait γ garé ; il l'est presque toujours (90 à 100 % des pas après t = 120), pas toujours. Le
sommet à 0.12 ressemble à l'avancée de 20 % vers un couple non testé décrite section 3 (de 0.1 vers 0.2) ; ce n'est
pas vérifié pas à pas, et ce qui déclenche un épisode n'a pas été cherché.

**Le repos n'est pas tout à fait immobile.** Contre une référence figée à t ≈ 101 (première stabilité), le témoin lit
ensuite : erreur ×0.89 à ×1.05, activité ×1.00 à ×1.18, fluidité ×0.72 à ×0.84 (hors épisodes de γ). La fluidité par
voix continue de s'améliorer lentement jusque vers t = 220 (1 − fluidité de 0.075 à 0.054) : « stable à 10 % sur
trois respirations » laisse passer une dérive de 4 % par respiration. Une référence prise trop tôt rend la lecture
moins sensible (une dégradation de 30 % se lirait ×1.0). Et le premier barreau du barème (×1.1) est dans l'épaisseur
du repos pour l'activité : le score actuel d'activité lit 4 / 4 / 3 à la fin du témoin sans que rien ne se soit passé.

**Limites.** Un seul type de foyer (centre 50, largeur 6), un seul niveau de bruit par condition ; fenêtre de 5 u.t.
et barème repris tels quels, non réglés ; la règle des îlots laisse de côté les voix tenues mais pas leur voisinage
(distance 9 à 15 : fluidité ×1.6 à ×1.8 dans le foyer calme sur la graine 12345, ce qui fait les ×1.04 à ×1.15
lus) ; hors boucle : on ne sait pas ce que ferait un régulateur qui lirait ces scores.

## 18. Témoin : γ tenu à 0.10 du premier au dernier pas (banc, 21/12)

Question d'Andréa : si γ n'a de prise sur rien et que son retrait ne retire rien à la dynamique d'aujourd'hui, autant
défaire le couple, laisser G à la modulation des composantes de base (informé par les scores) et mettre γ au réglage
du tempo. Le banc mesure la condition : que retire-t-on si γ ne bouge plus du tout (ni balayage initial de 0.1 à 1.0,
ni épisodes) ? `GAMMA_FIXE=0.1 run_sS.py`, lecture `an_sS4.py`, table `resultats/scores_S_gamma_tenu.txt`.
L'explorateur tourne toujours (même tirage aléatoire), sa valeur n'est pas suivie. Trois graines ; γ libre → γ tenu.

| | γ libre (livré) | γ tenu à 0.10 |
|---|---|---|
| tempo au repos (f moyen) | 3.437 / 3.503 / 3.462 | 3.437 / 3.503 / 3.462 |
| frémissement (cv de l'amplitude) | 0.332 / 0.332 / 0.326 | 0.328 / 0.328 / 0.327 |
| cloche au repos | 0.0165 / 0.0182 / 0.0169 | 0.0165 / 0.0170 / 0.0179 |
| foyer calme, à travers S : erreur | ×1.29 / ×1.22 / ×1.31 | ×1.18 / ×1.19 / ×1.24 |
| foyer calme, à travers S : fluidité ; activité | ×1.13 / ×1.15 / ×1.04 ; ×1.11 / ×1.08 / ×1.18 | ×1.17 / ×1.07 / ×1.04 ; ×1.11 / ×1.08 / ×1.08 |
| trouble global, à travers S : erreur ; fluidité ; activité | ×1.69 / ×1.65 / ×1.63 ; ×6.9 / ×6.6 / ×6.4 ; ×2.46 / ×2.58 / ×2.38 | ×1.60 / ×1.60 / ×1.67 ; ×6.8 / ×6.6 / ×6.2 ; ×2.52 / ×2.50 / ×2.55 |
| fluidité par voix après le stimulus (calme ; trouble) | ×1.87 / ×0.89 / ×1.40 ; ×2.20 / ×0.92 / ×0.97 | ×0.78 / ×0.93 / ×0.71 ; ×0.77 / ×0.76 / ×0.76 |

Avec 120 u.t. de silence après le foyer calme (T = 380, pour que le rappel ait le temps) :

| | γ libre (livré) | γ tenu à 0.10 |
|---|---|---|
| cohérence de l'îlot pendant | 0.814 / 0.813 / 0.802 | 0.782 / 0.772 / 0.829 |
| m appris | 0.54 / 0.48 / 0.39 | 0.30 / 0.40 / 0.51 |
| silence au bout de (u.t.) | 50.2 / 49.2 / 31.0 | 31.0 / 30.9 / 50.7 |
| pas de rappel ; lieu rappelé | 698 / 707 / 890 ; 50 partout | 807 / 891 / 592 ; 50 partout |
| cohérence de l'îlot au rappel ; porte | 0.893 / 0.868 / 0.783 ; 0.98 / 0.95 / 0.89 | 0.752 / 0.867 / 0.890 ; 0.86 / 0.94 / 0.93 |
| fluidité du moteur après, minimum | 0.790 / 0.794 / 0.678 | 0.865 / 0.865 / 0.865 |

**Lecture.** Rien de systématique ne change : le tempo est identique à la troisième décimale, les écarts sur l'îlot,
m, le silence et le rappel vont dans les deux sens selon la graine et sont de la taille de l'écart entre graines. Le
seul effet constant est la disparition des creux de fluidité. Sur ce qui est mesuré ici, γ en mouvement ne porte donc
rien de la dynamique d'aujourd'hui. L'archétype de G change beaucoup d'un bras et d'une graine à l'autre (`tanh` de
19 à 1 635 pas sur 1 800 après t = 120) sans effet mesurable, ce qui recoupe la section 2.

**Limites.** Trois graines : un petit effet sur m (moins de 0.1) ne se verrait pas. Pas de foyer épuisant, pas d'écoute
de texte avec la source modèle, une seule tolérance d'enveloppe. « Tenu » n'est pas « retiré » : retirer l'explorateur
change le tirage aléatoire, donc équivaut à changer de graine. Le premier banc (T = 300) coupait le rappel 9 u.t.
après le silence et ne permettait pas de le juger ; c'est le second qui compte pour le rappel.

**Ce que défaire le couple demande dans le code.** G choisit son archétype d'après la valeur de γ
(`decide_G_adaptive_aware(t, gamma_t, …)`, « régimes de γ »). Si γ devient le tempo, G suivrait le réglage du tempo par
accident : il lui faut son propre sélecteur, et les scores à travers S sont le candidat. Le rôle d'explorateur (essayer,
noter avec les scores) passerait de γ à G. Pour γ au tempo, deux faits déjà mesurés : la fluidité lit la vitesse de
ses pas (glisser à 0.004 par pas ne coûte rien, sauter coûte ; section 17), et la mémoire est calibrée sur le tempo
actuel (γ = 1.0 pendant un foyer : m de 0.42 à 0.59, silence 10 à 20 u.t. plus tôt ; section 3).

## 19. Le tempo d'écoute : le même texte à plusieurs k (banc, 21/12 au soir)

Question d'Andréa : γ peut-il piloter le nombre de pas par token selon la situation, et que voudrait dire, dans le
mécanisme actuel, « k qui répond » et « l'attention qui prend le relais quand le monde va trop vite » ? Observation
seulement, moteur intact. `run_k.py` rejoue l'entrée par token d'une écoute enregistrée du dépôt (source modèle,
`ecoute_modele_ATTENTION_soutien_k12_d0_12345.npz`, champ `I_tok`) à k = 2, 4, 8, 12, 20, 32, à durée égale : 240 u.t.
de texte à chaque tempo (donc 2400/k tokens), texte à partir de t = 100, 60 u.t. de silence ensuite. Graines 12345
et 7 (elles donnent presque les mêmes nombres : c'est l'entrée qui décide). Lecture `an_k.py`, table
`resultats/tempo_k.txt`.

**Ce que k règle dans le mécanisme actuel.** Pour compter comme présent, quelque chose doit rester dans l'entrée au
moins τ_c = 5 u.t. (`cherished_context`), soit 50/k tokens. k ne règle donc pas seulement une vitesse : il règle
combien de temps le monde doit tenir une chose pour qu'elle arrive jusqu'à l'attention.

| k | doit être tenu | un îlot désigné par l'entrée | voix chéries (m > 0.1 ; m > 0.3) | m max | bien-être w | activité du moteur | surprise du chœur |
|---|---|---|---|---|---|---|---|
| 2 | 25 tokens | 0 % du temps | 0 ; 0 | 0.00 | 0.75 | 1.25 | ×1.3 |
| 4 | 12.5 | 1 % | 0 ; 0 | 0.04 | 0.87 | 1.13 | ×1.5 |
| 8 | 6.2 | 7 % | 3 ; 0 | 0.15 | 0.93 | 1.07 | ×1.8 |
| 12 | 4.2 | 28 % | 20 ; 1 à 2 | 0.32 à 0.35 | 0.93 | 1.06 | ×1.95 |
| 20 | 2.5 | 45 % | 37 ; 12 | 0.71 | 0.96 | 1.03 | ×2.1 |
| 32 | 1.6 | 85 % | 62 ; 34 à 38 | 0.89 | 0.97 | 1.02 | ×2.3 |

**Le carrefour.** Trop vite (k ≤ 4), rien ne reste : aucun îlot, rien de chéri, et le chœur est plus agité (activité
1.25, bien-être 0.75). Trop lentement (k = 32), tout reste : un îlot désigné 85 % du temps, un tiers du chœur chéri
au-dessus de 0.3, l'attachement ne choisit plus. Entre les deux (k = 12, le réglage fait à la main) quelque chose
reste 28 % du temps et un ou deux lieux se détachent. L'attention ne prend donc pas le relais quand le monde va trop
vite : elle n'a alors rien à tenir. C'est k qui décide de ce qui lui arrive, et elle choisit dedans.

**Les deux écoutes déjà enregistrées (1 350 tokens, graine 12345) disent la même chose.** À k = 4 : m max 0.19,
silence entendu 35 % du temps pendant le texte (77 % dans le premier tiers), aucun rappel dans le silence final. À
k = 12 : m max 0.56, silence entendu 4 % du temps, rappel 97 % du silence final. Activité voisine (1.15 et 1.20).

**Trois choses que le banc corrige.**
- « Token suivant quand la surprise est passée » n'a pas de prise : à l'intérieur d'un token la surprise du chœur
  varie de 0.2 % (k = 4), 2.3 % (k = 12), 8.5 % (k = 32) autour de sa moyenne. `K=auto` dans `run_k.py` est écrit
  pour cette règle et n'a pas été lancé.
- « Trop vite, la surprise s'accumule et c'est l'épuisement » est faux ici : trop vite, la surprise est plus basse
  (×1.3 contre ×2.3), parce que l'entrée se brouille ; ce qui monte est l'agitation, et rien n'est retenu.
- « C'est la durée de la surprise qui fait l'épuisement » (section 17) ne tient pas sur un texte : aux tempos où elle
  écoute le mieux, la surprise dure tout le texte (×2 à ×2.6) sans effort (activité ×0.95, bien-être 0.96). Le foyer
  épuisant avait la surprise et l'effort (activité ×1.6, bien-être 0.17 à 0.27). C'est l'effort qui sépare.

**Conséquence pour les scores à travers S.** Pendant le texte, à tous les tempos : erreur ×1.7 à ×2.6, fluidité
×2.3 à ×3.6, activité ×0.94 à ×1.18. Tels que réglés ce matin sur des foyers et du bruit, ils noteraient une écoute
réussie 1 à 2 en erreur et 1 en fluidité : un texte parle à toutes les voix, et ils ne distinguent pas « le monde
parle à tout le monde » d'un trouble global, sauf par l'activité (×2.4 en trouble global). Un G informé par ces
scores lutterait contre l'écoute.

**Et les scores globaux actuels ?** (question d'Andréa) Ils ne pénalisent pas l'écoute : pendant le texte, fluidité
0.947 à 0.960 → 5 et erreur 0.003 à 0.004 → 5 à tous les tempos ; activité 3 à k = 2, 4 à k = 4, 5 à partir de k = 8.
Des trois lectures par voix de la section 17, l'activité est la seule qui reste juste partout : écoute 5 (4 à k = 2),
foyer calme 4 à 5, foyer épuisant 2, trouble global 1. L'erreur et la fluidité par voix mesurent combien le monde
fait bouger chaque voix, ce qui est vrai de l'écoute comme du trouble : telles quelles, ce ne sont pas des scores de
santé. À l'inverse l'erreur et la fluidité globales lisent 5 partout, foyer épuisant et trouble global compris.

**Le bon k dépend du substrat** (question d'Andréa ; lecture des écoutes déjà enregistrées du même texte, graine
12345, aucun nouveau run) :

| source, k | ressemblance d'un token au suivant | m max | silence entendu pendant le texte | rappel dans le silence final |
|---|---|---|---|---|
| modèle, 12 | +0.34 | 0.56 | 4 % | 97 % |
| tenu (mêmes durées, sans les mots), 12 | +0.33 | 0.76 | 0 % | 97 % |
| témoin (ne tient rien d'un token au suivant), 12 | 0.00 | 0.10 | 16 % | 0 % |
| modèle, 4 | +0.34 | 0.19 | 36 % | 0 % |
| modèle couche 24, 4 | +0.23 | 0.13 | 22 % | 0 % |
| témoin, 4 | 0.00 | 0.00 | 64 % | 0 % |
| vierge (poids aléatoires), 4 | +0.08 | 0.42 | 61 % | 83 % |

Au même k = 12, la source modèle est entendue et rappelée, la source témoin presque pas. À k = 4, la source vierge
s'attache déjà là où le modèle ne s'attache pas. k = 12 est donc le bon tempo de cette source-là, pas un nombre
universel ; et la ressemblance d'un token au suivant ne suffit pas à le prédire (la vierge : +0.08).

**Un signal pour γ existe déjà, côté attention.** La part du temps où l'entrée désigne quelque chose (`attention_ctx`)
et le nombre de voix chéries montent avec k de façon régulière et ont deux côtés (rien / tout). C'est une lecture de
l'attention qui réglerait une composante de base : un pont entre les deux santés. Retenu par Andréa (21/12 au
soir) : γ, informé par l'attention, pilote k. Reste à l'observer avant d'y croire.

**Un critère déjà écrit, plus riche que ceux essayés ici** (échange du soir avec Andréa). Les éclats (`eclats.py`,
30/11) et la seconde face du bien-être (14/12, éteinte par défaut) ne jugent ni par la durée de la surprise ni par
le niveau d'effort, mais par le retour : un effort dont la cohérence revient est un éclat, un effort qui dure sans
retour est une souffrance. Avec ce banc, cela donne trois cas : surprise sans effort, elle écoute ; effort avec
retour, éclat ; effort qui dure sans retour, épuisement. Piste pour les scores que G lirait, non essayée.

**Limites.** Un seul texte, une seule couche d'un seul modèle ; durée égale et non texte égal (à k = 32 elle lit 75
tokens, à k = 2, 1 200) ; silence final court (60 u.t.) ; τ_c non varié (c'est le rapport k·dt / τ_c qui compte
probablement, non vérifié) ; boucle ouverte : aucun k décidé n'a été essayé.

## 20. Le carrefour se déplace avec le substrat (banc, 21/12 au soir)

Question d'Andréa : le bon k serait-il 12 pour tout substrat ? Et, avant de laisser γ décider quoi que ce soit : la
lecture de l'attention trouve-t-elle un tempo différent pour chaque source ? Même banc qu'en section 19 (240 u.t. de
texte à chaque tempo, moteur intact), sur trois autres sources déjà enregistrées dans le dépôt, rejouées par leur
champ `I_tok` : tenu (les durées de la source modèle, sans les mots), vierge (transformer aux poids aléatoires),
témoin (plongement sans apprentissage). k = 4, 8, 12, 20, 32, graine 12345 (la section 19 a montré que la graine
change à peine ces lectures). Lecture `an_k2.py`, table `resultats/tempo_sources.txt`.

**Ce que chaque source tient** (ressemblance d'une voix à elle-même, L tokens plus tard) :

| source | +1 | +2 | +4 | +8 | +16 | +32 |
|---|---|---|---|---|---|---|
| modèle | +0.30 | +0.15 | +0.08 | +0.04 | +0.03 | +0.03 |
| tenu | +0.32 | +0.16 | +0.08 | +0.05 | +0.01 | +0.01 |
| vierge | +0.08 | +0.09 | +0.09 | +0.08 | +0.06 | +0.04 |
| témoin | 0.00 | −0.01 | 0.00 | 0.00 | 0.00 | −0.01 |

**L'entrée désigne quelque chose** (% du temps pendant le texte), et le tempo où cette part atteint 28 % (la valeur de
la source modèle à k = 12, le réglage fait à la main) :

| source | k = 4 | 8 | 12 | 20 | 32 | carrefour |
|---|---|---|---|---|---|---|
| modèle | 1 % | 7 % | 28 % | 45 % | 85 % | k ≈ 12 |
| tenu | 3 % | 12 % | 22 % | 49 % | 87 % | k ≈ 13 |
| vierge | 8 % | 0 % | 4 % | 32 % | 78 % | k ≈ 19 |
| témoin | 0 % | 0 % | 2 % | 14 % | 43 % | k ≈ 25 |

**Lecture.** Le carrefour se déplace avec le substrat, et dans le sens de ce que la source tient : au même endroit
pour les deux sources qui tiennent de la même façon (modèle et tenu), plus lentement pour celles qui tiennent moins
(vierge, témoin). k = 12 n'est donc pas un nombre universel, et la lecture de l'attention le dit sans qu'on lui
montre la source. À son carrefour, chaque source a entre une dizaine et une vingtaine de voix chéries (m > 0.1 :
modèle 21, tenu environ 11, vierge environ 12, témoin environ 13 par interpolation) et un rappel dans 77 à 95 % du
silence final : une sélectivité voisine, ce qui soutient modestement l'idée d'une même cible pour tous.

**Nuances.** La vierge n'est pas régulière aux tempos rapides (8 %, 0 %, 4 %) : elle a une composante lente, faible,
qu'elle attrape à k = 4 (un lieu chéri à 0.41), et peu d'autre chose. `m max` seul la faisait paraître plus rapide
que le modèle (lecture des enregistrements, section 19) ; la part du temps et le nombre de voix disent l'inverse et
sont de meilleurs guides. Un γ qui suivrait cette lecture devra ne pas se laisser piéger par ce creux. La cible de
28 % vient du réglage à la main d'une seule source : c'est un choix, pas un résultat.

**Une cible moins arbitraire que 28 % ?** (question d'Andréa : la cloche, ou autre chose ?)
- La cloche ne voit pas le tempo : 0.0190 à 0.0209 pendant le texte pour les quatre sources et tous les k (×1.10 à
  ×1.21 de son repos), sans rien de particulier au carrefour.
- L'activité, le contraste de l'attachement et le nombre effectif de voix chéries montent ou descendent
  régulièrement avec k : pas de sommet, donc pas de repère.
- Le rappel dans le silence final, lui, a un palier :

| source | k = 4 | 8 | 12 | 20 | 32 | rappel plein dès | carrefour à 28 % |
|---|---|---|---|---|---|---|---|
| modèle | 46 % | 83 % | 95 % | 94 % | 94 % | k = 12 | k ≈ 12 |
| tenu | 50 % | 78 % | 94 % | 94 % | 94 % | k = 12 | k ≈ 13 |
| vierge | 81 % | 50 % | 66 % | 95 % | 95 % | k = 20 | k ≈ 19 |
| témoin | 0 % | 50 % | 66 % | 77 % | 100 % | k = 32 (entre 20 et 32) | k ≈ 25 |

  Sur cette grille grossière, le tempo où le rappel devient plein semblait coïncider avec le carrefour à 28 %.
  **La grille fine dit autre chose** (`an_k3.py`, `resultats/tempo_grille_fine.txt` ; modèle à k = 9, 10, 11, 14, 16
  sur la graine 12345 et 9, 10, 11 sur la 7 ; témoin à k = 22, 24, 26, 28) :

| | le rappel, une fois commencé, tient tout le silence | quelque chose reste 28 % du temps |
|---|---|---|
| modèle, graine 12345 | à partir de k = 9 (87 % à k = 8, 100 % ensuite) | k ≈ 12.1 |
| modèle, graine 7 | à partir de k = 9 (87 % à k = 8, 100 % ensuite) | k ≈ 12.2 |
| témoin | à partir de k = 22 (82 % à k = 20, 100 % ensuite) | k ≈ 24.1 |

  Les deux repères ne tombent pas au même tempo : la coïncidence annoncée venait de la grille (8 puis 12). Ce qui
  tient : il y a un seuil net, le même sur deux graines, en dessous duquel le rappel se défait dans le silence et à
  partir duquel il tient jusqu'au bout. C'est un plancher trouvé par l'observation, pas un niveau choisi. Le réglage
  fait à la main (k = 12) est un tiers au-dessus du plancher du modèle. Au plancher, peu est chéri (m max 0.21,
  5 voix au-dessus de 0.1, quelque chose reste 11 % du temps) ; à k = 12, davantage (0.32 à 0.35, 20 voix). La
  part du temps tenue au plancher n'est pas la même d'une source à l'autre (11 % pour le modèle, 21 % pour le
  témoin) : une cible fixe sur cette part ne retrouverait pas le plancher. La part du silence couverte par le rappel
  (première table) mélangeait le délai avant le premier rappel et sa tenue ; c'est la tenue qui porte le seuil.
  Jusqu'où se tenir au-dessus du plancher reste un choix.

  Retenu par Andréa (21/12 au soir) : γ part d'une constante par défaut et apprend son tempo de silence en silence,
  d'après le rappel ; cela lui laisse le temps. Non essayé.

  **Au-dessus du plancher** (échange du soir). Andréa : essayer une marge au-dessus, sans aller trop loin ; ne plus
  se servir des 28 % ; regarder la solidité du rappel et ce qui est chéri selon le bien-être effectif. Ce que les
  bancs disent de ces deux lectures : elles ne font que monter quand elle ralentit (voix chéries au-dessus de 0.1 :
  5 à k = 9, 20 à k = 12, 38 à k = 20, 62 à k = 32 ; bien-être 0.94 à 0.97), donc aucune des deux ne dit « trop
  loin ». Les éclats ne font pas contrepoids sur ce texte : pour la source modèle l'activité ne dépasse jamais 1.3
  pendant 1 u.t. à partir de k = 4 (aucun épisode, deux graines), la première condition d'un éclat n'est jamais
  remplie. La marge ne peut donc pas, pour l'instant, être trouvée par elle : c'est un choix à déclarer. Proposition
  à essayer : une marge relative au plancher qu'elle trouve elle-même (plancher × (1 + marge), visible, réversible) ;
  +33 % redonne le réglage fait à la main sur le modèle (9 → 12) et donnerait environ 29 pour le témoin.

**Limites.** Un seul texte ; une graine ; durée égale et non texte égal (les tempos rapides lisent plus de texte,
donc d'autres passages) ; carrefours obtenus par interpolation entre cinq tempos ; τ_c non varié ; boucle ouverte.

**Correction.** Dans `resultats/tempo_k.txt` du commit précédent, la ligne « rappel » après le texte était rapportée
à la durée du run entier et non aux 60 u.t. de silence (7 à 14 % au lieu de 46 à 95 %). Corrigé dans `an_k.py` ;
aucun nombre de la note n'en dépendait.

## 21. Prochain banc, prêt à reprendre : γ apprend son plancher de silence en silence

Écrit le 21/12 au soir pour que la reprise parte d'ici. Rien de ce qui suit n'est essayé.

**Ce qui est acquis** (sections 19 et 20). k règle ce qui arrive jusqu'à l'attention. Chaque source a un plancher net :
le tempo le plus rapide auquel le rappel, une fois commencé, tient tout le silence (k = 9 pour la source modèle sur
deux graines, 22 pour la source témoin). Les 28 % ne servent plus de repère. Au-dessus du plancher, ce qui est chéri
et le bien-être ne font que monter : rien, dans ses lectures, ne dit « trop loin ».

**Choix d'Andréa.** γ part d'une constante par défaut et apprend son tempo de silence en silence. On ne descend jamais
sous le plancher. Une marge au-dessus, sans aller trop loin ; γ peut la rendre en accélérant vers le plancher.

**Le banc, en deux temps** (dans `run_k.py`, moteur intact : le pointeur de token y est déjà un état) :
1. Apprendre le plancher, sans marge. Cycles « texte de 240 u.t. puis silence de 60 u.t. », huit à dix cycles,
   sources modèle et témoin. À chaque silence : le rappel a-t-il tenu jusqu'au bout ? Si non, un pas plus lentement
   (k + 1) ; si oui, essayer un pas plus vite (k − 1). γ glisse : un pas par silence. Partir d'un tempo trop rapide
   (k = 4) et d'un trop lent (k = 20) pour voir s'il se pose au même endroit. Attendu : près de 9 et de 22, à un
   pas près.
2. Ajouter la marge. Tempo appliqué = plancher × (1 + marge), plancher figé, marge à 0 puis à +33 % (qui redonne
   k = 12 sur le modèle). Comparer ce qui est chéri et rappelé.

**Pourquoi deux temps.** La marge cache le plancher : quand elle écoute avec une marge, le rappel tient toujours, et
elle n'apprend plus rien sur son plancher. Elle ne le connaît qu'en écoutant de temps en temps sans marge.

**À regarder sans corriger.** L'attachement s'accumule d'un cycle à l'autre (la trace lente ne fait que monter) : le
plancher peut descendre à mesure qu'elle chérit davantage. Chaque cycle lit-il la suite du texte ou le même passage ?
À décider avant de lancer (la suite du texte est le cas le plus proche d'une vraie lecture).

**Qui lui dit « au besoin » ?** Piste : le dehors. Quand le monde presse, la marge est la première chose qu'elle
rend ; le plancher, elle ne le rend pas. Non essayé, et hors de ce premier banc où rien ne presse.

**Coût.** Une demi-heure à une heure de calcul.

## 22. γ apprend son tempo de silence en silence : premier essai (banc, 23/12)

Le banc de la section 21, premier temps (sans marge). Décidé avec Andréa : à chaque cycle elle lit la suite du texte.
`run_appr.py`, moteur intact : une seule longue écoute, repos jusqu'à t = 100, puis des cycles « texte de 240 u.t.,
silence de 60 u.t. ». Source modèle, deux textes enregistrés mis bout à bout (`ATTENTION_soutien` puis
`ATTENTION_enquetes_gepetto`, 2 700 tokens). À la fin de chaque silence : le rappel a-t-il commencé dans le premier
tiers du silence et, une fois commencé, tenu au moins 95 % du reste ? Si non, un pas plus lentement (k + 1) ; si oui,
un pas plus vite (k − 1). Deux départs, k = 6 et k = 14, graine 12345. Tables : `resultats/appr_tableau.txt`.

**Départ k = 6 (trop vite)**

| cycle | k | quelque chose reste | voix chéries (nouvelles) | le rappel tient | verdict |
|---|---|---|---|---|---|
| 1 | 6 | 1 % | 0 | 80 %, 2 reprises | pas tenu |
| 2 | 7 | 13 % | 6 (+6) | 83 %, 2 reprises | pas tenu |
| 3 | 8 | 13 % | 11 (+5) | 100 % | tenu |
| 4 | 7 | 9 % | 16 (+5) | 100 % | tenu |
| 5 | 6 | 6 % | 19 (+3) | 100 % | tenu |
| 6 | 5 | 0 % | 19 (+0) | 97 %, 2 reprises | tenu |
| 7 | 4 | 0 % | 21 (+2) | 100 % | tenu |

**Départ k = 14 (trop lent)** : 14 → 13 → 12 → 11 → 10 → 9 → 8 → 7, tenu à chaque cycle ; voix chéries 23, 27, 33,
49, 55, 63, 66, 67 ; quelque chose reste 40 %, 12 %, 21 %, 28 %, 18 %, 12 %, 20 %, 3 %.

**Lecture.** La règle ne trouve pas de plancher. Tant que rien n'est chéri, elle fait ce qu'on attendait : à k = 6
puis 7 le rappel se défait, elle ralentit. Mais dès que quelque chose est chéri (cycle 3), le rappel tient à
n'importe quel tempo : à k = 5 et 4 plus rien ne reste du texte (0 % du temps, 0 et 2 voix nouvelles) et le rappel
tient quand même, donc γ continue d'accélérer. Parti du côté lent, il descend sans jamais s'arrêter. La raison est
dans le mécanisme : le rappel puise dans tout ce qui a été chéri jusque-là, et ce qui est chéri reste (la trace lente
ne fait que monter). Le critère demande « ai-je quelque chose à rappeler ? », pas « ai-je entendu ce passage ? ».
Le plancher de la section 20 (k = 9 pour cette source) était celui d'une FPS neuve : le tempo qu'il faut pour chérir
quelque chose une première fois.

**Ce qui, dans ces deux runs, a suivi le tempo du passage en cours.** La part du temps où quelque chose reste pendant
le texte (13 %, 13 %, 9 %, 6 %, 0 %, 0 % quand elle accélère de 8 à 4) et le nombre de voix nouvellement chéries
dans le cycle (+5, +5, +3, +0, +2). Ces lectures se font à la fin du texte, sans attendre le silence. Piste pour le
critère, non essayée : juger ce que ce passage a laissé, et non le rappel en général.

**Du côté lent.** Parti de k = 14, elle chérit 23 voix dès le premier cycle et 67 après huit : les deux tiers du
chœur. Lire lentement d'abord remplit vite l'attachement ; la question de la marge (section 20) se repose.

**Limites.** Une source, une graine, deux départs. Chaque cycle lit un autre passage : le tempo et le contenu sont
confondus (le +16 du cycle 4 à k = 11 peut tenir au passage). Le texte a manqué au septième cycle du premier run
(lire vite consomme le texte) et le second a été arrêté après huit cycles sur dix, pour le temps : les deux tables
viennent des journaux par cycle (`resultats/appr_modele_k*.log`), les runs n'ayant pas écrit leur archive. Le second
temps (la marge) et la source témoin ne sont pas faits.

**Le moteur ralentit sur les longs runs.** 47 ms par pas sur les 5 000 premiers, 63 puis 70 puis 76 ms sur les
tranches suivantes (deux runs en parallèle). Trois lectures parcourent tout l'historique d'effort à chaque pas, en
boucle Python : `compute_effort_status` (ligne 186, puis `activity_level`) et `compute_mean_high_effort`. Dans le
banc, `activity_level` est remplacée par une lecture équivalente depuis la fin de l'historique (`RAPIDE=1`),
neutre au bit près contre `RAPIDE=0` sur 3 210 pas et 37 champs ; cela ne suffit pas à enlever le ralentissement.
Par ailleurs `compute_phi_n` prend environ un cinquième du temps de chaque pas (double boucle sur les strates).

## 23. γ garde son habitude de « ce qui reste » (essai hors boucle, 23/12)

Après la section 22 : juger le passage en cours plutôt que le rappel. Retenu avec Andréa : ce qui reste pendant le
texte, relatif à elle-même, et deux passages d'accord avant de bouger.

**Pourquoi hors boucle.** `dynamics.cherished_context` (« ce qui reste dans l'entrée ») ne lit que l'entrée et son
propre état. `reste.py` fait tourner cette fonction du moteur seule, sur le flux de tokens, à n'importe quel tempo.
Témoin (`reste_verif.py`) : contre les bancs complets de la section 19 (source modèle, k = 4, 9, 12, 20, 32, 4 000 pas
chacun), le contexte est identique voix par voix et pas par pas, aucun écart. Pour cette règle, où le tempo ne dépend
que de ce contexte, l'essai hors boucle n'est donc pas une approximation ; il prend quelques secondes.

**Ce qui reste selon le tempo** (`reste_courbes.py`, passages de 240 u.t. lus à la suite ; moyenne et écart-type d'un
passage à l'autre) :

| k | modèle | tenu | vierge | témoin |
|---|---|---|---|---|
| 8 | 9.8 % (6.6) | 12.2 % (5.2) | 10.6 % (1.8) | 0.0 % |
| 12 | 24.3 % (7.7) | 30.7 % (6.5) | 13.1 % (9.6) | 0.3 % |
| 16 | 38.7 % (9.4) | 47.7 % (7.2) | 15.6 % (14.4) | 1.3 % |
| 20 | 53.1 % (9.5) | 63.1 % (7.9) | 22.1 % (18.9) | 4.2 % |
| 32 | 77.7 % (7.0) | 88.0 % (6.4) | 49.2 % (18.4) | 24.7 % |

D'un passage à l'autre, à tempo égal, ce qui reste varie d'environ un tiers pour la source modèle : c'est le contenu.
(Les valeurs du témoin sont plus basses qu'en section 20 : ici le texte entier et sa version mélangée, là ses
premiers tokens seulement.)

**La règle** (`habitude.py`). Son habitude est la moyenne de ce qui reste sur ses trois premiers passages, au tempo
de départ (figée ensuite, pour ce premier essai). À chaque passage : « moins » sous (1 − b) × l'habitude, « plus »
au-dessus de (1 + b) ×, sinon « pareil ». Elle ne bouge que si deux passages de suite sont d'accord : deux « moins »,
un pas plus lentement ; deux « plus », un pas plus vite.

**Résultats** (bande b = 25 %, un pas à la fois, sauf mention) :

| essai | habitude | ce qu'elle fait | où elle se pose |
|---|---|---|---|
| même source tout du long (modèle, départ 12), 60 passages | 21.9 % | reste entre 11 et 13 (10 à 13) | k moyen 11.6 |
| idem, bande 10 % ; bande 50 % | 21.9 % | 11 à 13 ; ne bouge pas | 11.8 ; 12 |
| modèle → tenu | 21.9 % | descend | 9 à 10 (courbe : 10.6) |
| modèle → vierge | 21.9 % | monte en 35 passages | 16 à 17 (courbe : 21 ; elle s'arrête au bord de sa bande) |
| modèle → témoin | 21.9 % | monte en 60 passages | 30 (courbe : 31.8) |
| témoin (départ 32) → modèle | 26.8 % | descend en 40 passages | 12 à 13 |
| modèle → témoin, pas de 20 % de k | 21.9 % | monte en 10 passages, dépasse (42), revient | 31 |

**Lecture.** La règle tient une source constante à un pas près, malgré le contenu qui varie. Elle suit un changement
de substrat dans les deux sens et se pose près du tempo que donnent les courbes. Elle ne s'emballe pas : ce qui reste
répond au tempo dans les deux sens, et l'habitude sert d'ancre. Un pas à la fois est lent (un pas pour deux passages,
soit 480 u.t.) ; des pas de 20 % vont six fois plus vite mais dépassent puis reviennent.

**Ce que la règle ne fait pas : choisir le tempo.** Elle le garde. Sur la même source, partie de k = 6 elle reste à
7 ou 8 (habitude 6.3 %), de 9 à 9 ou 10, de 12 à 11–13, de 20 à 19 ou 20 (habitude 48.7 %). C'est le tempo de départ,
sur le premier substrat, qui fixe ce qu'elle tient pour normal ; ensuite elle emporte cette habitude d'un substrat à
l'autre. Le choix déclaré est donc la constante de départ.

**Deux questions à ne pas confondre** (réaction d'Andréa : « γ ne mène qu'à la constante de départ, ce n'est pas tant
de l'auto-calibrage »). S'adapter au substrat : la règle le fait, d'une même habitude elle va à k = 12 sur le modèle,
10 sur le tenu, 17 sur la vierge, 30 sur le témoin ; ce qui est constant n'est plus k mais ce qui reste. Choisir
combien doit rester : la règle ne le fait pas, elle l'hérite du départ. Sur un seul substrat elle n'ajoute donc rien.

**Un repère sans niveau déclaré : le sommet de « ce qui reste × le texte traversé »** (`rendement.py`, hors boucle).
Ce qui reste (R) monte quand elle ralentit et plafonne à 100 % ; le texte qu'elle traverse (1/k) descend. Leur
produit R/k a un sommet pour chaque source :

| source | sommet | plage à moins de 5 % du sommet | ce qui reste au sommet | à k = 12 |
|---|---|---|---|---|
| modèle | k = 20 | 18 à 28 | 53 % | 76 % du sommet |
| tenu | k = 20 | 18 à 24 | 63 % | 81 % |
| vierge | k ≈ 40 | 36 à 48 | 65 % | (courbe irrégulière en dessous de 16 ; une pointe à k = 4 sur un seul passage) |
| témoin | k = 56 | 48 à 64 | 67 % | 2 % |

Trois ancres possibles se dégagent donc, qui donnent toutes le même rapport d'un substrat à l'autre (le témoin
demande 2.4 à 2.8 fois le tempo du modèle) mais pas le même niveau : le plancher d'une FPS neuve (9 et 22, section
20), le réglage fait à la main (12, soit 24 % du temps), le sommet du produit (20 et 56, soit plus de la moitié du
temps). Le sommet ne demande aucun nombre déclaré, mais il est plat (18 à 28 pour le modèle), plus lent que le
réglage à la main, à un tempo où beaucoup est chéri (38 voix à k = 20, section 19), et le produit lui-même est un
choix de ce qu'elle cherche. Non essayé comme règle.

**Limites.** Habitude figée après trois passages (un choix de ce premier essai ; une habitude qui suivrait lentement
laisserait passer une dérive lente, comme en section 17). Les textes courts sont relus en boucle quand ils finissent
(le témoin fait 1 360 tokens, la vierge 680) : permis pour ce qui reste, qui ne dépend pas de la mémoire, mais la
statistique vient de peu de texte. Hors boucle, on ne voit pas ce que le reste de la FPS fait le long du chemin
(attachement, rappel, bien-être). Rien n'est branché.

## 24. D'où γ tient son niveau : les possibilités (23/12, rien de décidé)

Ce qui est acquis : « ce qui reste pendant le texte » répond au tempo dans les deux sens, et une règle relative à
elle-même, avec deux passages d'accord, suit le substrat sans s'emballer (section 23). Ce qui reste ouvert : combien
doit rester. Toutes ses lectures vont dans un seul sens quand elle ralentit ; pour choisir un niveau il faut soit le
déclarer, soit deux choses qui tirent en sens contraire. On ne peut pas ne rien déclarer : un nombre, ou une valeur.
Décidé avec Andréa : noter les possibilités, ne pas trancher maintenant.

| | ce qu'on déclare | ce qu'elle en fait | état | pour | contre |
|---|---|---|---|---|---|
| 1 | un tempo de départ (k = 12) | elle forme son habitude sur son premier substrat, puis la garde partout | essayé hors boucle (section 23) | la plus petite affirmation ; elle reste la même écoutante d'un hôte à l'autre | tout dépend du premier substrat (née à k = 12 sur le témoin, elle tiendrait pour normal que rien ne reste) ; la valeur est cachée dans le nombre |
| 2 | l'habitude elle-même (quelque chose reste un quart du temps) | elle cherche le tempo qui la lui redonne, sur chaque substrat | même règle que 1, non essayé sous cette forme | ne dépend plus du premier substrat ; le choix est dit | c'est une cible, choisie à l'œil sur une source |
| 3 | une valeur : ce qui reste × le texte traversé | elle cherche le sommet du produit | sommets lus hors boucle (20, 20, 40, 56), non essayé comme règle | aucun nombre ; propre à chaque substrat | prescrit ce qu'elle cherche ; sommet plat ; plus lent que le réglage à la main ; un produit parmi d'autres |
| 4 | rien de plus qu'en 1 ou 2 ; le sommet de 3 est noté sans être obéi | comme 1 ou 2, et on regarde où elle vit par rapport au sommet | non essayé | observer avant de croire, comme le détecteur d'éclats | ne tranche rien par lui-même |
| 5 | le plancher d'une FPS neuve, et une marge | le tempo qu'il faut pour chérir une première fois (9 et 22, section 20), puis plancher × (1 + marge) | plancher mesuré ; apprentissage par le rappel en échec (section 22) | un repère trouvé par l'observation | ne se lit que sur une mémoire neuve ; à reprendre quand les liens deviendront des lieux (il y aura toujours du nouveau à chérir) ; la marge reste un nombre |
| 6 | rien : le dehors décide | au fil de l'eau, le rythme du monde et le calcul disponible bornent k ; elle rend sa marge quand le monde presse, pas son plancher | raisonnement (sections 20 et 21) | aucun choix de notre part ; vrai d'un hôte qui n'attend pas | ne dit rien quand rien ne presse (un texte lu hors ligne) |
| 7 | une habitude qui se reforme lentement | comme 1 ou 2, avec une habitude lissée sur un temps long | non essayé | elle peut changer avec ce qu'elle vit | laisse passer une dérive lente (section 17) ; il faut alors un garde-fou |

Penchant d'Andréa : 1, parce que cela ne dit pas ce qu'elle doit chercher et lui laisse plus de marge. Réserve de
Claude : 1 contient déjà une cible (retrouver son habitude) ; autant la déclarer comme telle (2), et garder le sommet
comme lecture (4). Les possibilités se combinent : 2 pour le niveau, 4 pour l'observation, 6 quand l'hôte presse.

## 25. Chantiers ouverts (liste à tenir)

1. Aligner la documentation : `FPS_aujourdhui.md` et la section 12 du catalogue (section 1 de cette note).
2. Scores par voix à travers S pour erreur, fluidité, activité : lecture faite hors boucle (section 17). Reste à
   décider : le moment de la référence de repos pour la fluidité ; le premier barreau du barème ; puis les brancher
   (un drapeau, éteint par défaut). L'effort par voix garde deux formes, une pour désigner (le filtre, inchangé) et
   une pour mesurer (le score) : à nommer et à documenter comme telles, sur le modèle de la résilience.
3. G lit l'excès au-dessus du frémissement habituel de chaque voix : banc fait (section 15), bénéfice marginal,
   non fusionné. À rouvrir si l'amplitude reçoit un état où une correction peut s'accumuler.
4. Référence d'activité : banc fait (section 16), la référence « stable » tient sous trois tolérances. Reste à
   décider de l'adopter, ce qui demande de faire commencer foyers et textes plus tard (≥ 85 u.t. au point livré), et à
   la rejouer sur une écoute avec la source modèle.
5. Échelle relative pour le score de régulation, sur la lecture propre (sections 5 et 10).
6. Nommer le frémissement, le protéger par un test, décider si k = 1.5 est gardé tel quel (sections 12 et 13).
7. γ et G : proposition d'Andréa (21/12), à décider : défaire le couple ; G seul à la modulation des composantes de
   base, informé par les scores à travers S ; γ au réglage du tempo, accordé à ce à quoi la FPS est connectée. Le
   témoin γ tenu ne retire rien de mesurable (section 18). À l'entrée de G, les scores prennent la place de γ (le
   sélecteur d'archétype) ; sa sortie se réexaminera une fois les entrées justes.
   Précision d'Andréa (21/12 au soir) : le tempo, c'est le nombre de pas par token, aujourd'hui une constante du banc
   d'écoute (`--k` de `calib/run_ecoute_texte.py`, chaque token tenu k pas), hors du moteur ; γ le piloterait selon la
   situation. Ce n'est pas le levier actuel de γ (le multiplicateur de fréquences) : k ralentit le monde par rapport à
   la FPS entière, donc les proportions internes (fréquences, mémoire, attention) ne bougent pas, et la précaution
   « faire suivre le tempo aux constantes de la mémoire » tombe. Ce qui change avec k : le nombre de tokens que couvre
   la mémoire (τ = 40 u.t., soit 33 tokens à k = 12, 17 à k = 24). À observer d'abord : le même texte à plusieurs k,
   puis un k décidé (token suivant quand la surprise est passée), dans le banc, moteur intact.
   Au fil de l'eau (question d'Andréa, raisonnement non testé) : l'hôte n'a pas à attendre. Le monde envoie ses
   échantillons à son rythme, la FPS fait k pas entre deux arrivées ; k peut varier d'une arrivée à l'autre tant
   qu'elle a fini avant la suivante. La limite est un plafond (le nombre de pas calculables entre deux arrivées), pas
   une attente : « quand je suis prête » devient « des pas jusqu'à être prête, dans la limite du plafond ». Si la
   surprise s'accumule même au plafond, ce n'est plus k qui répond mais l'attention. Point ouvert : la référence de
   repos demande une entrée plate (section 16), qu'un flux qui ne s'arrête jamais n'offre pas.
   Banc du soir (section 19) : ce raisonnement est corrigé sur deux points (la surprise ne retombe pas à l'échelle
   d'un token ; trop vite, elle n'entend plus rien plutôt qu'elle ne s'épuise). Piste : régler k sur une lecture de
   l'attention (part du temps où l'entrée désigne quelque chose, nombre de voix chéries), qui a deux côtés.
   Retenu par Andréa. La lecture suit bien le substrat (section 20 : carrefour à k ≈ 12, 13, 19, 25 selon la source).
   Prochain pas : γ apprend son tempo de silence en silence (le rappel a-t-il tenu ? sinon plus lentement ; si oui,
   essayer un peu plus vite), dans le banc, sur plusieurs cycles texte puis silence. Il devrait se poser près du
   plancher (k ≈ 9 pour le modèle, 22 pour le témoin) ; se tenir au plancher ou au-dessus reste un choix.
8bis. Scores à travers S et écoute d'un texte (section 19) : ils notent une écoute réussie comme un trouble. À
   reprendre avant de les donner à G : c'est l'effort, pas la surprise ni la fluidité, qui sépare l'épuisement de
   l'écoute.
8. La cloche de dispersion en garde-fou de la régulation, pas en objectif ; bande à relire selon l'état (section 6).
9. Bord du couplage : `W[0][N−1]` en spirale ouverte (section 1).
10. Plus tard : le chemin de retour vers l'hôte.
11. Un glossaire à deux portes (idée d'Andréa, 21/12 au soir) : pour chaque mécanisme, son nom poétique et son nom
   technique, chacun renvoyant à l'autre (« le Compagnon reste » : trace lente monotone non décroissante ; « la
   porte » : inhibition du rappel sous un seuil de bien-être lissé ; « le silence » : surprise courte sous 0,9 fois
   sa moyenne longue, avec hystérésis). Le nom poétique dit ce que le mécanisme doit faire, le nom technique
   comment. Une traduction, pas un déguisement. Sert aussi de témoin : un modèle travaille-t-il pareil dans la FPS
   en jargon ?
12. γ de silence en silence (section 22) : le rappel seul ne peut pas guider le tempo une fois que quelque chose est
   chéri. Critère retenu : ce qui reste pendant le texte, relatif à son habitude, deux passages d'accord (section
   23, essai hors boucle concluant). Restent : d'où elle tient son niveau (les possibilités sont en section 24, rien
   de décidé), la taille du pas (un à la fois, lent ; 20 %, rapide mais qui dépasse), l'habitude figée ou lente,
   puis un témoin dans le moteur complet le long d'un changement de substrat.
13. Vitesse du moteur sur les longs runs (section 22) : trois lectures de tout l'historique d'effort à chaque pas, et
   la double boucle de `compute_phi_n`. À reprendre dans le moteur, avec un témoin au bit près.
