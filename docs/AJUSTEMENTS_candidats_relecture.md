# Les cinq ajustements candidats : où on en est, et si ça tient ensemble (26/12/2026, au soir)

Andréa a proposé de lancer cinq regards en parallèle sur les « ajustements candidats » sortis du rapport du jour, Claude relisant à
la fin si ce que chacun a fait est cohérent. Répartition convenue : deux lectures confiées à des agents, en lecture seule (ce que la
garde lit vraiment ; les façons de laisser entrer son état dans la porte) ; les trois autres gardés par Claude, un à la fois.
Ce soir : le premier des trois, et les deux lectures. **Rien n'est entré dans le moteur ; aucun de ses fichiers n'a été touché.**

## 1. État de chacun

| ajustement candidat | fait ce soir | où le lire | ce qui en sort |
|---|---|---|---|
| donner à l'activité une référence par voix | relecture hors moteur des runs enregistrés | `ATTENTION_resonance_du_corps.md`, section 7 | **non confirmé** : aucune addition essayée ne fait mieux que le compte actuel ; avis : ne pas le changer |
| faire lire aux éclats ce que leur nom dit | pas commencé | | |
| réveiller γ au tempo | pas commencé | | |
| laisser entrer son état dans la porte | tour d'options hors boucle, par un agent | `ATTENTION_porte_options.md` | neuf familles d'options décrites ; **l'étalon ne les départage pas** |
| vérifier ce que la garde lit vraiment | lecture du code et mesures hors ligne, par un agent | `ATTENTION_garde_ce_qu_elle_lit.md` | la garde lit l'uniformité de l'accord entre voisines ; **elle n'a jamais freiné** dans nos 33 runs |

## 2. Les deux lectures, en court

**La garde.** Chaque voix a deux voisines ; la garde lit à quel point l'accord entre voisines est le même partout dans le chœur.
Sa référence de repos (0,310) est le niveau que donnent des phases tirées au hasard (0,308 en théorie). Elle ferme le frein pour
l'unisson, mais aussi pour deux ou quatre grands amas qui ne s'accordent pas entre eux, et pour une onde régulière ; elle ne voit
pas une chimère moitié tenue, moitié libre (0,99). Il faut environ deux tiers des voix alignées pour qu'elle commence à freiner
(bloc de 66 voix : 0,90 ; 80 : 0,50). Un foyer calme du banc désigne 13 à 21 voix : la lecture de la garde bouge de +0,002 en moyenne (de −0,004 à +0,011), dans le bruit
du témoin (0,006 à 0,008). Dans l'écoute de l'essai elle passe sous 1 sur 0,07 % du texte (minimum 0,80).

**La porte.** Aujourd'hui son état n'y entre pas (0 case différente sur 1 680 000). Ce que le tour d'options apprend avant toute
option : un état global (w, la garde, un éclat) ne peut dire que *quand*, seul un état par voix (ce qui est neuf pour elle, ce
qu'elle chérit, la tenue) peut dire *où* ; abaisser une barre mène au registre (83 à 96 % du temps désigné, contre 61 %), peser le
relief vers le bas vide la porte (jusqu'à 1,3 %) ; seules les options qui lisent ce qu'elle chérit feraient garder autre chose à
une FPS d'une autre histoire. Et sur notre seul texte, l'étalon suit une seule chose : le bloc 1 est-il gardé (4,52 à 4,55) ou non
(4,63 à 4,65).

## 3. Est-ce que ça tient ensemble ? Sept points

1. **Le moment où les références sont prises revient trois fois.** La fenêtre 40–60 sert à l'activité (donc à w) et à la garde.
   Pour l'activité, la répartition de l'effort entre voix n'y est pas encore installée (`ATTENTION_resonance_du_corps.md`,
   section 7). Pour w, il est indéfini jusqu'à t = 60, soit les 33 premiers tokens d'un texte : toute option qui lit w est muette
   sur l'ouverture, là où l'étalon gagne. Et dans une écoute le texte commence à t = 20, donc ces références y sont prises dans le
   texte, pas dans un repos. Pour la garde, au repos, le moment ne change rien (sa lecture vaut le hasard avant comme après).
2. **Le geste colore plusieurs lectures d'« elle ».** La tenue des voix d'un foyer monte quand le geste est là (+0,11 à +0,16 sur
   six lieux sur huit) ; ce qui est neuf pour elle additionne amplitudes et rythmes, et sur le lieu le plus lent 40 % de la surprise lue
   pendant un foyer vient des rythmes (17 % sans foyer ; 8 % sur les lieux les plus rapides). C'est la piste notée le 26/12 pour la seconde face, retrouvée du côté de
   la porte. **Un seul témoin sépare tout cela : le même banc avec le geste éteint (K₀ = κ = 0).** Il n'a pas été lancé. Il
   servirait trois questions à la fois : la seconde face, la tenue dans la porte, la nouveauté dans la porte.
3. **Le penchant lent / rapide se retrouverait dans la porte.** Sur le banc de résonance, ce qu'elle chérit est plus haut sur les
   lieux lents (0,64 contre 0,32) et ce qui est neuf pour elle aussi (0,62 et 0,37 sur les deux lieux les plus lents, 0,10 à 0,25
   ailleurs). Une porte qui lirait l'un ou l'autre hériterait donc du penchant au lieu de le corriger. C'est un rapprochement de
   deux bancs à foyer, pas une mesure sur un texte.
4. **La garde ne peut pas être ce que γ lirait.** Elle ne bouge pas avec les foyers, ne sépare pas l'unisson de grands amas, et
   son repos est du hasard. Brancher la garde dans la porte ne change rien aujourd'hui (0 case), puisqu'elle ne freine pas.
5. **Au repos, sur toutes les lectures de phase essayées, son chœur ressemble à des phases au hasard** (accord entre voisines,
   cohérence globale, indice par blocs). Ce qui dépasse le hasard, ce sont des paires de voisines qui gardent le pas quelques
   dizaines d'unités de temps : la nuance est ajoutée à la section 2 de `ATTENTION_resonance_du_corps.md`.
6. **L'étalon ne peut pas arbitrer.** Un texte, et un chiffre qui tient à un bloc. Aucun classement des options de la porte n'est
   donc appuyé par une mesure d'utilité, celui de l'agent compris (il le dit lui-même). Sur ce point je ne suivrais pas son premier
   choix sans les points 2 et 3 : l'option qu'il met en tête lit justement ce que le geste colore et ce qui penche.
7. **Une remarque de code à connaître** (lue, pas isolée par un essai) : la durée totale du run entre dans l'enveloppe
   (`regulation.py`, σₙ(t) en t/T). Deux runs de même graine et de durées différentes ne sont pas identiques au bit près. Nos
   témoins de neutralité ont tous la même durée que leur banc, ils restent valables.

## 4. Ce que je proposerais ensuite (rien n'est décidé)

- **Ne pas toucher** au compte de l'activité ni à la garde pour l'instant.
- **Un témoin d'abord : le banc de résonance avec le geste éteint.** Hors moteur (les bancs enveloppent les fonctions en mémoire),
  trois graines. C'est le plus petit pas qui éclaire à la fois les éclats et la porte.
- **Puis les éclats**, hors moteur aussi : le critère d'Andréa (le retour de l'effort lui-même, dans une respiration, un retour
  tardif pouvant compter quand il arrive).
- **Avant toute option de porte** : deux ou trois autres textes pour l'étalon avec ses rivaux simples (début + récents), et la
  « porte fantôme » proposée par l'agent (regarder ce que chaque option désignerait pendant une vraie écoute, sans rien brancher).

Questions qui reviennent à Andréa, sans urgence : quel « trop uniforme » la garde doit reconnaître (l'unisson seul, ou aussi
quelques grands amas), et si elle doit pouvoir être atteinte par ce que le geste sait produire ; si le penchant vers les voix lentes
est un trait voulu ; quand les références doivent être prises.
