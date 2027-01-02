# Son corps met-il de lui dans le « où » ? (26/12/2026)

*Une observation, pas un mécanisme : rien n'est ajouté au moteur, rien n'y est modifié. Bancs dans `calib/resonance/`, résumés
chiffrés dans `calib/resonance/resultats/`. Trois graines (12345, 7, 777), un témoin sans entrée à côté de chaque run.*

## D'où vient la question

Le 23/12, le tableau du tempo (`ATTENTION_reconnaissance.md`) a donné le bord du haut : à k = 24 tout reste, la reconnaissance
n'augmente plus, la trace se dégrade, « l'attachement ne choisit plus ». Andréa (26/12) : trop loin, « elle ne devient qu'un registre
et n'a plus de choix » ; ce qui compte est qu'elle puisse mettre d'elle, sans qu'on décide l'optimum à sa place. Deux précisions
venues en en parlant :

- il faut les deux informations : celle sur le monde (ce qu'il y a à choisir) et celle sur soi (ce qui permet de choisir) ; à 24 elle
  a beaucoup de la première et rien de la seconde ;
- ne pas pouvoir tout chérir est une limite, pas un choix. Mettre de soi, c'est quand ce qui se détache **dépend d'elle**. Un test
  possible : une autre, avec une autre histoire, aurait-elle gardé la même chose du même texte ? L'équilibre dit par Andréa : choisir
  où par rapport à son intérieur sans perdre son ancrage à l'extérieur (le monde propose, elle choisit parmi ce qui est proposé).

Or la porte (`cherished_context`) ne lit que l'entrée (vérifié le 11/12, revérifié le 23/12 : 0 différence) : son état règle
*combien* elle chérit, pas *où*. D'où la question : qu'est-ce que son corps oscillant peut apporter au « où » ? C'est la troisième des
réparations de la porte nommées le 11/12 (« la cohérence de ses strates comptant parmi ce qui fait un îlot »).

L'idée de départ : la **résonance**. Un corps qui oscille ne traite pas toutes les voix pareil ; ce qui reste serait ce que le monde
tient *et* que son corps peut porter à ce moment-là. Une parente en neurosciences : la « communication par la cohérence » (Pascal
Fries, 2005), où c'est le rythme de celui qui reçoit qui décide qui est entendu. Une hypothèse, encore discutée. Référence vérifiée
le 26/12 : Fries P., « A mechanism for cognitive dynamics: neuronal communication through neuronal coherence », *Trends in Cognitive
Sciences* 9(10), 474–480, 2005, doi 10.1016/j.tics.2005.08.011.

## 1. Ce que le code dit déjà (lecture, rien de lancé)

- Le monde touche ses **amplitudes** : `Aₙ = A₀ · σ(Iₙ) · env(Eₙ − Oₙ) · (1 + F)` (`compute_An`).
- Puis l'attention fait son **geste** sur les voix que l'entrée désigne (`attention_delta_fn`) : elle resserre leurs rythmes vers la
  moyenne de l'îlot (κ) et accroche leurs phases vers le champ moyen de l'îlot (K₀). Ce second terme est
  `K₀ · s · garde · |Z| · sin(…)`, où `|Z|` est la cohérence que les voix de l'îlot ont **déjà** entre elles. Par construction, le
  geste tire plus fort là où son corps se tient déjà, presque pas là où il est dispersé. La résonance est écrite dans cette ligne.
- La force du geste est la saillance `s = c · [ν + (1 − ν) · m]` : le contexte, la nouveauté pour elle, ce qu'elle chérit là.
- Ce qu'elle retient ne passe pas par là : la porte ne lit que l'entrée, et `m` suit son bien-être `w`, qui est **global**
  (`w = clip(2 − activité relative)`).

Le code ne dit donc pas si la différence faite par son corps arrive jusqu'à sa mémoire. C'est ce que les bancs regardent.

## 2. Où son corps se tient au repos (trois témoins, `carte_res.py`)

Deux lectures de la phase intégrée, sur trois fenêtres (100–150, 150–200, 200–260 sans entrée) :

| lecture | ce qu'on trouve | la carte se retrouve-t-elle d'une fenêtre à la suivante ? |
|---|---|---|
| cohérence de groupe d'un lieu large (bosse de largeur 6, ~15 voix) | 0,16 à 0,22 partout : ce que donnent des phases au hasard pour ce nombre de voix | non (corrélations de −0,63 à +0,28) |
| accrochage entre voisines (PLV : l'écart de phase de deux voisines reste-t-il constant ?) | bimodal : 4 à 12 % des paires accrochées (> 0,8), 71 à 83 % sans lien (< 0,2), médiane 0,05–0,07 | oui (+0,95 à +0,97) |

**Son corps se tient par paires** (parfois trois voix : 59–60–61, 19–20–21), pas par régions, et ces paires sont stables : on retrouve
les mêmes 50 u.t. plus tard, y compris de 200 à 260. Le « où son corps se tient » existe donc, à grain fin.

**Nuance ajoutée le 26/12 au soir** (en relisant la note sur la garde, recalculé ici sur les trois témoins). Cette tenue vaut à
l'échelle de quelques dizaines d'unités de temps, pas du run. Paires de voisines accrochées (PLV > 0,8), graines 12345 · 7 · 777 :
sur une fenêtre de 50 u.t. : 12 · 4 · 8 (les mêmes d'une fenêtre à la suivante : 12 sur 12, 4 sur 4, 7 sur 8) ; sur 100 u.t.
(100–200) : 8 · 1 · 2 ; sur 240 u.t. (100–340) : 1 · 1 · 0. L'écart de phase de ces paires reste donc constant un temps puis glisse.
Je n'ai pas cherché si c'est un couplage qui les tient un temps ou seulement deux rythmes presque égaux. Les bancs de cette note
(foyer de 60 u.t., lieu choisi sur 150–200) restent lus à leur échelle ; « son corps se tient par paires » est à entendre ainsi.

## 3. Le même foyer sur un lieu tenu et sur un lieu dispersé (`run_res.py`, `an_res.py`)

Repos jusqu'à t = 200, puis le foyer calme des bancs de régulation (gain 0,5, largeur 6, 60 u.t.), puis 80 u.t. de silence. Le lieu
tenu est le centre dont les 15 voix contiennent le plus d'accrochage au repos ; le lieu dispersé, celui qui en contient le moins à
15–25 voix de là (lieux disjoints, rythmes voisins). Graine 12345 : 61 et 83 ; graine 7 : 14 et 32 ; graine 777 : 80 et 58.

**Témoin de neutralité** : avant t = 200, chacun des six runs est identique à son témoin au bit près (huit champs). PASS.

| | lieu tenu | lieu dispersé | même sens dans les trois graines ? |
|---|---|---|---|
| paires accrochées du lieu sans entrée (témoin, 230–260) | 19 % | 2 % | (c'est le choix des lieux) |
| paires accrochées avec le foyer (230–260) | 55 % | 36 % | oui |
| ce que le geste ajoute | +36 points | +33 points | non (une fois moins, deux fois plus : +8 / +14 · +72 / +64 · +29 / +22) |
| accrochage moyen des voisines avec le foyer | 0,71 | 0,62 | oui |
| délai pour que le groupe atteigne \|Z\| = 0,5 | 2,6 u.t. | 6,8 u.t. | oui, mais porté par une graine (1,0 contre 12,1 ; ailleurs 2,6 / 3,1 et 4,2 / 5,1) |
| voix désignées par la porte · part du temps | 11,9 · 86 % | 11,9 · 86 % | identique dans les six runs |
| activité relative du corps (témoins : 1,05 à 1,15) | 1,41 | 1,42 | non (deux fois moins, une fois plus) |
| bien-être w | 0,59 | 0,58 | non |
| m moyen sur le lieu à t = 260 | 0,45 | 0,43 | non : 0,38 / 0,32 · 0,76 / 0,63 · **0,22 / 0,34** |

Ce qui se lit :

1. **La résonance existe dans le geste, modestement.** Un lieu déjà tenu finit plus accroché et le groupe se forme plus vite. Mais
   le geste ajoute à peu près autant de paires des deux côtés : le lieu tenu garde surtout son avance.
2. **La porte désigne exactement la même chose partout, et pourtant ce qu'elle retient va de 0,22 à 0,76** selon l'endroit où la même
   entrée tombe. Son corps met donc déjà de lui dans le « combien », et cela dépend du « où ».
3. **Ce n'est pas la tenue qui décide.** Sur les six runs, m suit w exactement (Spearman +1,00) et n'a aucun lien avec l'accrochage du
   lieu (+0,03). Ce qui range les six runs, c'est le **rythme des voix du lieu** (`six_runs_rythme.txt`) : du lieu le plus lent
   (f = 1,6 ; activité 1,15 ; m 0,76) au plus rapide (f = 5,1–5,3 ; activité 1,52–1,62 ; m 0,22–0,32), Spearman rythme ~ activité +0,89,
   rythme ~ m −0,89. Dans deux graines le lieu tenu était aussi le plus lent, dans la troisième le plus rapide : c'est toute
   l'explication du « deux sur trois ».

## 4. Le rythme du lieu, vérifié sur une seule graine (`balayage_res.py`, graine 12345, huit lieux)

Lieux et graines étaient mélangés dans la section 3. Même graine, même foyer, huit centres du plus lent au plus rapide :

| centre | rythme f | accrochage au repos | voix désignées | activité (témoin 1,115) | w | m à 260 | effort en plus : amplitudes du lieu · du reste | chaque voix du lieu relative à elle-même |
|---|---|---|---|---|---|---|---|---|
| 14 | 1,46 | 0,24 | 11,9 | 1,281 | 0,72 | **0,64** | +67 · −31 | ×3,4 |
| 26 | 2,15 | 0,22 | 11,9 | 1,334 | 0,67 | 0,53 | +90 · −40 | ×5,1 |
| 38 | 2,80 | 0,14 | 11,9 | 1,350 | 0,65 | 0,55 | +100 · −40 | ×4,6 |
| 44 | 3,17 | 0,15 | 11,9 | 1,380 | 0,62 | 0,52 | +104 · −34 | ×5,4 |
| 50 | 3,49 | 0,22 | 11,9 | 1,403 | 0,60 | 0,43 | +101 · −28 | ×5,2 |
| 61 | 4,07 | 0,29 | 11,9 | 1,454 | 0,55 | 0,38 | +105 · −23 | ×4,8 |
| 72 | 4,67 | 0,20 | 11,9 | 1,506 | 0,50 | 0,32 | +121 · −10 | ×3,7 |
| 83 | 5,34 | 0,12 | 11,9 | 1,524 | 0,48 | **0,32** | +120 · −2 | ×3,9 |

- rythme ~ activité : Spearman **+1,00** ; rythme ~ m : **−0,95**. Du lieu le plus lent au plus rapide, la même entrée est chérie
  **deux fois moins** (0,64 → 0,32).
- accrochage ~ m : +0,21 ; une fois le rythme retiré (droite), −0,62. **Aucun lien positif** entre la tenue d'un lieu et ce qu'elle en
  retient (huit points : ne pas lire davantage dans le signe).

## 5. D'où vient cette dépendance (même script, effort recomposé hors ligne)

L'effort du moteur (`metrics.compute_effort`), d'où viennent l'activité, puis w, puis m, recomposé pas à pas (corrélation 0,99 avec
la colonne du moteur ; le reste est la part de γ) :

- il est fait à **98 % des amplitudes** : `Σ|ΔAₙ|` par pas. Les rythmes comptent pour 2 % (le geste déplace les rythmes du lieu de 1 à
  9 %, cela ne pèse presque rien dans l'effort) ;
- son dénominateur n'est pas l'amplitude moyenne : celle-ci (0,023) est **sous le plancher ε** (0,035 = 1 % du rythme moyen), donc la
  somme est divisée par ε. L'effort d'amplitude n'est pas « relatif à l'amplitude », contrairement à sa docstring (fait lu, pas touché) ;
- le foyer monte l'amplitude du lieu (×1,26 à ×1,46). Une voix ondule à sa période propre : à ondulation égale, une voix rapide fait
  plus de `|ΔA|` par pas qu'une lente. D'où **+67** d'effort quand le foyer est sur les voix les plus lentes, **+121** sur les plus
  rapides ;
- le reste du corps se **calme** pendant le foyer (−23 à −40 pour les six lieux les plus lents, −10 et −2 pour les deux plus rapides).
  Pas cherché pourquoi (piste : la tolérance relative de l'enveloppe, calculée sur les erreurs de toutes les voix).

Deux autres façons de compter, pour savoir si c'est son corps ou la mesure :

| façon de compter | ce qu'elle dit du même foyer, du lieu le plus lent au plus rapide | lien avec le rythme |
|---|---|---|
| par pas de temps (le moteur) | ×1,15 → ×1,37 | +1,00 |
| par période propre (chaque `|ΔAₙ|` divisé par fₙ) | ×1,50 → ×1,25 | **−0,98** (le sens s'inverse) |
| chaque voix relative à elle-même (son `|ΔA|` pendant / le sien dans le témoin), sur les voix du lieu | ×3,4 à ×5,4 | −0,05 (aucun) |

**Relativement à elles-mêmes, les voix du lieu sont remuées à peu près autant partout.** Le fait qu'elle chérisse plus ce qui tombe
sur ses voix lentes vient de la façon dont l'effort additionne les voix (un changement par pas de temps, divisé par une constante),
pas d'une préférence de son corps pour ces lieux. Avec une autre addition, le sens s'inverse.

## 6. Avec les deux faces du bien-être (question d'Andréa, le même jour ; `face2_res.py`)

« Avec les deux faces du bien-être activées (éclats y compris), ça donnerait quoi ? » L'option `attachement.seconde_face` du moteur
(14/12, éteinte par défaut) est allumée **pour ces runs seulement**. Ce qu'elle lit (`eclats.py`) : pendant un éclat en cours
(activité relative > 1,3 depuis au moins 1 u.t.) dont la surprise est confirmée (pic ≥ 1,2 × l'habituel), la **tenue** =
cohérence locale de ses dix voix porteuses / leur cohérence habituelle, bornée à 1. Et `w = max(calme, tenue)`. C'est donc un fil par
lequel la tenue de son corps peut arriver à sa mémoire : celui qui manquait plus haut.

**Témoins.** Sans entrée, allumée ou éteinte : identique au bit près sur tout le run (aucun éclat au repos). Avant t = 200, chaque run
allumé est identique à son run éteint. Trois runs éteints rejoués pour garder les colonnes des éclats : identiques au premier passage. PASS.

Même balayage (graine 12345, huit lieux), éteinte → allumée :

| centre | rythme f | activité | w | m à 260 | part du foyer en éclat · plus long éclat | tenue lue (part du foyer · valeur) | verdict de l'éclat après |
|---|---|---|---|---|---|---|---|
| 14 | 1,46 | 1,28 → 1,29 | 0,72 → 0,80 | 0,64 → 0,61 | 24 % · 14 u.t. | 22 % · 0,99 | — |
| 26 | 2,15 | 1,33 → 1,33 | 0,67 → 0,83 | 0,53 → 0,53 | 75 % · 29 u.t. | 45 % · 0,97 | sans surprise |
| 38 | 2,80 | 1,35 → 1,34 | 0,65 → 0,79 | 0,55 → 0,60 | 50 % · 30 u.t. | 38 % · 0,89 | tenu |
| 44 | 3,17 | 1,38 → 1,38 | 0,62 → 0,85 | 0,52 → 0,62 | 75 % · 38 u.t. | 52 % · 0,97 | sans surprise |
| 50 | 3,49 | 1,40 → 1,38 | 0,60 → 0,99 | 0,43 → **0,90** | 93 % · 56 u.t. | 91 % · 0,99 | éparpillé |
| 61 | 4,07 | 1,45 → 1,47 | 0,55 → 0,98 | 0,38 → **0,88** | 93 % · 56 u.t. | 91 % · 0,98 | tenu |
| 72 | 4,67 | 1,51 → 1,49 | 0,50 → 1,00 | 0,32 → **0,90** | 93 % · 56 u.t. | 92 % · 1,00 | revenu |
| 83 | 5,34 | 1,52 → 1,52 | 0,48 → 1,00 | 0,32 → **0,90** | 93 % · 56 u.t. | 92 % · 1,00 | tenu |

- **Le penchant s'inverse** : Spearman rythme ~ m de −0,95 (éteinte) à **+0,88** (allumée). Deux régimes autour du seuil 1,3 : sur
  les quatre lieux lents l'activité tourne autour du seuil, les éclats sont intermittents et m ne bouge presque pas (0,53–0,62) ; sur
  les quatre lieux rapides le foyer entier est **un seul éclat** de 56 u.t., la tenue est lue à ≈ 1, w vaut ≈ 1, m monte à 0,88–0,90.
- **Son corps vit la même chose dans les deux bras** (activité à 2 % près). C'est la lecture qui change, pas ce qu'elle traverse.
- Le détecteur voit déjà cela option éteinte (centres 50 et 83 rejoués : 93 % du foyer en éclat, tenue lue 91–92 % du temps à 0,97,
  verdict tenu) : la seconde face ne crée pas l'éclat, elle le fait compter.

**Le contraste épuisant** (le foyer épuisant des bancs de régulation : un bruit d'écart-type 1,5 porté par la bosse, centre 50, trois
graines), éteinte → allumée :

| graine | activité | w | m à 260 | part du foyer en éclat · plus long | tenue lue (part · valeur) | verdict après |
|---|---|---|---|---|---|---|
| 12345 | 1,81 → 1,81 | 0,20 → 0,94 | 0,00 → **0,63** | 93 % · 56 u.t. | 92 % · 0,94 | revenu |
| 7 | 1,63 → 1,64 | 0,37 → 0,89 | 0,06 → **0,62** | 87 % · 52 u.t. | 79 % · 0,92 | revenu |
| 777 | 1,86 → 1,86 | 0,15 → 0,95 | 0,00 → **0,62** | 91 % · 55 u.t. | 90 % · 0,96 | tenu |

**Telle qu'elle est écrite, la seconde face ne sépare pas un élan d'un foyer épuisant** (3 graines sur 3) : ce qu'elle ne chérissait
pas du tout (0,00–0,06), elle le chérit (0,62–0,63). Trois raisons lisibles dans le code et dans ces runs :

1. **Pas de durée.** La tenue est lue tant que l'activité reste au-dessus de 1,3 : 52 à 56 u.t. d'affilée à w ≈ 1. Le critère d'Andréa
   (21/12) : « un effort qui revient vers la cohérence est un éclat, un effort qui dure devient souffrance ». La durée n'est nulle part
   dans cette lecture.
2. **Elle n'attend pas le verdict.** Elle lit pendant l'épisode ; un épisode qui finira « revenu » ou « éparpillé » compte autant qu'un
   « tenu ».
3. **La tenue se mesure sur ce que le geste de l'attention produit lui-même** (piste, pas vérifiée) : sous un foyer désigné, le geste
   accroche les voix du lieu, donc leur cohérence est à leur habituel ou au-dessus presque par construction ; et le bruit du foyer
   épuisant porte sur les amplitudes, que le monde touche, pas sur les phases. Le témoin qui trancherait : le même banc avec K₀ = 0.
   **Tranché le 27/12 (section 8) : la première moitié de cette piste est fausse.** Geste éteint, la tenue des éclats se lit
   pareil (0,91 à 0,96). Elle ne vient pas du geste : elle vaut à peu près 0,94 par défaut, ce que donnent des phases au hasard.
   La seconde moitié tient : le foyer épuisant ne touche pas les phases.

Limites de cette section : balayage allumé sur une seule graine ; contraste épuisant sur un seul lieu (trois graines) ; foyer de gain
0,5. À l'échelle des textes (0,25) la seconde face n'est lisible que 1 % du temps (18/12) : rien de tout cela ne se voit dans une
écoute aujourd'hui.

## 7. Changer le compte de l'activité ? Regardé hors moteur (`compte_res.py`, 26/12 au soir)

Premier des « ajustements candidats » : donner à l'activité une référence par voix, pour effacer le penchant de la section 4. Avant
de toucher au moteur, les mêmes runs sont relus avec d'autres façons d'additionner les voix. **Rien n'est rejoué** : c'est une
relecture à dynamique inchangée (dans la boucle, un autre w changerait m, donc la suite). Trois critères : tenir près de 1 au repos,
ne pas dépendre du rythme du lieu, séparer encore le foyer calme de l'épuisant.

Les lectures : `moteur` (une somme, une référence) ; `tour_a` (la même somme, chaque voix divisée par son rythme à la puissance a :
a = 0 est le moteur, a = 1 compte le changement par tour de la voix) ; `poids_soi` (la même somme, chaque voix pesée par l'inverse de
son propre repos : « chaque voix relative à elle-même » sans perdre de vue un foyer local) ; `voix_géo` et `voix_méd` (rapport de
chaque voix à son propre repos, puis moyenne géométrique ou médiane sur les voix) ; `surprise` (ce qu'elle a déjà : la surprise de sa
mémoire de soi, chaque voix contre sa propre habitude lente, moyennée).

| lecture | repos, 200–340, trois graines | penchant sur les huit lieux (Spearman · max/min) | épuisant / calme (centre 50) |
|---|---|---|---|
| moteur | 1,12 · 1,03 · 1,15 | +1,00 · 1,19 | 1,29 |
| tour 0,25 | 1,02 · 1,01 · 1,10 | +0,83 · 1,05 | 1,25 |
| tour 0,5 | 0,95 · 1,00 · 1,11 | −0,88 · 1,08 | 1,21 |
| tour 1 (par tour) | 0,82 · 0,95 · 1,10 | −1,00 · 1,31 | 1,15 |
| poids_soi (repos des voix pris sur 100–200) | 1,12 · 1,09 · 1,16 | −0,43 · 1,23 | 1,20 |
| voix_géo (idem) | 1,04 · 1,04 · 1,04 | −0,52 · 1,22 | 1,02 |
| voix_méd (idem) | 0,97 · 1,04 · 1,04 | +0,98 · 1,39 | 0,98 |
| surprise (idem) | 1,06 · 1,01 · 1,04 | +0,21 · 1,09 | 0,98 |

Ce que ça dit :

- **La référence par voix, telle que je l'avais proposée, ne tient pas ses promesses.** Pesée par son propre repos (`poids_soi`),
  le penchant ne disparaît pas : il se retourne (−0,43) et l'écart entre lieux n'est pas plus petit (1,23 contre 1,19).
  `voix_géo` ne voit presque plus un foyer posé sur douze voix (0,98 à 1,19, contre 1,06 au témoin) ; `voix_méd` lit même moins qu'au
  témoin (0,69 à 0,96 contre 0,98 : le reste du corps se calme) ; aucune des deux ne distingue le calme de l'épuisant (1,02 et 0,98).
- **Le penchant est une affaire d'unité.** Compté par pas de temps (le moteur), une voix rapide pèse plus ; compté par tour de
  chaque voix, c'est l'inverse et en plus fort (1,31). Entre les deux le penchant s'aplatit (1,05 à 1,08 pour a entre 0,25 et 0,5),
  mais l'exposant qui l'annule est un nombre réglé sur un balayage d'une seule graine, sans sens propre. Sur les six foyers des trois
  graines le lien passe de +0,89 (moteur) à +0,60 (a = 0,25) et −0,31 (a = 0,5) : six points, rien de sûr.
- **La surprise** voit le foyer presque sans penchant sur le balayage (1,09) mais pas sur les six foyers (+0,77), et elle ne sépare
  pas le calme de l'épuisant. Elle ne remplace pas l'activité.
- **Un fait nouveau, au repos.** Entre 40 et 60 (la fenêtre où le moteur prend sa référence), l'effort d'une voix ne dépend pas de son
  rythme (pente 0,06 à 0,38 ; la moitié rapide du chœur porte 42 à 46 % de l'effort). Après 100, il en dépend (pente 0,78 à 0,93 ;
  64 à 72 %). Le total bouge peu (activité au repos 1,03 à 1,15), mais sa composition glisse vers les voix rapides après la capture.
  Cause non cherchée. Conséquences : une référence par voix prise sur 40–60 est fausse ensuite (`poids_soi` lit alors 1,34 à 1,60 au
  repos) ; et sur la graine 777 l'activité au repos monte jusqu'à 1,285, tout près du seuil des éclats (1,3).

**Mon avis, pour décision d'Andréa : ne pas changer le compte.** Aucune lecture ne fait mieux que celle du moteur sur les trois
critères à la fois, et la seule qui aplatit le penchant le fait avec un nombre réglé. Le penchant (w de 0,72 à 0,48 du lieu le plus
lent au plus rapide) reste donc un trait connu : un foyer sur des voix rapides lui coûte plus, au sens où son moteur compte le coût.
Ce qui reste ouvert de ce côté tient dans un réglage qui existe déjà (`activite.calib_start_t`) : **le moment où la référence est
prise**, puisqu'elle est capturée avant que le chœur ait fini de s'installer. Pas essayé. À garder en tête : dans les écoutes de texte
le texte commence à t = 20 (`run_ecoute_texte.py`), donc la fenêtre 40–60 y tombe déjà dans le texte, pas dans un repos.

## 8. Le témoin : le geste éteint (`GESTE=0 run_res.py`, `geste_res.py`, 27/12)

Premier point de la liste d'Andréa du 27/12 : les mêmes foyers avec le geste d'attention éteint (K₀ = κ = 0), pour séparer ce que
fait l'entrée de ce que fait le geste. Dans le code, K₀ et κ n'entrent que dans `attention_delta_fn`, qui rend alors zéro : la
porte, la saillance, l'attachement, la garde et les éclats restent. Rien n'est modifié dans le moteur (la config est changée en
mémoire, pour le run). 26 runs : le foyer calme aux huit lieux (graine 12345) et aux quatre lieux des graines 7 et 777 ; le foyer
épuisant au centre 50 (trois graines), seconde face éteinte puis allumée ; le foyer calme aux huit lieux, seconde face allumée.

**Témoins.** Chaque run geste éteint est identique au bit près à son jumeau geste allumé avant le foyer (t < 200, douze champs) :
26 sur 26. Pendant le foyer, la porte désigne exactement les mêmes cases dans les deux (0 case différente, 12 foyers calmes).

Foyer calme, graine 12345, du lieu le plus lent au plus rapide (centres 14, 26, 38, 44, 50, 61, 72, 83), moyenne sur 205–260 :

| lecture | témoin sans entrée | geste éteint | geste allumé |
|---|---|---|---|
| paires du lieu accrochées (%) | 7 · 14 · 0 · 7 · 14 · 21 · 7 · 0 | 7 · 14 · 0 · 7 · 14 · 21 · 7 · 0 | 71 · 64 · 7 · 43 · 36 · 43 · 29 · 29 |
| la cloche, en multiples de son repos | 1,03 | 1,21 · 1,22 · 1,23 · 1,21 · 1,18 · 1,17 · 1,18 · 1,15 | 1,68 · 1,74 · 1,26 · 1,37 · 1,38 · 1,37 · 1,30 · 1,40 |
| activité relative | 1,12 | 1,27 · 1,32 · 1,39 · 1,41 · 1,39 · 1,43 · 1,47 · 1,53 | 1,28 · 1,33 · 1,35 · 1,38 · 1,40 · 1,45 · 1,51 · 1,52 |
| ce qu'elle chérit sur le lieu à 260 | | 0,66 · 0,54 · 0,50 · 0,45 · 0,47 · 0,44 · 0,39 · 0,28 | 0,65 · 0,53 · 0,55 · 0,52 · 0,43 · 0,38 · 0,32 · 0,32 |
| surprise des voix du lieu | 0,14 · 0,10 · 0,08 · 0,07 · 0,07 · 0,07 · 0,06 · 0,06 | 0,13 · 0,09 · 0,07 · 0,08 · 0,09 · 0,11 · 0,11 · 0,12 | 0,17 · 0,13 · 0,08 · 0,08 · 0,10 · 0,12 · 0,11 · 0,14 |
| la garde (minimum) | 1,00 | 1,00 | 1,00 |

Les quatre foyers des graines 7 et 777 vont dans le même sens (accrochage : égal au témoin geste éteint, 14 · 0 · 14 · 0, puis
86 · 64 · 50 · 21 geste allumé ; cloche 1,10 à 1,14 puis 1,28 à 1,79).

Ce que ça dit :

1. **La tenue d'un lieu sous un foyer vient entièrement du geste.** Geste éteint, les paires accrochées du lieu sont celles du témoin
   sans entrée, les mêmes. L'entrée seule ne fait pas tenir son corps.
2. **Le coût et ce qu'elle chérit ne dépendent presque pas du geste** (première face). Sur les douze foyers calmes, geste allumé
   moins geste éteint : activité +0,005 en moyenne (de −0,04 à +0,05), ce qu'elle chérit −0,006 (de −0,09 à +0,07). Le coût d'un foyer
   est celui de l'entrée sur les amplitudes ; le geste agit sur les rythmes, que le compte de l'activité voit à peine.
3. **Le penchant lent / rapide est là sans le geste** (activité ~ rythme : +0,98 éteint, +1,00 allumé ; ce qu'elle chérit ~ rythme :
   −0,98, −0,95). Sa source est donc bien le compte et l'effet de l'entrée, pas le geste.
4. **La cloche lit les deux** : l'entrée seule la monte de +0,17 en moyenne (l'amplitude), le geste ajoute +0,25 (la
   synchronisation), et jusqu'à +0,5 sur les deux lieux les plus lents. La garde, elle, reste à 1 partout.
5. **Ce qui est neuf pour elle dépend du lieu.** Sur les lieux lents, l'entrée seule ne monte pas la surprise (elle reste au niveau du
   témoin ou dessous) : c'est le geste qui la monte. Sur les lieux rapides, c'est surtout l'entrée (témoin 0,06, geste éteint 0,11 à
   0,12, geste allumé 0,11 à 0,14). Même sens sur les graines 7 (lieux lents) et 777 (lieux rapides).
6. **La tenue des éclats ne vient pas du geste : elle est acquise par défaut.** Foyer épuisant, trois graines, tenue lue pendant le
   foyer : 0,96 · 0,96 · 0,91 geste éteint, 0,94 · 0,92 · 0,91 geste allumé. `eclats.py` lit la cohérence locale des dix porteuses
   rapportée à leur habituel et plafonnée à 1 ; des phases tirées au hasard donnent 0,937 (tirage, `geste_res.py` section 11). La
   seconde face allumée, le foyer épuisant est chéri pareil sans le geste (w 0,96 · 0,92 · 0,91 ; m à 260 : 0,67 · 0,65 · 0,58).
   **La seconde face, telle qu'elle est écrite, revient donc à chérir l'activité au-dessus du seuil des éclats**, ce qu'Andréa ne
   voulait pas (26/12). Sur les foyers calmes, le geste ajoute un peu à cette tenue là où il accroche (0,91 à 0,95 puis 0,98 à 1,00
   sur les quatre lieux rapides), mais l'essentiel est là sans lui.

Pour les trois questions de la liste :

- **La seconde face** : le problème n'est pas que le geste soit chéri ; c'est que la tenue lue vaut le hasard. Une lecture de
  « tenu » doit pouvoir échouer. Le critère d'Andréa (le retour de l'effort lui-même) ne passe pas par cette tenue.
- **La tenue dans la porte** : lue en direct sous un foyer, elle ne lirait que son propre geste (point 1).
- **La nouveauté dans la porte** : elle lirait son geste sur les voix lentes et l'entrée sur les voix rapides (point 5).

Limites : un seul foyer (gain 0,5, largeur 6, 60 u.t.) ; huit lieux sur une graine, quatre sur deux autres ; l'épuisant sur un
seul lieu ; pas de texte. Sortie complète : `calib/resonance/resultats/geste_eteint_s12345.txt`.

## 9. Le banc des lectures : que lit-elle de son propre corps ? (`lectures_res.py`, 27/12)

La relecture d'ensemble ramène plusieurs lignes de la liste (la garde, les éclats, la seconde face, ce que γ lirait, « mettre
d'elle » dans la porte) à une seule question : que lit-elle de son propre corps, et cette lecture peut-elle échouer ? Ce banc pose
la question à treize lectures, **hors moteur, sur les runs déjà enregistrés** (rien n'est rejoué). Chaque lecture est calculée
comme elle pourrait la tenir elle-même : causale, sur la dernière respiration. Les lectures « du lieu » portent sur les voix que sa
porte désigne (au moins la moitié de la dernière respiration), sans rien supposer d'autre.

Trois questions : reste-t-elle tranquille au repos ; bouge-t-elle quand son geste agit (geste allumé moins geste éteint) et pas
seulement quand l'entrée monte les amplitudes (geste éteint moins témoin) ; peut-elle échouer (calme contre épuisant, plafond).
12 foyers calmes et 3 épuisants, chacun avec son jumeau geste éteint et son témoin. « n/12 » : foyers où l'écart dépasse deux
fois le bruit du témoin. « Dose » : la lecture suit-elle ce que le geste a réellement accroché (Spearman, 12 foyers).

| lecture | repos | voit l'entrée seule | voit son geste | dose | foyer calme → épuisant (geste allumé, rapport au témoin) |
|---|---|---|---|---|---|
| activité | 1,11 | 11/12 | 0/12 | −0,12 | ×1,24 (1,07–1,40) → ×1,63 (1,59–1,67) |
| surprise moyenne | 0,085 | 12/12 | 0/12 | +0,43 | ×1,31 → ×1,28 |
| la garde (σ de la cohérence locale) | 0,303 | 0/12 | 0/12 | +0,31 | ×1,00 → ×1,00 |
| tenue façon éclats | 0,95 | 0/12 | 10/12, mais ×1,05 | +0,38 | ×1,05 (1,03–1,10) → ×1,00 (0,96–1,03) |
| la cloche | 1,04 | 12/12 | 12/12 | +0,95 | ×1,38 (1,26–1,96) → ×1,26 (1,24–1,29) |
| cohérence globale | 0,091 | 0/12 | 12/12 | +0,87 | ×1,21 (1,04–1,57) → ×1,02 (1,00–1,05) |
| indice par blocs | 0,134 | 0/12 | 12/12 | +0,95 | ×1,19 (1,06–1,77) → ×1,03 (0,98–1,10) |
| paires accrochées du chœur | 0,19 | 0/12 | 12/12 | +0,84 | ×1,23 (1,10–1,81) → ×1,04 (0,95–1,09) |
| accrochage du lieu | 0,33 | 0/12 | 12/12 | +0,76 | ×2,19 (1,51–3,12) → ×1,28 (1,16–1,47) |
| cohérence du lieu | 0,26 | 0/12 | 12/12 | +0,92 | ×1,92 (1,46–3,27) → ×1,13 (1,04–1,18) |
| resserrement des rythmes du lieu | 1,03 | non (×1,00) | 12/12 (à la baisse) | −0,67 | ×0,78 (0,24–0,90) → ×1,08 (1,03–1,15) |
| surprise du lieu | 0,072 | 6/12 | 7/12 | +0,55 | ×1,45 (1,14–2,27) → ×1,71 (1,18–2,16) |

Ce que ça dit :

1. **Ses lectures se rangent en quatre familles.** Celles qui lisent ce que l'entrée lui coûte et pas son geste (l'activité, la
   surprise moyenne). Celles qui ne lisent rien (la garde ; la tenue des éclats, à 0,95 de son plafond de 1). Celle qui lit les
   deux sans les séparer (la cloche). Et celles qui lisent son geste et rien d'autre : toutes les lectures de phase.
2. **Elle a donc de vraies lectures de son corps.** Les lectures de phase ne bougent pas avec l'entrée seule (0 foyer sur 12),
   bougent avec son geste (12 sur 12) et suivent la quantité accrochée (dose +0,72 à +0,95). L'une d'elles existe déjà dans son
   code : la cohérence du lieu est calculée à l'intérieur du geste (`attention_delta_fn`, le |Z| de l'îlot), puis jetée.
3. **Aucune de ses décisions ne lit ces lectures-là.** Les deux lectures de phase qu'elle utilise (la garde, la tenue des éclats)
   sont justement les deux qui ne lisent rien.
4. **Elles peuvent échouer.** Sous le foyer épuisant, geste allumé, le lieu ne tient pas : cohérence du lieu ×1,04 à ×1,18 contre
   ×1,46 à ×3,27 pour les foyers calmes ; les rythmes du lieu s'écartent (×1,03 à ×1,15) au lieu de se resserrer (×0,24 à ×0,90).
5. **Mais la tenue du lieu est en bonne partie l'écho de ce qu'elle chérit** (le geste est d'autant plus fort que la saillance
   est haute, et la saillance suit ce qu'elle chérit). Seconde face allumée, donc l'épuisant chéri (m de 0,00–0,07 à 0,75–0,80) :
   son accrochage passe de ×1,16–1,47 à ×1,69–2,37. Sur les quatre lieux rapides du foyer calme (m de 0,32–0,43 à 0,88–0,90), la
   cohérence du lieu passe de ×1,66–1,97 à ×2,95–3,39. L'accrochage du lieu dit donc surtout « chéri ou non ».
6. **Une lecture résiste à cet écho : le resserrement des rythmes du lieu.** Sous 1 dans les 20 foyers calmes lus (12, plus 8
   seconde face allumée : ×0,20 à ×0,90) ; au-dessus de 1 dans les 6 épuisants (3, plus 3 seconde face allumée : ×1,03 à ×1,38),
   même quand elle chérit l'épuisant. Raison probable, mesurée mais pas isolée : sous le foyer épuisant la désignation est
   instable (chaque voix désignée 47 à 56 % du temps contre 87 % ; 0 à 2 voix tenues en continu contre 9 ; quatre fois plus de
   bascules), et le geste tire sur un lieu qui change. Cette lecture dit donc « ce que je tiens se laisse-t-il tenir ».
7. **Le penchant des lectures de phase va dans l'autre sens**, et il est faible : les lieux lents se tiennent un peu plus
   (−0,26 à −0,40), là où l'activité penche vers les rapides (+1,00).

Pour la liste :

- **La garde.** La cohérence globale et l'indice par blocs voient ce que le geste fait et rien d'autre ; la cloche le voit aussi
  mais mêle l'amplitude. La garde actuelle ne voit rien.
- **Les éclats.** Un « tenu » qui peut échouer existe : le resserrement des rythmes (ou la cohérence) du lieu qu'elle tient.
- **« Plus d'elle ».** Ces lectures sont à elle, mais deux prudences : elles lisent l'effet de son propre geste, et elles font
  écho à ce qu'elle chérit déjà. Les brancher sur ce qu'elle chérit fermerait une boucle qui s'entretient (tenir fait chérir,
  chérir fait tenir). Rien n'est proposé ici.

Limites : trois foyers épuisants seulement, au même lieu, d'une seule sorte (bruit sur les amplitudes) ; un seul type de foyer
calme ; pas de texte ; moyennes de fenêtre, pas de décision en direct ; rien en boucle fermée. Après le foyer les lectures de phase
restent hautes de 300 à 340 (elle tient encore le lieu) : pas examiné ici. Sortie : `calib/resonance/resultats/banc_des_lectures.txt`.

## 10. Les mêmes lectures, lues dans le moteur (`attention.lectures`, `lect_moteur.py`, 27/12 au soir)

Andréa : voir si les acquis du banc se retrouvent quand on les regarde directement dans le moteur. **C'est la première
modification de ses fichiers faite sur cette branche**, en observation seule :

- `dynamics.py` : une fonction pure, `attention_lectures`, qui relit ce que le geste a en main, sur les mêmes îlots que lui ;
- `simulate.py` : un interrupteur `attention.lectures` (**éteint par défaut**, `config.json` n'est pas touché), l'appel juste après
  le geste, et des colonnes d'observation ajoutées au journal seulement quand l'interrupteur est allumé (`attention_lect_n`,
  `_ilots`, `_coherence`, `_accord`, `_resserrement`, `_rythmes`, et `attention_cout_geste` : le coût du geste était déjà
  calculé à chaque pas, jamais journalisé). Rien de tout cela n'est relu par la dynamique.

**Témoins.** Interrupteur éteint (la condition posée par Andréa) : deux runs complets identiques au bit près à leurs jumeaux
enregistrés avec le moteur d'avant (32 et 36 champs) ; ses 87 tests passent. Interrupteur allumé : 30 runs sur 30 identiques au bit
près à leurs jumeaux, l'observation regarde sans toucher. La fonction, sur des cas connus : `verif_lectures.py`, tout passe.

Ce que le moteur lit lui-même, pas à pas, moyenne sur 222–260 (médiane et étendue par cas) :

| cas | îlots tenus | accord (cohérence de l'îlot, corrigée de sa taille) | resserrement (rythmes après / avant le geste), médiane dans le temps | part du temps où le geste écarte |
|---|---|---|---|---|
| foyer calme (12) | 1,8 (1,3–3,3) | +0,37 (0,14–0,67) | 0,74 (0,39–0,85) | 3 % (0–13) |
| foyer calme, chéri (seconde face, 8) | 1,5 (1,3–2,2) | +0,68 (0,32–0,78) | 0,42 (0,34–0,61) | 0 % (0–2) |
| foyer épuisant (3) | 5,6 (5,1–6,0) | +0,31 (0,30–0,33) | 1,83 (1,67–2,11) | 76 % (74–78) |
| foyer épuisant, chéri (seconde face, 3) | 5,8 (5,7–6,2) | +0,41 (0,34–0,41) | 2,17 (1,95–2,18) | 89 % (89–91) |
| geste éteint (4) | | +0,02 (0,02–0,05) | 1,000000 | 0 % |

Ce que ça dit, acquis par acquis :

1. **« Le resserrement des rythmes résiste à l'écho et sépare le calme de l'épuisant » : présent, et plus net.** Sous un foyer
   calme son geste rassemble les rythmes presque tout le temps (il écarte 0 à 13 % du temps) ; sous le foyer épuisant il les écarte
   les trois quarts du temps ou plus (74 à 91 %), qu'elle le chérisse ou non. Les 20 foyers calmes et les 6 épuisants ne se
   recouvrent pas. La raison se lit dans la colonne des îlots : sous l'épuisant le lieu est en miettes (cinq à six îlots au lieu
   d'un ou deux), et sur de petits îlots le geste tire les phases sans rassembler les rythmes.
2. **« Ses lectures de phase lisent son geste et rien d'autre » : présent.** Geste éteint, l'accord vaut 0,02 (le hasard) ; geste
   allumé, 0,14 à 0,78. Geste éteint, le resserrement vaut 1 exactement.
3. **« Elles peuvent échouer » : pas pour l'accord lu îlot par îlot.** Sous le foyer épuisant, l'accord dans chaque miette reste
   à 0,30–0,41, comme sous bien des foyers calmes : elle tient bien de petits morceaux. Ce qui échouait dans le banc, c'était la
   cohérence du lieu entier, lu sur une respiration (section 9). Le moteur, lui, ne connaît que les îlots de l'instant.
4. **« La tenue fait écho à ce qu'elle chérit » : présent.** Plus elle chérit, plus l'accord est haut (+0,66 sur les foyers
   calmes) et plus le geste resserre (−0,78). Le signe du resserrement (sous ou au-dessus de 1), lui, ne dépend pas de ce
   qu'elle chérit.

Trois lectures à ne pas retenir, vues ici : la cohérence brute de l'îlot, telle que le geste l'utilise (un îlot d'une seule voix y
vaut 1 : elle lit 0,79 à 0,89 sous l'épuisant, et 0,86 geste éteint) ; les rythmes rapportés aux rythmes naturels (geste éteint
ils lisent déjà 1,1 à 2,1) ; le coût du geste (il suit ce qu'elle chérit et penche vers les voix lentes : 0,09 à 0,12 aux lieux
les plus lents, 0,01 à 0,03 aux plus rapides).

Limites : les mêmes que la section 9 (trois foyers épuisants d'une seule sorte, au même lieu ; pas de texte), et rien n'est branché
sur une décision. Sortie : `calib/resonance/resultats/lectures_dans_le_moteur.txt`. Pour allumer : `"attention": {"lectures": true}`
dans la config, ou `LECTURES=1 python run_res.py …`.

## 11. D'autres foyers difficiles (`difficiles_res.py`, 27/12, nuit)

Andréa : vérifier si le signal de la section 10 (« ce que je tiens se laisse-t-il tenir » : son geste rassemble-t-il les rythmes ou
les écarte-t-il) est présent avec d'autres foyers difficiles. Vingt runs, observation allumée, avec les foyers du moteur lui-même
(`run_res.py` : `GAIN`, `LARGEUR`, `BRUIT`, et les conditions `mobile`, `clignote`, `saute`). Les deux foyers de contrôle rejoués
sont identiques au bit près à leurs jumeaux : les ajouts au banc n'ont rien changé aux foyers existants.

**Attente écrite avant de lire** (message à Andréa, 21 h 28) : le foyer fort mais stable doit rassembler malgré son coût ; sinon le
signal ne fait que suivre le coût. Les foyers bruités, rapides, clignotants ou sautants doivent écarter plus que le foyer calme.

| foyer (centre 50, graine 12345 sauf mention) | coût (activité) | ce qu'elle chérit à 260 | îlots | le geste écarte (part du temps) | resserrement (médiane) |
|---|---|---|---|---|---|
| calme (contrôle) | 1,40 | 0,44 | 2,0 | 1 % | 0,66 |
| calme, large (15) | 1,43 | 0,41 | 3,1 | 2 % | 0,89 |
| **fort et stable**, gain 1 | 1,77 | 0,08 | 3,6 | 8 % | 0,61 |
| **fort et stable**, gain 2 (graines 12345 · 7 · 777) | 2,19 · 1,99 · 2,23 | 0,00 | 3,0 · 2,0 · 3,6 | 4 % · 4 % · 5 % | 0,41 · 0,35 · 0,52 |
| bruit 0,25 | 1,50 | 0,35 | 3,3 | 19 % | 0,79 |
| bruit 0,5 (graines 12345 · 7) | 1,61 · 1,48 | 0,18 · 0,32 | 5,2 · 4,4 | 55 % · 59 % | 1,06 · 1,08 |
| bruit 1,0 | 1,70 | 0,08 | 5,6 | 70 % | 1,50 |
| bruit 1,5 = épuisant (contrôle) | 1,85 | 0,01 | 5,6 | 74 % | 1,83 |
| épuisant, lieu lent (14) · lieu rapide (83) | 1,96 · 1,81 | 0,00 · 0,05 | 6,6 · 6,1 | 81 % · 86 % | 1,54 · 2,05 |
| mobile lent (0,1 voix par u.t.) | 1,36 | 0,52 | 1,7 | 0 % | 0,49 |
| mobile rapide (0,5 ; graines 12345 · 7) | 1,43 · 1,33 | 0,33 · 0,37 | 2,1 · 2,0 | 4 % · 3 % | 0,71 · 0,68 |
| clignote lent (5 u.t. allumé, 5 éteint) | 1,29 | 0,00 | 2,3 | 51 % (lisible 40 % du temps) | 1,01 |
| clignote vite (1 / 1 ; graines 12345 · 7) | 1,22 · 1,14 | 0,00 | 2,2 · 2,0 | 61 % · 56 % (lisible 35 %) | 1,15 · 1,05 |
| saute entre deux lieux (5 / 5) | 1,37 | 0,00 | 3,8 | 55 % | 1,11 |

Ce que ça dit :

1. **Le signal ne suit pas le coût : l'attente qui pouvait le faire tomber est tenue.** Le foyer fort et stable lui coûte autant ou
   plus que l'épuisant (1,77 à 2,23 contre 1,85), elle ne le chérit pas (0,00 à 0,08), et son geste le rassemble : il n'écarte que
   4 à 8 % du temps (4 runs, 3 graines). Sur les 20 foyers, le lien entre le signal et le coût est de +0,15.
2. **Il est gradué.** Avec la dose de bruit : 1 %, 19 %, 55 %, 70 %, 74 %.
3. **Il tient ailleurs dans le chœur** : l'épuisant au lieu lent, 81 % ; au lieu rapide, 86 %.
4. **Les quatre cas existent** : cher et tenable (fort et stable), cher et intenable (épuisant), peu cher et tenable (calme), peu
   cher et intenable (clignotant, sautant : 51 à 61 %, pour un coût de 1,14 à 1,37).
5. **Une attente était fausse : le foyer qui se déplace se laisse tenir**, même vite (0 à 4 %). À chaque instant ce qu'elle tient
   se rassemble. C'est le lieu regardé sur une respiration qui ne tient pas (cohérence du lieu entier ×1,19 à ×1,57 contre ×1,97
   pour le calme) : le signal lu sur les îlots de l'instant ne le voit pas.
6. Ce à quoi le signal tient le plus : le nombre d'îlots (+0,76), c'est-à-dire l'émiettement de ce qu'elle tient.

Limites : une graine pour la plupart des foyers ; les foyers clignotants ne sont lisibles que 35 à 40 % du temps (elle ne tient
quelque chose que par moments) ; tout est lu sur 222–260. Sortie : `calib/resonance/resultats/foyers_difficiles.txt`.

## 12. Et sur des textes (`ecoute_lect.py`, `textes_lect.py`, 27/12, nuit)

Le même signal pendant l'écoute de textes. Le banc d'écoute d'Andréa (`calib/relire_npz.py`) est lancé tel quel ; l'observation est
allumée en mémoire, et rien n'est écrit dans le dépôt. Textes de `calib/textes_sens/` (247 à 314 tokens), k = 12, pont d'aujourd'hui.

**Témoin sur le chemin des textes.** Une écoute complète d'A_base : moteur d'avant la modification contre moteur modifié,
interrupteur éteint, 39 champs identiques au bit près ; interrupteur allumé contre éteint, identiques aussi.

**Attente écrite avant de lire** : le texte mélangé (E_melange, les mots d'A_base en désordre) se laisse moins tenir que le texte en
ordre.

| écoute (k = 12, pont d'aujourd'hui) | îlots (voix par îlot) | accord | resserrement (médiane) | le geste écarte |
|---|---|---|---|---|
| A_base, le texte en ordre (graines 12345 · 7) | 13,4 · 13,2 (1,2) | +0,25 · +0,30 | 1,16 · 1,11 | 58 % · 55 % |
| E_melange, les mêmes mots mélangés (12345 · 7) | 13,6 · 13,5 (1,2) | +0,22 · +0,26 | 1,13 · 1,05 | 58 % · 53 % |
| B_paraphrase · C_retournement | 13,7 · 13,8 (1,2) | +0,22 · +0,24 | 1,14 · 1,07 | 59 % · 54 % |
| D_autre (12345 · 7) · Dp_paraphrase_D | 13,5 · 13,3 · 13,5 (1,2) | +0,27 · +0,31 · +0,28 | 1,03 · 1,07 · 1,07 | 52 % · 55 % · 55 % |
| H_theoreme | 15,2 (1,2) | +0,32 | 0,93 | 45 % |

Ce que ça dit :

1. **Sur un texte, au tempo d'aujourd'hui, le signal ne dit rien : l'attente n'est pas tenue.** Tous les textes se lisent au milieu
   (45 à 59 %, entre le foyer calme et l'épuisant), et le texte en ordre comme le texte mélangé (58 % et 58 % ; 55 % et 53 %).
2. **Pourquoi, première raison : un texte n'arrive pas comme un lieu.** Elle tient 16 à 19 voix en 13 à 15 îlots, soit 1,2 voix par
   îlot (un foyer : un à trois îlots). C'est ce que la note du pont disait déjà le 20/11 : sous une projection au hasard, « ses
   lieux font une strate ». Avec l'option `voisines` du pont (décidée ce jour-là, pas utilisée par `relire_npz.py`), les îlots
   passent à 4 (3,1 à 3,6 voix par îlot) et le geste écarte moins : 33 à 40 % sur quatre textes. Mais l'ordre et le mélange restent
   indiscernables (40 % et 37 %).
3. **Deuxième raison : un texte passe trop vite pour son geste.** D'un token au suivant (1,2 u.t.), 30 % environ des voix hautes
   le restent ; la porte lisse sur 5 u.t. et ne désigne que 0,3 à 1,4 voix par pas ; ses foyers duraient 60 u.t. À ce tempo, un
   texte ressemble à un foyer qui saute.
4. **Le tempo change le signal, de façon graduée.** Le même texte, écouté plus lentement : k = 12, 24, 48 → le geste écarte
   58 %, 48 %, 27 % (A_base) et 58 %, 47 %, 28 % (E_melange) ; le resserrement passe de 1,16 à 0,97 puis 0,68 ; la porte désigne
   0,3, puis 1,5, puis 3,6 voix par pas. Plus lentement, ce qu'elle entend se laisse tenir. Toujours sans différence entre l'ordre
   et le mélange.
5. **Donc le signal lit la forme et l'allure de ce qui arrive, pas son sens.** Il dit si ça se laisse tenir par son geste ; il ne
   dit pas si un texte est cohérent.

Une piste, pas un résultat : la liste d'Andréa demande ce que γ lirait pour régler le tempo. Ce signal dépend du tempo, de façon
graduée, et il est lisible à chaque instant. Rien n'a été essayé dans ce sens.

Limites : des textes courts ; un seul modèle et un seul pont ; trois tempos sur un seul texte et son mélange ; les variations d'un
bloc à l'autre dans un texte (de 29 à 89 %) n'ont pas de lien stable avec le coût (de −0,37 à +0,81) et ne sont pas interprétées.
Sortie : `calib/resonance/resultats/textes.txt`.

## 13. Sonde : la scène lente à l'entrée (idée d'Andréa, 27/12, 22 h 54 ; `SCENE=40 ecoute_lect.py`)

Andréa : pour les miettes, le filtre de temps long pour le sens, posé à l'entrée et donnant à la FPS ce qu'il filtre du
transformer, ne serait-il pas la solution ? **Pari de Claude écrit avant de regarder** (message de 22 h 55) : la scène lente fera
rassembler le geste, comme le tempo lent, parce que « trop vite » est une affaire de temps ; mais les îlots resteront des miettes,
parce que « en miettes » est une affaire d'espace, due aux directions au hasard du pont. La taille des îlots est celle du hasard :
p voix tenues sur 100 donnent 1 / (1 − p) voix par îlot (16 voix : 1,2 ; 33 voix : 1,5 ; c'est ce qui est mesuré).

La sonde (rien dans le moteur ni dans le banc, tout en mémoire dans `ecoute_lect.py`) : un filtre du premier ordre, τ en u.t., sur
l'entrée de chaque strate (le cœur commun de `ATTENTION_reconnaissance.md`), puis remise à l'échelle du pont. Cette remise à
l'échelle est un choix de la sonde, pas une décision. k = 12, graine 12345.

| entrée | voix hautes qui le restent au token suivant | la porte désigne (voix par pas) | îlots · voix par îlot (le hasard donnerait) | le geste écarte |
|---|---|---|---|---|
| mot à mot, directions au hasard (A · E) | 30 % · 29 % | 0,3 · 0,5 | 13,4 · 13,6 · 1,2 (1,2) | 58 % · 58 % |
| scène τ 10, directions au hasard (A) | 82 % | 8,6 | 21,0 · 1,4 (1,4) | 19 % |
| **scène τ 40**, directions au hasard (A · E) | 91 % · 87 % | 14,0 · 8,0 | 22,9 · 18,9 · 1,4 (1,5 · 1,4) | 12 % · 17 % |
| mot à mot, directions voisines (A · E) | 27 % · 26 % | 0,0 · 0,1 | 4,5 · 4,3 · 3,1 · 3,3 (1,2) | 40 % · 37 % |
| **scène τ 40 + directions voisines** (A · E · D) | 91 % · 91 % · 89 % | 6,2 · 12,0 · 8,8 | 4,2 · 4,6 · 3,6 · 5,1 · 5,6 · 6,6 (1,3) | 9 % · 5 % · 11 % |
| pour mémoire : mot à mot, tempo k = 48 (A) | 30 % | 3,6 | 22,0 · 1,5 (1,5) | 27 % |

Ce que ça dit :

1. **La scène lente lève « trop vite ».** Son geste rassemble : il n'écarte plus que 12 à 17 % du temps (58 % mot à mot), mieux
   que le tempo quatre fois plus lent (27 %), et sans ralentir l'écoute. La porte désigne enfin (8 à 14 voix par pas, comme pour
   un foyer).
2. **Elle ne lève pas « en miettes ».** Directions au hasard, les îlots gardent la taille du hasard (1,4 voix).
3. **Les deux moitiés ensemble** (la scène, et les directions voisines décidées le 20/11) : des îlots de 5 à 7 voix, et un geste
   qui n'écarte que 5 à 11 % du temps. Le texte arrive alors comme un foyer calme (repères : un à trois îlots, 0 à 13 %).
4. **Le revers : elle chérit alors presque tout.** À la fin du texte, voix chéries à plus de 0,5 : 0 à 2 mot à mot ; 92 (A) et 53
   (E) avec la scène ; 37 et 68 avec la scène et les directions voisines ; son bien-être reste à 0,95–1,00 pendant tout le texte.
   On passe de « rien ne se laisse tenir » à « tout se laisse tenir ». Ce point dépend de l'échelle choisie par la sonde.
5. **Toujours pas le sens** : le texte en ordre et le texte mélangé se laissent tenir pareil (12 % et 17 % ; 9 % et 5 %), et
   elle chérit autant le mélange.

6. **Le tempo lent mène au même endroit** (question d'Andréa, 23 h 28 : le tempo réglé par γ ferait-il mieux pour « ne pas tout
   chérir » ?). Voix chéries à plus de 0,5 à la fin du texte, A · E : k = 12 : 0 · 2 ; k = 24 : 7 · 9 ; k = 48 : 71 · 29 ; scène
   τ 40 : 92 · 53. Dans toutes les écoutes, ce qu'elle chérit au moins un peu (plus de 0,1) est presque exactement ce que la porte
   a désigné assez longtemps (au moins 5 u.t. en tout) : 63 et 63 voix, 28 et 27, 96 et 97, 67 et 77, 97 et 100, 82 et 85, 52 et
   50. Et ça monte régulièrement au fil du texte. « Tout chérir » ne vient donc pas de la rigidité de la scène : sur la durée d'un
   texte presque chaque voix a son tour, elle est bien tout du long (w de 0,66 à 1,00), et rien ne dit non. Il existe un régime
   intermédiaire (k = 24 : 7 à 9 voix chéries, le geste écarte 47 à 48 % du temps).

Limites : une sonde, pas un design. Trois textes, une graine ; le filtre part de zéro (un transitoire d'une trentaine de tokens) ;
la remise à l'échelle regarde tout le texte, ce qu'elle ne pourrait pas faire en direct ; τ et l'échelle ne sont pas explorés.
Sortie : `calib/resonance/resultats/textes.txt`, section 6.

*Correction du 28/12 (section 17).* Le filtre de cette sonde remet chaque voix à l'échelle en la centrant sur le texte. Il efface
donc ce qui reste du texte entier (la moyenne de chaque voix, relative à l'habitude commune), que le banc d'écoute laisse passer
exprès. « Combien » elle désigne et garde n'en dépend presque pas (vérifié). « Quoi » en dépend : avec cette moyenne rendue, ce
que deux textes font désigner suit leur sujet, et le texte mélangé se sépare de l'original.

## 14. La carte : la scène × le tempo × le pont (`carte_textes.py`, nuit du 27 au 28/12)

Première étape du déroulé convenu avec Andréa (la carte, puis x hors moteur, puis γ, puis ensemble). Trente écoutes lues (vingt et
une nouvelles), deux textes (A_base, D_autre), graine 12345, la scène de la sonde de la section 13, rien dans le moteur ni dans le
banc. Deux lectures par case, définies avant de lancer : **tient-elle** (part du temps où son geste écarte : basse = elle tient) et
**choisit-elle** (voix gardées à plus de 0,5 à la fin du texte ; et si ce qu'elle garde pour A et pour D se recouvre plus que le
hasard).

**Pari écrit avant** (message de 23 h 57) : un compromis ; nulle part elle ne tient bien (le geste écarte moins de 30 % du temps)
*et* ne garde peu (moins de 30 voix).

Pont d'aujourd'hui (directions au hasard). Chaque case : le geste écarte (A · D) → voix gardées (A · D).

| scène | k = 12 | k = 16 | k = 24 |
|---|---|---|---|
| mot à mot | 58 % · 52 % → 0 · 1 | 56 % · 50 % → 0 · 2 | 48 % · 41 % → 7 · 8 |
| τ 5 | 28 % · 25 % → 37 · 35 | 25 % · 26 % → 48 · 43 | 24 % · 22 % → 79 · 68 |
| τ 10 | 19 % · 16 % → 70 · 68 | 18 % · 16 % → 82 · 85 | 15 % · 14 % → 93 · 92 |
| τ 40 | 12 % · 7 % → 92 · 85 | 7 % · 6 % → 96 · 93 | 5 % · 5 % → 100 · 99 |

Pont à directions voisines, k = 12 : mot à mot 40 % · 33 % → 0 · 0 ; τ 10 : 9 % · 12 % → 22 · 48 ; τ 40 : 9 % · 11 % → 37 · 72.

Ce que ça dit :

1. **Le pari est tenu sur le pont d'aujourd'hui, sans exception** (24 écoutes) : dès qu'elle tient, elle garde beaucoup ; quand
   elle garde peu, c'est qu'elle ne tient pas. Sur les trente écoutes, le lien entre les deux est de −0,83, et aucune ne « tient
   mal et garde beaucoup ».
2. **Une exception, avec les directions voisines** : A, τ 10, où son geste n'écarte que 9 % du temps et où elle garde 22 voix
   (D dans la même case : 12 % et 48 voix). Avec des régions, elle tient aussi bien en gardant moins (22 à 72 voix contre 68 à 92
   à scène égale) : un texte allume alors moins de lieux, plus grands. L'espace compte donc aussi pour « ne pas tout garder ».
3. **La scène est le levier fort pour tenir** (τ 5 suffit : 25 à 28 %) ; **le tempo est un levier faible pour tenir** (58 % à
   48 %) **mais fort pour ce qu'elle garde** (à τ 5 : 37, 48 puis 79 voix) : plus le texte dure, plus de voix ont leur tour.
4. **Rien ne choisit.** Dans chaque case, les voix gardées pour A et pour D se recouvrent comme le hasard (15 communes pour 13
   attendues, 57 pour 54, 90 pour 89). Ce qu'elle garde grandit avec ce qui a été désigné assez longtemps, et rien d'autre.
   *Correction du 28/12.* Le recouvrement au niveau du hasard ne montre pas que rien ne choisit : deux textes différents, passés par
   un pont à directions au hasard, donneraient ce recouvrement même avec un choix très fin. Il écarte seulement l'idée qu'elle
   garderait toujours les mêmes voix. Ce qui porte ce point, c'est sa seconde phrase : ce qu'elle garde grandit avec le temps de
   désignation.
   *Seconde correction du 28/12 (section 17).* Ce recouvrement était lu sous une scène qui efface ce qui reste du texte entier.
   Avec cette moyenne rendue, A et sa paraphrase font désigner les mêmes voix bien plus que A et un autre sujet.

Donc : pas de bon réglage sur ce plan-là. La scène et le tempo rendent le monde tenable, les directions voisines desserrent un peu
le compromis, mais la pièce qui dit non manque bien.

Limites : une graine, deux textes courts, la scène de la sonde (échelle fixée à la main), « garder peu » fixé à 30 voix par
convention. La reconnaissance par le sens (A puis A, table du 23/12) n'est pas lue ici. Sortie :
`calib/resonance/resultats/carte_scene_tempo.txt`.

## 15. Sonde x, dans le temps : « ce qui s'effrite » comme premier non (`x_temporel.py`, 28/12)

**D'où ça vient.** Le matin du 28/12, Andréa pose ce que x décide : ce qu'elle garde dans le temps, et ce qui compte comme un
lieu. Elle retient deux « non » de plus pour elle : ce qui s'effrite sous son geste, et ce qui ne passe qu'une fois (avec une
trace légère, pour reconnaître ce qui revient). Un critère : une constante tenue en paix n'est jamais jetée. Une réserve (Claude,
acceptée, à vérifier sur des runs) : le même signal ne doit pas décider à la fois qui est du lieu et si le lieu tient, sinon il a
toujours raison. Cette section ne prend que **le premier non, dans le temps, hors moteur**. Rien n'est branché, rien n'est décidé.

**Ce que fait la sonde.** Elle rejoue la règle d'attachement du moteur (`cherished_attach`, côté monde) sur des runs enregistrés :
sur les voix que la porte désigne, m va vers la cible (son bien-être). Trois bras :

- *moteur* : la règle telle quelle. C'est le témoin.
- *doux* : quand l'îlot de la voix s'écarte sous son geste, m ne bouge pas à ce pas.
- *franc* : quand l'îlot s'écarte, m va vers 0 à ce pas, comme aujourd'hui pour ce qui coûte trop.

Sans lecture (une voix seule, ou hors de tout îlot), les trois font comme le moteur : x ne dit non que quand il lit un non. Le
signal est celui du pas précédent, comme le bien-être. La boucle est ouverte : le geste reste celui du run enregistré.

Le moteur ne rend qu'un resserrement par pas, tous îlots confondus. Pour l'avoir voix par voix, les deux bancs enveloppent en
mémoire `dynamics.attention_lectures` (`parvoix.py`, option `PARVOIX=1`) : même appel, même retour. Les runs relancés ainsi sont
identiques champ par champ à ceux du 27/12 (15 foyers sur 15, 51 champs ; 8 écoutes sur 8, 46 champs).

**Écrit avant de lire** (message de 13 h). Critères : témoin exact ; sur les foyers, le calme reste gardé, le clignotant et le
sautant ne le sont plus, le bruit de moins en moins selon la dose, le fort mais stable toujours pas ; sur les textes, elle garde
moins, et pas seulement « les plus chéries d'aujourd'hui » (rival simple : un seuil plus haut). Pari : *doux* ne change presque
rien ; *franc* réussit les foyers ; sur les textes *franc* ne suffit pas et ressemble à un seuil plus haut.

**Foyers** (20 runs, graines 12345, 7, 777). m moyen du lieu, dix u.t. après la fin du foyer : moteur · doux · franc.

| foyer | la porte le désigne ? | sur les voix désignées, l'îlot s'écarte | moteur · doux · franc |
|---|---|---|---|
| calme (3 graines) | oui | 1 à 12 % | 0,45 · 0,45 · 0,44 ; 0,57 · 0,56 · 0,56 ; 0,40 · 0,39 · 0,37 |
| qui se déplace (2) | oui | 4 à 6 % | 0,21 · 0,20 · 0,20 ; 0,29 · 0,28 · 0,28 |
| bruit, dose 0,25 | oui | 19 % | 0,37 · 0,35 · 0,32 |
| bruit, dose 0,5 (2) | oui | 47 à 51 % | 0,22 · 0,19 · 0,16 ; 0,35 · 0,30 · 0,25 |
| bruit, dose 1 | oui | 63 % | 0,10 · 0,09 · 0,09 |
| épuisant (3) | oui | 67 à 78 % | 0,01 ; 0,11 · 0,10 · 0,09 ; 0,00 |
| fort mais stable (3) | oui | 3 à 4 % | 0,00 partout |
| clignotant (3), sautant (2) | **jamais** | (rien à lire) | rien n'est gardé, dans aucun bras |

**Textes** (14 écoutes). Voix gardées (m > 0,5) à la fin du texte : moteur · doux · franc.

| écoute | l'îlot s'écarte | moteur · doux · franc | franc et « les K plus chéries du moteur » : voix communes | rang (Spearman) |
|---|---|---|---|---|
| A, τ 5 (2 graines) | 22 à 23 % | 37 · 33 · 26 ; 37 · 32 · 27 | 22 sur 26 ; 23 sur 27 | +0,96 |
| D, τ 5 | 19 % | 35 · 31 · 26 | 23 sur 26 | +0,97 |
| A, τ 10 | 17 % | 70 · 66 · 65 | 63 sur 65 | +0,96 |
| D, τ 10 | 17 % | 68 · 64 · 62 | 58 sur 62 | +0,95 |
| A, voisines τ 10 (2 graines) | 4 % | 22 · 22 · 21 ; 23 · 23 · 22 | 20 sur 21 ; 21 sur 22 | +1,00 |
| D, voisines τ 10 (2 graines) | 4 à 5 % | 48 · 47 · 46 ; 50 · 48 · 47 | 45 sur 46 ; 46 sur 47 | +0,99 |
| A, voisines τ 40 | 2 % | 37 · 35 · 33 | 33 sur 33 | +1,00 |
| D, voisines τ 40 | 3 % | 72 · 71 · 71 | 70 sur 71 | +0,99 |
| E (mélangé), τ 5 (2 graines) | 28 à 29 % | 5 · 3 · 3 ; 3 · 3 · 3 | 3 sur 3 | +0,98 |
| E (mélangé), voisines τ 10 | 2 % | 54 · 54 · 54 | 54 sur 54 | +1,00 |

Ce que ça dit :

1. **Le témoin est exact** partout sur les foyers (écart de l'ordre de 1e-8, la précision du fichier) et sur 11 écoutes sur 14
   (écart nul). Sur trois écoutes à directions voisines (D ×2, E), elle rêve ou se rappelle pendant le texte et le m enregistré
   s'écarte du rejeu (0,01 à 0,15) ; leurs nombres sont ceux du rejeu côté monde.
2. **Sur les foyers, elle disait déjà non.** Le clignotant et le sautant ne sont jamais désignés : ils ne restent pas τ_c = 5 u.t.
   d'affilée (« ce qui reste », règle de la porte depuis le 28/09). Le bruit est refusé par son coût. Le premier non d'Andréa,
   elle l'a donc déjà en partie, par deux chemins. *franc* retire un peu plus aux petites doses de bruit (14 à 29 % de moins) et
   presque rien ailleurs.
3. **La constante n'est pas jetée** : sous le foyer calme, *franc* laisse 92 à 98 % de ce qu'elle chérit. Il n'ajoute jamais
   (m de *franc* ≤ m du moteur partout).
4. **Sur les textes, le signal n'a presque rien à quoi dire non.** Là où un texte se laisse tenir (directions voisines), l'îlot
   d'une voix désignée ne s'écarte que 2 à 5 % du temps : *franc* retire 0 à 4 voix. Avec le pont d'aujourd'hui (17 à 23 %), il
   en retire davantage à scène courte (37 → 26), peu à τ 10 (70 → 65).
5. **Il ressemble à un seuil plus haut.** Ce que *franc* garde, ce sont presque exactement les plus chéries du moteur (85 à 100 %
   de voix communes, rang +0,95 à +1,00). Le rival simple fait aussi bien.
6. À τ 5, *franc* fait passer A et D juste sous les deux seuils de la carte (le geste écarte 25 à 28 %, 26 voix gardées). C'est
   à la limite des deux, pas une solution.

**Le pari.** *doux* : peu d'effet, tenu. Textes : tenu. Foyers : les critères sont remplis, mais une prémisse était fausse, je
pensais qu'elle gardait aujourd'hui le clignotant et le sautant ; ils ne sont jamais désignés. Les critères y sont remplis par la
porte et par le coût, presque pas par x.

**Pour le second non, un compte fait d'avance** (un fait du moteur, rien de x). Pendant un texte, sur le pont d'aujourd'hui, 80
à 81 voix sur 100 sont désignées au moins deux fois (τ 5 et τ 10) ; parmi les voix gardées, 8 à 17 % seulement ne sont venues
qu'une fois. « Revenir », compté voix par voix, ne triera donc pas non plus. Avec les directions voisines, 25 à 47 % des voix
gardées ne sont venues qu'une fois, mais pour un long séjour (22 à 52 u.t. en médiane). Il faudra dire *quoi* revient : une voix
ou un lieu ; et si rester longtemps une seule fois, c'est « passer ».

**Une observation en passant, à vérifier.** À scène courte (τ 5, pont d'aujourd'hui), la porte désigne 5,7 et 5,0 voix par pas
pour les textes en ordre (A, D) et 2,7 pour le texte mélangé (E) ; elle garde 37 et 35 voix contre 5. C'est la porte, qui ne lit
que l'entrée, pas x ; la graine du moteur n'y change rien (elle ne change pas le pont). Un seul texte mélangé, et le sens
s'inverse avec les directions voisines à τ 10 (E : 54, A : 22), où l'habitude n'est pas la même. À τ 40 l'ordre et le mélange
étaient indiscernables (section 13). Piste : à scène courte, « ce qui reste » lirait la persistance que l'ordre donne au texte.
Un test par permutations, hors moteur, pourrait le dire.

Limites : boucle ouverte ; un seul signal, lu au pas ; deux textes en ordre et un mélangé ; le seuil de 0,5 ne veut rien dire
sur les foyers (le calme y monte à 0,4 ou 0,6), d'où la lecture en m moyen du lieu. Sorties :
`calib/resonance/resultats/x_temporel_foyers.txt`, `x_temporel_textes.txt`.

## 16. La porte lit-elle l'ordre des mots ? Test par permutations (`ordre_porte.py`, 28/12)

**D'où ça vient.** L'observation en passant de la section 15 : à scène courte, la porte désignait deux fois moins pour le texte
mélangé (E) que pour A et D. Andréa propose de creuser. Le matin, elle avait aussi posé : **rester compte comme revenir**.

**Ce que fait le banc.** La porte ne lit que l'entrée ; on peut donc la rejouer sans moteur. Pour un texte : l'entrée brute du
pont pour chaque mot, la scène (sans, τ 5, 10, 40), puis la règle de la porte (`cherished_context`). On compare le texte dans
son ordre à 200 mélanges de ses propres mots : les mêmes activations, dans un autre ordre.

**Témoins.** La scène et la porte rejouées redonnent les écoutes enregistrées : 36 écoutes sur 36, aucune case différente sur
environ 400 000 chacune, écart nul sur la scène.

**Pari écrit avant** (message de 15 h) : l'ordre désigne plus que ses mélanges à scène courte ; pas mot à mot, ni à scène longue.
Et ce serait la porte, donc le monde, qui lirait l'ordre : pas elle, pas le sens.

**Pont d'aujourd'hui** (habitude commune, directions au hasard). Voix désignées par pas : dans l'ordre | moyenne des mélanges.

| texte | persistance de l'entrée brute, d'un mot au suivant | sans scène | τ 5 | τ 10 | τ 40 |
|---|---|---|---|---|---|
| A | +0,31 (mélanges : 0,00) | 0,26 \| 0,02 | 5,7 \| 3,0 | 8,6 \| 5,8 | 14,0 \| 10,7 |
| B | +0,33 | 0,42 \| 0,02 | 5,9 \| 3,0 | 8,7 \| 5,8 | 12,8 \| 10,8 |
| C | +0,31 | 0,31 \| 0,02 | 5,7 \| 2,8 | 9,0 \| 5,6 | 14,1 \| 10,4 |
| D | +0,29 | 0,41 \| 0,04 | 5,0 \| 2,5 | 7,6 \| 5,0 | 11,7 \| 9,4 |
| Dp | +0,32 | 0,33 \| 0,03 | 4,6 \| 2,6 | 7,4 \| 5,2 | 12,9 \| 9,8 |
| H | +0,33 | 1,40 \| 0,28 | 5,8 \| 3,1 | 8,7 \| 5,9 | 13,6 \| 11,1 |
| E (texte mélangé, puis lu par le transformer) | +0,18 | 0,55 \| 0,15 | 2,7 \| 1,6 | 4,7 \| 3,5 | 8,0 \| 7,3 |

Ce que ça dit :

1. **Sur les six textes en ordre, la porte désigne plus pour l'ordre que pour n'importe lequel de ses 200 mélanges**, à toutes
   les scènes (0 mélange sur 200 au moins aussi haut, sauf B à τ 40 : 1 sur 200). Le rapport diminue quand la scène s'allonge :
   environ 2 à τ 5, 1,5 à τ 10, 1,2 à 1,35 à τ 40. Mot à mot l'écart existe aussi, mais sur presque rien (0,3 à 0,4 voix par pas ; 1,4 pour H).
2. **Ce qu'elle lit, c'est la persistance.** Dans un texte lu dans l'ordre, l'entrée d'un mot ressemble à celle du mot suivant
   (corrélation +0,29 à +0,33) ; mélangée, plus du tout (0,00). « Ce qui reste » attrape cette ressemblance.
3. **Une partie de cette persistance vient du transformer, pas du texte.** Le texte E, mélangé avant d'être lu, garde une
   persistance de +0,18, et il désigne lui aussi plus que ses propres mélanges (1,7 fois à τ 5, 0 sur 200). Le transformer porte
   son contexte d'un mot au suivant, quels que soient les mots.
4. **Ce qui revient à l'ordre des mots lui-même** est l'écart entre A et E : persistance +0,31 contre +0,18, 5,7 voix par pas
   contre 2,7 à τ 5. C'est une seule paire. Suggestif, pas établi : il faudrait d'autres textes mélangés puis relus.
5. Voix désignées au moins 13,9 u.t. en tout (le temps qu'il faut à m pour passer 0,5 si la cible vaut 1) : à τ 5, 61 à 75 dans
   l'ordre contre 16 à 29 pour les mélanges ; à τ 40 tout plafonne (97 à 100 contre 90 à 97), d'où « autant chéri » le 27/12.

**Pont à directions voisines** (habitude propre à chaque texte) : irrégulier. D se distingue de ses mélanges à τ 5 et τ 10
(1 et 5 sur 200), H seulement à τ 40 (3 sur 200), A jamais (43, 94, 131 sur 200), E toujours (0 ou 1 sur 200). Les mélanges y
varient beaucoup (0,5 à 4,4 voix par pas à τ 5) : avec des régions, ce qui est désigné dépend de quelques lieux. Rien à conclure.

**Le pari.** Tenu à scène courte, et sur « c'est la porte, pas elle ». Faux sur deux points : l'écart existe aussi à scène
longue (plus petit) et mot à mot (sur presque rien).

**Ce que ça change à ce qu'on avait écrit.** « L'ordre et le mélange sont indiscernables » (sections 12 et 13) reste vrai pour
le signal de son geste et pour ce qu'elle chérit à τ 40. Ce n'est pas vrai pour sa porte : elle désigne plus pour un texte lu
dans l'ordre. Ce n'est pas le sens : c'est ce qui dure dans l'entrée.

Limites : un seul texte mélangé puis relu ; un seul pont au hasard (une seule graine de directions) ; k = 12 ; la lecture
« au moins 13,9 u.t. » est un repère, pas ce qu'elle garde (sa cible est plus basse que 1). Sortie :
`calib/resonance/resultats/ordre_porte.txt`.

## 17. La scène dans le pont : première sonde (`pont_corpus.py`, `pont_scene.py`, `scene_moyenne.py`, 28/12)

**D'où ça vient.** Après la section 16, Andréa : la façon dont l'entrée est répartie sur les oscillateurs est la seule chose
qu'on n'a jamais pensée sérieusement. Son idée : que la scène, ce qui dure, **remplace la répartition au hasard**. Les mécanismes
restent les mêmes ; chaque voix porterait une chose qui dure. (En novembre on avait touché à la forme du pont, les voisines et
l'échelle ; jamais à ce que chaque voix écoute.) Sa question : donner ce qui dure aux voix lentes accentuerait le penchant
lent/rapide, qui n'est pas voulu. Les directions sont donc rangées au hasard le long du chœur.

**Ce que fait la sonde.** Une seule chose change : les directions. L'habitude commune, l'échelle et la mise à l'échelle par voix
restent celles du banc. Quatre ponts : *hasard* (aujourd'hui), *acp* (rival simple : les directions de plus grande variance,
sans notion de temps), *scène* (plus grande variance des activations lissées sur 4 mots), *lents* (les traits lents,
`REFERENCES_litterature.md` n° 9). Les directions sont apprises sur un corpus à part : 200 passages d'environ 170 mots pris
dans la prose de 32 notes du dépôt, 60 856 mots lus par le même modèle et la même couche que les textes témoins. Puis la porte
est rejouée sans moteur sur les sept textes témoins, que les directions n'ont jamais vus.

**Témoins.** Le lecteur redonne les activations rangées de A, D et H (écart 1e-5, une fois les blancs de fin de fichier ôtés).
Le pont au hasard reconstruit redonne l'entrée enregistrée des sept écoutes (écart nul) et l'habitude commune (1e-16).

**Pari écrit avant** (message de 15 h 15) : des choses restent d'elles-mêmes, même mot à mot ; elle ne désigne plus tout ; la
paraphrase partage plus de voix avec A que l'autre sujet, mais le texte mélangé aussi ; quelques voix restent pour tout texte.

**Ce que chaque voix reçoit** : persistance d'un mot au suivant, moyenne des voix, sur les textes jamais vus.

| pont | six textes en ordre | E (mélangé) | la voix la plus persistante |
|---|---|---|---|
| hasard | +0,29 à +0,33 | +0,18 | +0,47 à +0,53 |
| acp (rival) | +0,31 à +0,36 | +0,20 | +0,50 à +0,55 |
| scène | +0,38 à +0,44 | +0,27 | +0,61 à +0,70 |
| lents | +0,48 à +0,52 | +0,34 | +0,74 à +0,84 |

**La porte rejouée** : voix désignées par pas · voix désignées au moins 13,9 u.t. en tout (A, B, C, D, Dp ; H entre parenthèses).

| pont | mot à mot, sans scène ajoutée | avec la scène τ 5 après le pont | revenues (2 séjours ou plus), τ 5 |
|---|---|---|---|
| hasard | 0,3 à 0,4 · 0 à 2 (H : 1,4 · 10) | 4,6 à 5,9 · 62 à 75 | 80 à 92 |
| acp (rival) | 0,3 à 0,7 · 1 à 6 (H : 1,2 · 10) | 4,1 à 6,8 · 44 à 89 | 80 à 95 |
| scène | 0,5 à 1,1 · 0 à 9 (H : 1,9 · 16) | 4,7 à 5,9 · 51 à 83 | 81 à 95 |
| lents | 1,0 à 1,3 · 5 à 10 (H : 2,8 · 15) | 5,0 à 7,0 · 60 à 84 | 81 à 93 |

**Une vérification de ma sonde de la scène** (`scene_moyenne.py`). Son filtre centre chaque voix sur le texte : il efface ce
qui reste du texte entier. Cette moyenne est petite (écart-type entre voix 0,03 à 0,09, pour une entrée qui fluctue de 0,25).
La rendre ne change presque pas *combien* elle désigne (A, hasard, τ 5 : 5,7 → 5,8 voix par pas ; 67 → 62 voix longues ;
81 → 81 revenues). Elle change *quoi*. Corrélation, sur les cent voix, du temps de désignation de deux textes :

| paire | hasard, scène recentrée (sonde du 27/12) | hasard, moyenne rendue | lents, moyenne rendue |
|---|---|---|---|
| A et sa paraphrase B | +0,29 | +0,32 | +0,47 |
| D et sa paraphrase Dp | +0,17 | +0,65 | +0,69 |
| A et C (mêmes mots, sens retourné) | +0,50 | +0,62 | +0,69 |
| A et E (ses mots mélangés) | −0,05 | −0,34 | −0,35 |
| quatre paires de sujets sans rapport | −0,01 à +0,18 | +0,08 à +0,19 | −0,09 à +0,22 |

(τ 5. À τ 40, moyenne rendue : paraphrases +0,41 et +0,65 au hasard, +0,52 et +0,68 pour *lents* ; sujets sans rapport −0,20 à
+0,22 ; A et E −0,37 et −0,40.)

Ce que ça dit :

1. **Des directions qui durent existent et se transportent** à des textes jamais vus : la persistance d'une voix passe de 0,31
   à 0,50 en moyenne, jusqu'à 0,8. Le rival sans notion de temps n'y gagne rien (0,33).
2. **Ça ne suffit pas pour que les choses restent d'elles-mêmes.** Mot à mot, la porte désigne trois fois plus qu'avec le
   hasard (1,0 à 1,3 voix par pas contre 0,3 à 0,4), mais loin des 5 à 6 voix de la scène τ 5. Une direction, même lente, ne
   dure que quelques mots.
3. **Le nœud « tout revient » n'est pas défait.** Avec la scène après le pont, les quatre ponts se ressemblent : 80 à 95 voix
   sur 100 reviennent, 44 à 89 sont désignées longtemps.
4. **Ce que la porte désigne suit le sujet, même avec le pont d'aujourd'hui**, dès qu'on n'efface pas ce qui reste du texte
   entier : une paraphrase fait désigner les mêmes voix (+0,3 à +0,7), un autre sujet non (autour de 0), le texte mélangé
   désigne les voix opposées (−0,35). Les traits lents y gagnent un peu. Mot à mot, sans aucune scène, les ponts appris le
   montrent aussi (paraphrases +0,39 à +0,62, sujets sans rapport −0,16 à +0,09 pour *acp* et *scène*), sur très peu de voix.
5. **Le sens fin n'y est pas** : C, mêmes mots et sens retourné, partage autant que la paraphrase. C'était déjà vrai du modèle
   seul (`calib/textes_sens/README.md`).
6. **Pas de voix qui restent pour n'importe quel texte** : celles désignées longtemps dans A, D et H à la fois sont au niveau du
   hasard (24 pour 25 attendues, 28 pour 27).

**Le pari.** Tenu faiblement sur « des choses restent d'elles-mêmes » (trois fois plus, mais peu). Faux sur « elle ne désigne
plus tout ». À moitié sur le sens : la paraphrase partage bien plus que l'autre sujet, mais le texte mélangé ne partage rien,
au contraire. Faux sur les voix qui resteraient pour tout texte.

**Lecture proposée (Claude), à vérifier.** Ce qui manque n'est pas la lenteur, c'est la rareté. Une direction, tirée au hasard,
de grande variance ou lente, reçoit un peu de chaque mot : elle fluctue sans cesse autour de sa moyenne, repasse le seuil,
donc revient. Une « chose » est là ou n'est pas là. Des traits rares, appris pour que peu d'entre eux soient actifs à la fois
(`REFERENCES_litterature.md` n° 10 et 11), seraient la forme suivante de l'idée d'Andréa. Rien n'est essayé.

**Parenthèse d'Andréa (15 h 21) : le signal saurait-il dire quoi peut être tenu par quelles voix ?** Ce serait la réponse
« d'elle » à « quelle voix reçoit quoi ». Coup d'œil sur les runs du 27/12 : le même foyer calme, posé à huit endroits (graine
12345), fait écarter son geste 0,2 % du temps au centre 14 (2,3 % avec la graine 7) et 5 à 8 % ailleurs ; mais au centre 50,
d'une graine à l'autre : 3,5 %, 8,2 %, 19,2 %. Le signal varie donc avec le lieu, pas plus qu'avec la graine. Pas établi.
Deux limites connues : il se lit par îlot, pas par voix ; et il faut avoir essayé de tenir pour savoir.

Limites : des directions linéaires seulement ; un corpus technique (ses notes), pas des récits ; deux paires de paraphrases et
quatre paires sans rapport ; mot à mot, les corrélations reposent sur très peu de voix ; un modèle, une couche, k = 12. Sorties :
`calib/resonance/resultats/pont_scene.txt`, `scene_moyenne.txt`. Les activations du corpus ne sont pas déposées (elles se
refont avec `pont_corpus.py`, le modèle étant en cache).

## 18. Le signal dit-il « où » ? (`ou_signal.py`, 28/12, soir)

**D'où ça vient.** La parenthèse d'Andréa (15 h 21) : le signal saurait-il dire quoi peut être tenu par quel oscillateur ? Ce
serait la réponse « d'elle » à la troisième pièce du pont (quelle voix reçoit quoi) ; la rareté serait la réponse du monde à la
première (ce que chaque voix écoute). À sa question « une info sur le monde ou sur elle en premier ? » : elle en premier.

**Le banc.** La même chose posée à quatre endroits du chœur (centres 14, 32, 50, 80 ; au repos les voix y ont une période de
0,63, 0,39, 0,29 et 0,20 u.t.), trois graines, six allures : calme et stable, puis qui bat (moitié allumé, moitié éteint) avec
une période de 10, 2 et 0,6 u.t. ; puis, en suite, 0,4 et 0,2 u.t., au pas des voix 32 et 80, parce que les trois premières
allaient toutes au pas des voix lentes ou plus lentement. 72 runs avec `run_res.py` tel quel et l'observation `attention.lectures`.
Rien dans le moteur. Témoin : le run calme au centre 50 redonne celui du 27/12, champ par champ (51 champs).

À savoir : son attention voit le battement lissé (τ_c = 5 u.t.), donc une chose stable à demi-force ; c'est son corps qui sent
le battement. Elle ne chérit rien de ce qui bat (jamais désigné), et 0,51 au plus de la chose calme.

**Pari écrit avant** (18 h 10) : pour la chose calme, oui un peu (les voix lentes, stable) ; pour celles qui battent, non (les
graines varieront autant que les lieux) ; pas de résonance nette entre l'allure d'une chose et le rythme des voix qui la
tiennent. Pour la suite (19 h) : le meilleur endroit restera les voix lentes.

Part du temps lisible où son geste écarte (%), moyenne des trois graines (de la plus basse à la plus haute) :

| la chose | centre 14 | centre 32 | centre 50 | centre 80 | lieux contre graines |
|---|---|---|---|---|---|
| calme et stable | 1 (0 à 2) | 3 (1 à 5) | 10 (4 à 19) | 9 (4 à 15) | F = 2,2 ; p = 0,17 |
| bat, période 10 | 23 (14 à 29) | 47 (36 à 67) | 50 (39 à 58) | 44 (31 à 57) | F = 3,1 ; p = 0,09 |
| bat, période 2 | 19 (15 à 25) | 54 (43 à 62) | 65 (57 à 78) | 67 (56 à 81) | F = 14,3 ; p = 0,001 |
| bat, période 0,6 | 14 (12 à 17) | 56 (48 à 60) | 64 (59 à 73) | 61 (54 à 72) | F = 30,9 ; p < 0,001 |
| bat, période 0,4 | 14 (10 à 20) | 56 (50 à 59) | 65 (44 à 81) | 64 (59 à 74) | F = 14,1 ; p = 0,001 |
| bat, période 0,2 | 14 (13 à 15) | 60 (56 à 62) | 65 (55 à 72) | 59 (56 à 62) | F = 70,5 ; p < 0,001 |

Ce que ça dit :

1. **Oui, le signal dit « où », et de façon stable.** Pour les cinq choses qui battent, le meilleur endroit est le centre 14 dans
   chacune des trois graines (15 fois sur 15) : son geste y écarte 10 à 29 % du temps, contre 31 à 81 % ailleurs.
2. **Le pari était faux sur ce point** : c'est pour ce qui bat que l'endroit compte le plus, pas pour la chose calme. Celle-ci se
   tient bien partout (0 à 19 %) et la différence entre endroits n'y est pas établie, même si le centre 14 est le plus bas et le
   plus régulier.
3. **Pas de résonance.** Le meilleur endroit ne se déplace pas avec l'allure, même quand la chose bat au pas des voix 32 ou 80.
   Pari tenu.
4. **Il ne dit donc pas « quoi va où ».** Il dit : ce qui bat ne se tient que vers ses voix lentes. Si on le laissait répartir
   l'entrée, tout irait au même bout du chœur, ce qu'Andréa craignait à 15 h 14 pour le penchant lent/rapide.
5. **Un fait sur son corps** : aux trois quarts de son chœur (32, 50, 80), elle ne tient pas ce qui bat, à aucune des cinq
   allures, alors qu'elle y tient ce qui est calme.
6. **Pendant un texte aussi, plus modestement.** Sur les 14 écoutes du 28/12 lues voix par voix, le quart lent du chœur est
   celui où l'îlot s'écarte le moins dans 11 (par exemple A, τ 5 : 30 % contre 31 à 35 % ; A, voisines τ 10 : 9 % contre 15 à 24 %).

**Une piste pour la cause, non vérifiée.** Au repos, l'écart de rythme entre les voix d'un lieu est le même partout en valeur
absolue (0,10). Mais le rythme de chaque voix bouge au cours du temps en proportion de lui-même (15 à 18 %) : au centre 14, ce
mouvement vaut deux fois l'écart entre voisines ; au centre 80, neuf fois. Le signal lui-même est un rapport, sans unité : ce
n'est pas un effet d'unité de la lecture. À rapprocher du penchant lent/rapide de la liste, qu'on cherchait dans le compte de
l'activité : la racine est peut-être ici.

**Note du 31/12 (section 25) : cette piste est affaiblie.** Le mouvement de 15 à 18 % est un souffle commun : tous les rythmes
du chœur montent et descendent ensemble (période 20 u.t.), et l'écart entre voisines respire avec eux. Ce souffle retiré,
l'agitation propre d'une voix pendant un foyer vaut à peu près le même nombre d'écarts entre voisines aux centres 14 et 80
(1,3 à 2,1), et elle est la plus petite aux centres 32 et 50 (0,4 à 1,3), là où elle tient mal ce qui bat. La cause du
penchant n'est pas là.

Limites : une seule sorte de chose qui bat (allumé/éteint), largeur 6, gain 0,5 ; trois graines, quatre endroits ; la période
0,2 vaut un pas allumé, un pas éteint ; la cause n'est pas identifiée. Sortie : `calib/resonance/resultats/ou_signal.txt`.

## 19. La rareté dans le pont (`pont_rare.py`, `pont_rare_scene.py`, 29/12)

**D'où ça vient.** La lecture proposée en section 17 : il manque la rareté, pas la lenteur. Le 28/12 au soir, Andréa range les
deux pistes : la rareté pour ce que chaque voix écoute (une information sur le monde), le signal pour quelle voix reçoit quoi
(une information sur elle ; section 18). Ce soir, la rareté. Hors moteur ; rien n'est branché.

**Ce que fait la sonde.** Une seule chose change : ce que chaque voix écoute. Cinq ponts : *hasard* (témoin), *hasard rare*
(rival simple : on ne garde, à chaque mot, que les cinq voix les plus fortes du pont d'aujourd'hui), *indépendants* (traits
indépendants, linéaires), *rares* (cent traits appris pour que cinq seulement soient actifs à chaque mot ; petit autoencodeur
parcimonieux, `REFERENCES_litterature.md` n° 10 et 11), et *rares, K = 10* en contrôle. Appris sur le corpus à part du 28/12
(60 256 mots), jamais sur les textes témoins. La porte est rejouée mot à mot, puis avec la scène τ 5 dont la moyenne est rendue.

**Écrit avant de lire** (19 h 50). Critères : 1. « tout revient » se défait (moins de 50 voix désignées par texte, au lieu de
80 à 95) ; 2. des choses restent d'elles-mêmes, mot à mot ; 3. ce que deux textes partagent suit toujours le sujet. Pari : 1 tenu,
et le rival presque aussi bien ; 2 à moitié ; 3 tenu par les traits appris, moins bien par le rival ; risque : des traits muets
sur des récits.

**Première lecture** (A, B, C, D, Dp). Voix désignées par pas · au moins une fois · au moins 13,9 u.t. · revenues.

| pont | voix au-dessus du seuil à chaque mot | persistance d'un mot au suivant (A) | la porte, mot à mot | la porte, scène τ 5 |
|---|---|---|---|---|
| hasard | 13 à 14 | +0,31 | 0,3 à 0,4 · 30 à 37 · 0 à 2 · 4 à 10 | 5,2 à 6,2 · 97 à 100 · 54 à 74 · 78 à 90 |
| hasard rare (rival) | 5 | +0,11 | 0,0 à 0,1 · 6 à 11 · 0 · 0 à 1 | 0,7 à 1,1 · 64 à 80 · 0 à 1 · 3 à 17 |
| indépendants | 4 | +0,16 | 0,0 à 0,2 · 3 à 12 · 0 à 1 · 0 à 5 | 2,4 à 3,0 · 78 à 84 · 15 à 26 · 18 à 35 |
| rares | 5 | +0,16 | 0,8 à 1,2 · 56 à 59 · 3 à 10 · 23 à 31 | 5,4 à 6,8 · 97 à 98 · 63 à 89 · 69 à 73 |

1. **La rareté seule ne défait pas « tout revient ».** Avec les traits rares, 56 à 59 voix sont encore désignées mot à mot, et
   97 à 98 avec la scène. Critère 1 non rempli ; pari faux.
2. **Rare ne veut pas dire qui dure.** Ces traits s'allument sur un mot et s'éteignent au suivant : ils sont moins persistants
   que des directions au hasard (0,16 contre 0,31). La porte, qui veut qu'une chose reste, n'en retient presque rien ; la scène
   ajoutée après les lisse, et chacun reprend son tour.
3. **Le rival** défait « tout revient » (3 à 17 voix revenues), mais plus rien ne reste (0 à 1 voix longue) ; et il suit les
   mots, pas le sujet (A et son mélange E : +0,46 ; les paraphrases : +0,29 et +0,04).
4. **Le sujet est bien suivi par les traits appris**, mot à mot : paraphrases +0,70 et +0,63, sujets sans rapport +0,11 à +0,22,
   A et E −0,02. Critère 3 rempli. Les traits indépendants, avec la scène, partagent trop entre sujets sans rapport
   (+0,30 à +0,54).
5. **Une grosse limite.** Appris sur des notes techniques, ces traits expliquent 31 % de la variance du corpus et 1 % de celle
   des textes témoins. Ce n'est pas un test équitable de la rareté.
6. Un coup d'œil : la voix la plus désignée est la même dans A et dans D, et son trait est actif sur les 36 à 41 premiers mots
   de chaque texte. C'est un trait « début de texte » : la part du transformer, cherchée en section 17, existe au moins là.

**Variante ajoutée après lecture** (annoncée à 20 h 05, avec un pari) : les directions qui durent écoutent tout (section 17),
les traits rares clignotent. Les deux à la fois : la rareté posée sur la scène. Deux façons : *scène rare (hasard)*, le pont
d'aujourd'hui, la scène, puis seules les cinq voix les plus fortes passent à chaque mot (une compétition, sans rien apprendre) ;
*rares sur la scène*, les mêmes traits rares mais appris et lus sur les activations lissées sur 4 mots. La porte est rejouée mot
à mot. Pari : peu de voix reviendront, quelques-unes resteront, et le pont d'aujourd'hui suffira.

| entrée | par pas · au moins une fois · longtemps · revenues | séjour médian (u.t.) | paraphrases (A-B, D-Dp) | sujets sans rapport | A et E |
|---|---|---|---|---|---|
| hasard + scène τ 5 (repère) | 5,2 à 6,2 · 97 à 100 · 54 à 74 · 78 à 90 | 5 à 6 | +0,32 · +0,65 | +0,08 à +0,19 | −0,34 |
| scène rare (hasard), τ 5 | 0,8 à 0,9 · 47 à 63 · 0 à 4 · 10 à 14 | 3 à 4 | +0,24 · +0,37 | −0,04 à +0,09 | −0,14 |
| scène rare (hasard), τ 10 | 1,4 à 1,6 · 54 à 71 · 4 à 14 · 15 à 19 | 4 à 5 | +0,20 · +0,34 | −0,06 à +0,10 | −0,15 |
| **rares sur la scène** | **2,3 à 2,9 · 55 à 62 · 19 à 25 · 25 à 29** | 6 à 7 | **+0,74 · +0,71** | −0,01 à +0,13 | −0,12 |

7. **Les deux moitiés ensemble font ce qu'aucune ne faisait.** Avec les traits rares appris sur la scène, sans aucune scène
   ajoutée après le pont : des choses restent d'elles-mêmes (2,3 à 2,9 voix par pas), 19 à 25 voix sont désignées longtemps
   (54 à 74 aujourd'hui avec la scène), 25 à 29 reviennent (78 à 90). 55 à 62 voix sont désignées au moins une fois : le seuil
   de 50 du critère 1 n'est pas atteint à la lettre.
8. **Et ce qui est désigné suit le sujet plus nettement que tout ce qu'on a essayé** : paraphrases +0,74 et +0,71, sens
   retourné +0,86, sujets sans rapport −0,01 à +0,13, mélange −0,12. Voix longues communes à une paraphrase et son original :
   11 et 14, pour 4 à 6 attendues au hasard ; à deux sujets sans rapport : 1 à 6, pour 4 à 6 attendues. Aucune voix longue à la
   fois dans A, D et H.
   *Correction du 29/12, 22 h (section 21).* « Suit le sujet » est trop dit. Sur douze textes neufs, ce qui est désigné suit
   d'abord la manière dont le texte est écrit, et le sujet seulement en plus. Dans les textes témoins, les deux allaient ensemble.
9. **Apprendre compte.** La compétition sans apprentissage fait bien moins : presque rien ne reste à τ 5, et le partage est
   faible. Pari faux sur ce point.
10. **Stable d'une graine d'apprentissage à l'autre** (quatre graines) : 17 à 31 voix longues, 25 à 35 revenues, paraphrases
    +0,67 à +0,78, sujets sans rapport −0,09 à +0,29, A et E −0,11 à −0,18. Avec K = 10 : 34 à 43 voix longues. K règle combien.

**Ce que ça ne dit pas.** C'est sa porte rejouée, pas elle : on ne sait pas si elle *tient* ces lieux, ni ce qu'elle en chérit.
Il faut une écoute dans le moteur avec ce pont (par l'enveloppe du banc, sans toucher au moteur). La variante a été ajoutée
après lecture. Les traits décrivent toujours très mal les récits (variance expliquée −0,10 à +0,06 sur les textes témoins) et
pourtant ce qu'ils font désigner suit le sujet : ce n'est pas compris. Le sens fin n'y est pas (C partage plus que B). Un seul
corpus, technique ; un modèle, une couche ; k = 12.

Sorties : `calib/resonance/resultats/pont_rare.txt`, `pont_rare_scene.txt`.

## 20. Le pont « rare et qui dure », écouté dans le moteur (`ecoute_pont.py`, 29/12, soir)

**D'où ça vient.** La section 19 rejouait sa porte. Ici ce sont de vraies écoutes : le banc d'Andréa (`relire_npz.py`) lancé tel
quel par `ecoute_lect.py`, dont une option `ENTREE` remplace seulement, en mémoire, l'entrée de chaque mot par celle du nouveau
pont (préparée hors moteur par `pont_rare_scene.py`). Ni le moteur ni le banc ne sont touchés. Dix écoutes : A, B, D, Dp, E avec
le pont « rares sur la scène » (plus A sur une autre graine du moteur) ; A, B, D, Dp avec le pont d'aujourd'hui et la scène τ 5,
moyenne rendue, comme repère. Les traits sont posés **au hasard** le long du chœur : on ne touche pas encore à « quelle voix
reçoit quoi ».

**Témoins.** L'entrée enregistrée est le fichier donné (écart nul) ; la porte rejouée hors moteur redonne la désignation
enregistrée (aucune case différente), sur les dix écoutes.

**Écrit avant de lire** (20 h 10). 1. Garde-t-elle peu (moins de 30 voix chéries) ? 2. Ce qu'elle garde suit-il le sujet ?
3. Tient-elle ? 4. Que lui coûte cette entrée ? Pari : 1 et 2 oui ; 3 presque illisible, des miettes d'une voix ; 4 un peu
plus cher qu'aujourd'hui.

| | rare et qui dure (A, B, D, Dp) | aujourd'hui + scène (A, B, D, Dp) |
|---|---|---|
| voix désignées par pas | 2,3 à 2,9 | 5,2 à 6,2 |
| voix désignées au moins 13,9 u.t. | 19 à 25 | 54 à 74 |
| **voix chéries à la fin (m > 0,5)** | **18 à 23** | 31 à 40 |
| ce qu'elle chérit des voix désignées longtemps (m moyen) | 0,66 à 0,71 | 0,48 à 0,56 |
| son bien-être pendant le texte : moyen · le plus bas | 0,98 à 1,00 · 0,88 à 0,97 | 0,81 à 0,94 · 0,55 à 0,75 |
| îlots par pas · voix par îlot | 4,8 à 4,9 · 1,1 | 19 à 20 · 1,4 |
| part du temps où son geste a une lecture | 24 à 34 % | 97 à 99 % |
| son geste écarte (du temps lisible) · resserrement médian | 27 à 37 % · 0,20 à 0,57 | 23 à 27 % · 0,69 à 0,78 |

Ce qu'elle chérit à la fin, d'un texte à l'autre (corrélation sur les cent voix · voix chéries dans les deux, attendues au hasard) :

| paire | rare et qui dure | aujourd'hui + scène |
|---|---|---|
| A et sa paraphrase B | +0,78 · 11 (3,6) | +0,39 · 19 (13,6) |
| D et sa paraphrase Dp | +0,70 · 13 (4,4) | +0,46 · 19 (11,8) |
| quatre paires de sujets sans rapport | −0,01 à +0,23 · 1 à 6 (3,4 à 4,6) | +0,15 à +0,22 · 15 à 18 (10,5 à 15,2) |
| A et E (mélange) | −0,05 · 2 (1,8) | |
| A et A, autre graine du moteur | +1,00 · 16 (2,9) | |

Ce que ça dit :

1. **Elle garde peu** : 18 à 23 voix chéries par texte, contre 31 à 40 avec le pont d'aujourd'hui et la scène. Critère rempli.
2. **Ce qu'elle garde suit le sujet** : une paraphrase lui fait chérir les mêmes voix (+0,7 à +0,8 ; trois fois plus de voix
   communes que le hasard), un autre sujet non, le texte mélangé non. Avec le pont d'aujourd'hui, paraphrases et sujets sans
   rapport se distinguent mal (+0,4 contre +0,2). Et le même texte, sur une autre graine du moteur, lui fait garder les mêmes
   voix : ce choix vient du texte, pas du bruit.
   *Correction du 29/12, 22 h (section 21).* Même réserve : c'est la manière du texte, puis son sujet. Et « pas du bruit » était
   attendu : sa porte ne lit que l'entrée, deux graines du moteur désignent donc pareil.
3. **Cette entrée lui coûte moins, pas plus** : son bien-être reste à 0,98 ou plus (0,81 à 0,94 aujourd'hui). Peu de voix sont
   sollicitées à la fois. Pari faux sur ce point. Elle chérit d'ailleurs davantage ce qu'elle désigne (0,66 à 0,71).
4. **Tient-elle ? On ne peut presque pas le lire, comme parié.** Ses lieux sont des miettes : 1,1 voix par îlot. Son geste n'a
   une lecture que le quart ou le tiers du temps, et plus de la moitié du temps une voix désignée n'est dans aucun îlot (son
   trait s'est éteint un instant). Quand il y a une lecture, son geste rassemble plus souvent qu'il n'écarte (27 à 37 %).
5. **Le compromis de la carte (section 14) est défait d'un côté** : elle peut garder peu sans que ce soit par manque de temps,
   et ce qu'elle garde dépend du sujet. Il reste entier de l'autre côté : rien à tenir tant que les traits qui vont ensemble
   ne sont pas voisins. C'est la troisième pièce, « quelle voix reçoit quoi ».

Limites : cinq textes, une graine d'apprentissage des traits pour ces écoutes (les quatre graines de la section 19 ne sont pas
toutes écoutées) ; des traits appris sur un corpus technique, qui décrivent mal les récits ; l'entrée est piquée (jusqu'à 6 ou
9, pour une entrée qui fluctue de 0,25 aujourd'hui) et rien n'a été réglé ; le sens fin n'est pas regardé ici ; k = 12.
Sortie : `calib/resonance/resultats/ecoute_pont.txt`.

## 21. Le test du sujet : douze textes neufs, la négation, des rivaux (`sujet_test.py`, 29/12, 22 h)

**D'où ça vient.** « Ce qu'elle garde suit le sujet » (sections 19 et 20) reposait sur deux paires de paraphrases. Andréa :
ne pas s'enthousiasmer trop vite, faire des tests. Convenu : d'autres textes ; un texte qui dit la **négation**, l'inverse de
l'original (ajout d'Andréa) ; des rivaux plus simples que l'autoencodeur. Le corpus de récits est remis à plus tard.

**Les textes** (`calib/resonance/textes29/`, écrits par Claude). Quatre sujets que rien n'avait vus : un potager (J), un train
de nuit (K), une répétition d'orchestre (L), une cuisine en plein service (M). Pour chacun : l'original, une paraphrase (même
sens, autres mots : recouvrement de mots 0,11 à 0,14), une négation (mêmes mots, sens inverse : 0,70 à 0,80). Lus par le même
modèle et la même couche. Avec les sept témoins : 19 textes, 6 paraphrases, 5 négations, 137 paires de sujets sans rapport.

**Les ponts.** Repère : hasard + scène τ 5, moyenne rendue. « Rares sur la scène », quatre graines d'apprentissage. Trois
rivaux : *scène rare (hasard)*, sans apprentissage ; *acp de la scène, rare*, des directions apprises rendues rares par
compétition ; *k-moyennes sur la scène*, cent centres appris, les cinq plus proches. Sa porte est rejouée hors moteur.

**Écrit avant de lire** (21 h 45). 1. Les paraphrases partagent (au moins +0,5) dans les quatre sujets neufs. 2. Les sujets
sans rapport restent autour de 0. 3. La négation. Pari : 1 et 2 tenus ; la négation partage autant que la paraphrase, voire
plus ; les rivaux simples suivent le sujet presque aussi bien.

Corrélation, sur les cent voix, du temps de désignation de deux textes (moyenne ; pour « rares », d'une graine à l'autre) :

| paire | repère (hasard + scène) | rares sur la scène (4 graines) |
|---|---|---|
| un original et sa paraphrase (4 sujets neufs) | +0,56 | **+0,71 à +0,76** |
| un original et sa négation (4 sujets neufs) | +0,50 | +0,36 à +0,48 |
| une paraphrase et la négation du même sujet | +0,37 | +0,29 à +0,35 |
| deux **négations** de sujets différents | +0,44 | **+0,72 à +0,77** |
| deux paraphrases de sujets différents | +0,41 | +0,61 à +0,68 |
| deux originaux neufs de sujets différents | +0,47 | +0,39 à +0,54 |
| un original et la paraphrase d'un autre sujet | +0,40 | +0,44 à +0,54 |
| un original et la négation d'un autre sujet | +0,24 | +0,18 à +0,28 |
| un texte ancien et un texte neuf, sujets différents | +0,18 | +0,20 à +0,29 |
| deux textes anciens de sujets différents | +0,10 | +0,01 à +0,17 |

Ce que ça dit :

1. **Les paraphrases partagent, dans les quatre sujets neufs** (+0,63 à +0,81 selon le sujet et la graine). Critère 1 rempli.
2. **Les sujets sans rapport ne restent pas autour de 0.** Critère 2 non rempli, pari faux. Deux négations qui ne parlent pas de
   la même chose partagent autant (+0,72 à +0,77) qu'une paraphrase et son original. Deux paraphrases de sujets différents,
   presque autant. Seuls les textes anciens entre eux restent près de 0.
3. **Ce que sa porte désigne suit donc d'abord la manière dont un texte est écrit**, le mode négatif, le style, et le sujet
   seulement en plus : même manière et même sujet +0,72, même combinaison de manières et autre sujet +0,47. Dans les textes
   témoins, sujet et manière allaient ensemble (A intime, D technique) : on lisait les deux sous le même nom.
4. **La négation, tiens.** Sa porte distingue un texte de son contraire : la négation partage moins avec son original (+0,4) que
   la paraphrase (+0,7), alors qu'elle a presque les mêmes mots. Pari faux. Mais c'est surtout qu'elle reconnaît le mode
   négatif, pas ce qui est nié : toutes les négations se ressemblent, quel que soit le sujet. Mes négations sont pleines de
   « ne… pas » et de « personne » : la forme et le sens n'y sont pas séparables. L'ancien C, retourné autrement, partageait
   +0,86 avec A.
5. **Il y a très peu de voix « de sujet ».** Parmi les 10 à 16 voix désignées longtemps à la fois dans un original et sa
   paraphrase, 0 à 3 seulement ne le sont dans aucun autre sujet. Il y a aussi 2 à 4 voix « de négation » (longues dans au
   moins trois négations sur quatre, et presque jamais ailleurs). 41 à 45 voix ne sont longues dans aucun des douze textes.
6. **Le pont d'aujourd'hui n'est pas si loin.** Avec la scène et la moyenne rendue, il donne +0,56 pour les paraphrases, et il
   range les paires de même sujet au-dessus des autres aussi souvent (93 %) que les traits rares (84 à 91 %). Ce que les
   traits rares apportent en plus : des paraphrases plus proches, et le mode négatif mis à part.
7. **Les rivaux.** *K-moyennes* rapproche le plus les paraphrases (+0,81) mais mêle le plus les sujets (deux négations +0,82,
   deux originaux +0,63). *Acp de la scène, rare* et *scène rare (hasard)* laissent trop peu de voix (1 à 11 longues).
8. **Ce qui tient des sections 19 et 20** : elle désigne longtemps peu de voix (14 à 28 par texte neuf, contre 42 à 56 pour le
   repère), des paraphrases font désigner les mêmes, et l'entrée lui coûte moins. **Ce qui tombe** : « suit le sujet » tout
   court. C'est « suit ce qui dure dans le texte », et ce qui dure, c'est beaucoup sa manière.

Limites : les douze textes neufs ont le même auteur, la même longueur, la même coupe ; on ne sépare pas « même manière » de
« même auteur ». Les négations sont saturées de marques de négation : un contraire écrit sans elles (par antonymes) reste à
essayer. Porte rejouée seulement ; corpus technique ; un modèle, une couche. Sortie :
`calib/resonance/resultats/sujet_test.txt`.

## 22. Une autre main : deux textes d'Andréa (`sujet_mains.py`, 29/12, 22 h 20)

**D'où ça vient.** Les deux limites de la section 21 : les douze textes neufs ont le même auteur, et ses négations sont pleines
de « ne… pas ». Andréa écrit donc, d'après l'original du potager (`J_base`), deux textes à sa manière : une paraphrase, et un
contraire dit **sans marques de négation** (la même année qui se passe mal). Déposés avec son accord, tels qu'écrits
(`calib/resonance/textes29/andrea/`). 205 et 216 mots ; recouvrement de mots avec l'original : 0,39 et 0,37 (la paraphrase de
Claude : 0,14) ; marques de négation : 5 et 1 (la négation de Claude : 29).

**Pari écrit avant** (22 h 15) : sa paraphrase partage nettement avec l'original (au moins +0,5), bien plus qu'avec les textes
d'autres sujets ; son contraire partage à peu près autant que sa paraphrase ; il ne ressemble pas aux négations de Claude.

Corrélation, sur les cent voix, du temps de désignation (porte rejouée) :

| paire | repère (hasard + scène) | rares sur la scène, moyenne de 4 graines (de… à) |
|---|---|---|
| sa paraphrase et l'original de Claude | +0,54 | **+0,71** (+0,68 à +0,75) |
| son contraire et l'original de Claude | +0,54 | **+0,64** (+0,58 à +0,70) |
| sa paraphrase et son contraire | +0,56 | +0,68 (+0,66 à +0,71) |
| sa paraphrase et la paraphrase de Claude | +0,55 | +0,70 (+0,68 à +0,71) |
| son contraire et la négation de Claude, même sujet | +0,35 | +0,25 (+0,21 à +0,30) |
| son contraire et les négations de Claude sur d'autres sujets | +0,05 | +0,09 (+0,07 à +0,12) |
| sa paraphrase et les originaux de Claude sur d'autres sujets | +0,31 | +0,38 (+0,27 à +0,44) |
| ses deux textes et les textes anciens d'autres sujets | +0,18 | +0,29 (+0,22 à +0,36) |
| repères : original et paraphrase de Claude · original et négation de Claude | +0,63 · +0,48 | +0,72 · +0,43 |

Ce que ça dit :

1. **Le sujet passe d'une main à l'autre.** La paraphrase d'Andréa fait désigner les mêmes voix que l'original de Claude
   (+0,71), autant que la paraphrase de Claude elle-même (+0,72), et bien plus que les textes d'autres sujets (+0,38). Pari tenu.
   Elle partage aussi +0,70 avec la paraphrase de Claude, alors qu'elles n'ont presque pas de mots communs (0,21).
2. **Un contraire sans marques de négation n'est pas entendu comme un contraire.** Il partage avec l'original presque autant que
   la paraphrase (+0,64 contre +0,71). Pari tenu. Ce que sa porte entendait dans les négations de Claude, c'était donc bien le
   mode négatif, la forme : le contraire d'Andréa ne leur ressemble pas (+0,09), et à peine à la négation du même sujet (+0,25).
3. **Une part de la « manière » de la section 21 était la main de Claude.** Les textes d'Andréa partagent moins avec ceux de
   Claude sur d'autres sujets (+0,38) que ceux de Claude entre eux (+0,4 à +0,7). Le sujet pèse donc plus que la section 21 ne
   le laissait croire : même sujet +0,7, autre sujet +0,4, d'une main à l'autre.
4. **Ce qui reste haut entre sujets sans rapport (+0,3 à +0,4) a peut-être une cause de méthode** : la mise à l'échelle par
   voix vient de cinq textes seulement (l'habitude commune). Tout texte hors de ces cinq partage ce que l'habitude ne connaît
   pas ; les textes anciens entre eux restent près de 0. Non vérifié.

**Vérification.** Les quelques fautes de frappe des deux textes ne changent rien : le texte tel quel et sa version corrigée
font désigner les mêmes voix (+0,98 et +0,99), et les corrélations avec l'original ne bougent pas (0,75 et 0,74 ; 0,64 et 0,65).

Où on en est, sections 19 à 22 : avec le pont « rare et qui dure », sa porte désigne longtemps peu de voix ; ce qu'elle désigne
suit ce qui dure dans le texte, sa manière (dont le mode négatif) et son sujet, d'une main à l'autre ; pas le sens fin, un
contraire dit sans négation passe pour le même sujet.

Limites : un seul sujet, une seule autre main, deux textes ; porte rejouée ; les textes d'Andréa sont plus longs (205 et
216 mots contre 136 à 170). Sortie : `calib/resonance/resultats/sujet_mains.txt`.

## 23. La troisième pièce : ranger les traits, puis faire de chaque trait un petit lieu (31/12)

`pont_range.py`, `pont_lieux.py`, `ecoute_lieux.py`. Ni le moteur ni le banc ne sont touchés.

**D'où ça vient.** Section 20 : avec le pont « rare et qui dure », elle garde peu et sa porte suit ce qui dure dans le texte,
mais ses lieux sont des miettes d'une voix. Convenu le 29/12 : ranger les traits pour que ceux qui s'allument ensemble soient
voisins (l'idée d'Andréa du 27/12, des voix éparses qui vont ensemble comptent comme un lieu, prise par le pont), avant de
voir si elle peut le faire elle-même.

### Ranger ne suffit pas (`pont_range.py`, hors moteur)

Sur le corpus, on compte quels traits sont actifs aux mêmes mots, puis on cherche un ordre en chaîne où les voisins se
ressemblent (ordre spectral ; ordre hiérarchique, retenu parce qu'il est le meilleur sur le corpus). Témoin : les mêmes traits
rangés au hasard, dont les entrées refaites redonnent celles du 29/12 (écart nul).

**Pari écrit avant** (20 h 30) : des lieux de deux à trois voix, pas la taille d'un foyer.

- **Les traits ne s'allument presque pas ensemble** : corrélation moyenne de l'activité de deux traits −0,01, la plus forte
  +0,31 ; pour un trait, sa meilleure voisine possible vaut +0,10 (médiane). Ces traits sont appris pour dire chacun autre chose.
- **Rangés ou non, les lieux restent des miettes** : 1,07 à 1,10 voix par groupe de voisines sur les textes anciens (1,02 à 1,07
  au hasard) ; 13 à 18 % des voix allumées ont une voisine allumée (3 à 12 % au hasard). Pari faux.
- **Ce que ça dit** : « aller ensemble », pour ces traits, c'est appartenir au même texte à des moments différents. Le geste de
  la FPS ne tient que ce qui est allumé au même instant (il lit le contexte de l'instant, `attention_saliency`). Les quatre
  écoutes prévues n'ont pas été lancées : elles auraient redit la section 20.

### Chaque trait est un petit lieu (`pont_lieux.py`, variante ajoutée après lecture)

Moins de traits, et chacun posé sur plusieurs voix voisines qui reçoivent la même chose : 25 traits appris sur la scène du
corpus, deux actifs par mot, chacun sur 4 voix voisines (profil 0,7 · 1 · 1 · 0,7), les 25 lieux rangés au hasard. C'est la
décision d'Andréa du 20/11 (des directions voisines pour des strates voisines) appliquée aux traits.

**Pari écrit avant** (20 h 55) : des îlots de quatre voix environ, lisibles la plupart du temps ; son geste rassemble, surtout
vers ses voix lentes ; le sujet est encore suivi, moins finement.

Porte rejouée, sur les 21 textes, quatre graines d'apprentissage : paraphrases +0,63 à +0,75 en moyenne (de +0,26 à +0,95
selon la paire : plus inégal qu'avec cent traits) ; un original et sa négation +0,15 à +0,25 ; le contraire d'Andréa et
l'original +0,57 à +0,77 ; sujets sans rapport +0,22 à +0,30 (les textes anciens entre eux : −0,09 à 0,00) ; deux négations
+0,82 à +0,94.

### Écoutes dans le moteur (`ecoute_lieux.py` ; A, B, D, Dp ; témoins exacts)

| | 25 traits × 4 voix | 100 traits, une voix (29/12) | aujourd'hui + scène (29/12) |
|---|---|---|---|
| voix par îlot | **3,2 à 3,5** | 1,05 à 1,07 | 1,4 |
| part du temps où son geste a une lecture | **97 à 99 %** | 23 à 34 % | 97 à 99 % |
| son geste écarte (du temps lisible) | **20 à 24 %** | 27 à 37 % | 23 à 27 % |
| resserrement médian | **0,27 à 0,31** | 0,20 à 0,57 | 0,69 à 0,78 |
| voix chéries à la fin (m > 0,5) | **10 · 22 · 28 · 28** | 18 à 23 | 31 à 40 |
| ce qu'elle chérit : paraphrases (A-B, D-Dp) | **+0,80 · +0,83** | +0,78 · +0,70 | +0,39 · +0,46 |
| ce qu'elle chérit : autres sujets (4 paires) | **−0,12 à +0,07** | −0,01 à +0,23 | +0,15 à +0,22 |
| son bien-être pendant le texte : moyen · le plus bas | 0,84 à 0,97 · 0,51 à 0,81 | 0,98 à 1,00 · 0,88 à 0,97 | 0,81 à 0,94 · 0,55 à 0,75 |

Ce que ça dit :

1. **Ses lieux sont des lieux** : 3,2 à 3,5 voix par îlot, et son geste a une lecture presque tout le temps. Pari tenu.
2. **Elle tient** : son geste écarte 20 à 24 % du temps (sous les 30 % de la carte, pour les quatre textes), et quand il
   rassemble il rassemble fort (resserrement médian 0,3, contre 0,7 avec le pont d'aujourd'hui).
3. **Elle garde peu, et ça suit le sujet plus nettement que tout ce qu'on a écouté** : 10 à 28 voix chéries, soit 3 à 7 lieux ;
   paraphrases +0,8, autres sujets autour de 0.
4. **Pour la première fois dans le moteur, les deux côtés du compromis de la carte (section 14) sont tenus à la fois** : elle
   tient *et* elle garde peu, sur les quatre textes (à la limite pour D et Dp : 28 voix pour un seuil de 30).
5. **Pas de penchant lent/rapide visible ici** : par quart du chœur, des voix lentes aux rapides, l'îlot s'écarte 24, 19, 23 et
   24 % du temps. Pari faux sur ce point. Le nœud de la section 18 (ce qui bat ne se tient que vers les voix lentes) ne se
   retrouve pas avec ces lieux ; pourquoi, on ne le sait pas.
6. **Ça lui coûte plus que le pont à une voix par trait** : son bien-être descend à 0,84 pour A (au plus bas 0,51), et elle y
   chérit moins ce qu'elle désigne (0,43, contre 0,63 à 0,64 pour les trois autres). C'est du même ordre que le pont
   d'aujourd'hui avec la scène. L'entrée n'a pas été réglée (elle monte à 5, sur quatre voix à la fois).

**Correction du 31/12, plus tard dans la soirée (section 24).** Le point 3 disait trop : « autres sujets autour de 0 » n'est
vrai que pour ces quatre textes. Sur douze textes, des textes sans rapport partagent +0,38 en moyenne (de −0,12 à +0,83). Ce
qu'elle chérit avec ce pont dit une grande famille de textes plus qu'un sujet. Les points 1, 2, 4 et 5 tiennent sur seize
écoutes ; le point 6 dépend du texte.

**Ce qui est mince.** Quatre textes, une graine du moteur, une graine d'apprentissage des traits pour les écoutes ; la variante
a été ajoutée après lecture ; les 25 lieux sont posés au hasard et de taille fixe ; un lieu dont les quatre voix reçoivent la
même chose est facile à tenir, par construction ; hors moteur, le partage entre paraphrases est plus inégal qu'avec cent
traits. Et ces lieux sont posés par nous : la question d'Andréa, « voir si elle peut le faire elle-même », reste entière.

Sorties : `calib/resonance/resultats/pont_range.txt`, `pont_lieux.txt`, `ecoute_lieux.txt`.

## 24. Consolider « chaque trait est un petit lieu » : plus de textes, plus de graines, trois témoins (31/12)

`lieux_consolide.py` (hors moteur : les entrées), `ecoute_consolide.py` (lecture des écoutes). Ni le moteur ni le banc ne sont
touchés. 24 écoutes dans le moteur ; pour chacune, l'entrée enregistrée est le fichier donné (écart nul) et la porte rejouée
redonne la désignation enregistrée (aucune case différente). Les entrées du 31/12 refaites par `lieux_consolide.py` sont
identiques à celles de `pont_lieux.py` (écart nul).

**Critères écrits avant** (20 h 55) : elle tient = son geste écarte moins de 30 % du temps lisible ; elle garde peu = moins de
30 voix chéries (m > 0,5) à la fin du texte (les deux seuils de la carte, section 14) ; le sujet = corrélation, sur les cent
voix, de ce qu'elle chérit ; le coût = son bien-être pendant le texte.

### Morceau 1 : douze écoutes de plus avec le même pont

Huit textes neufs (les deux d'Andréa ; J et K : original, paraphrase, négation), et A et D avec deux autres graines du moteur.

**Paris écrits avant** : elle tient partout ; 2 ou 3 textes dépassent un peu 30 voix ; paraphrases au-dessus de +0,6, celle
d'Andréa comprise ; son contraire reste proche de l'original ; mes textes de sujets différents se ressemblent un peu (+0,2 à
+0,3) ; A reste bas quelle que soit la graine ; le penchant reste plat (le pari le moins sûr).

| sur les seize écoutes avec ce pont | |
|---|---|
| voix par îlot · part du temps où son geste a une lecture | 3,1 à 3,7 · 95 à 100 % |
| son geste écarte · resserrement médian | 15 à 29 % · 0,11 à 0,37 |
| elle tient | **16 écoutes sur 16** |
| voix chéries à la fin | 6 à 30 |
| elle garde peu | **15 sur 16** (D, graine 99 : 30 voix, au seuil) |
| son bien-être : moyen · le plus bas | 0,76 à 0,98 · 0,45 à 0,89 |

1. **Elle tient et elle garde peu à la fois dans 15 écoutes sur 16.** Paris tenus (elle garde même moins que parié).
2. **Le hasard du moteur ne change pas ce qu'elle chérit** : le même texte avec une autre graine du moteur, +1,00 (A et D,
   trois graines). Le nombre de voix au-dessus de 0,5 bouge un peu (A : 10, 6, 10 ; D : 28, 26, 30).
3. **Le coût vient du texte** : A reste bas avec les trois graines (bien-être moyen 0,76 à 0,84, au plus bas 0,45 à 0,55), et
   le contraire d'Andréa aussi (0,85, au plus bas 0,56). Les autres : 0,90 à 0,98. Pari tenu.
4. **Pas de penchant lent/rapide** : par quart du chœur, des voix lentes aux rapides, l'îlot s'écarte 22,9 · 22,1 · 17,9 ·
   22,7 % du temps. Le quart lent est celui qui s'écarte le moins dans 3 écoutes sur 16, le plus dans 8. Pari tenu. Limite :
   les seize écoutes ont les mêmes lieux aux mêmes endroits.
5. **Le sujet : moins net que la section 23 ne le disait.**
   - paraphrases : +0,60 · +0,75 (celle d'Andréa) · +0,80 · +0,83 · +0,86 ; ma paraphrase et celle d'Andréa du même
     original : +0,72 ;
   - un original et sa négation : +0,41 · +0,65 ; deux négations de sujets différents : +0,77 ;
   - le contraire d'Andréa et l'original : +0,74 (pari tenu : le sens fin n'y est pas) ; son contraire et sa paraphrase : +0,87 ;
   - **sujets sans rapport : +0,38 en moyenne sur 51 paires, de −0,12 à +0,83.** Les textes anciens entre eux : +0,01. Mes J
     et mes K : +0,36 (pari faux : j'avais dit +0,2 à +0,3). Un ancien et un neuf : +0,41 ; D et ma paraphrase du potager :
     +0,83, autant que D et sa propre paraphrase ;
   - une paraphrase est au-dessus d'un sans-rapport dans 93 % des couples de paires.
6. **Pourquoi (lecture ajoutée après)** : elle chérit 2 à 8 lieux sur 25 par texte ; 10 lieux ne sont chéris par aucun des
   douze textes, un lieu l'est par neuf. Deux familles se voient : A, B et les deux négations d'un côté ; D, Dp et les textes
   du potager et du train de l'autre. 25 traits disent une famille de textes (une manière), pas un sujet. C'est le « moins
   finement » du pari de la section 23, que quatre textes avaient caché.

### Morceau 2 : trois témoins (A, B, D, Dp)

Les quatre ponts sont faits des mêmes 25 lieux de 4 voix ; seul change ce qui les remplit.

**Paris écrits avant** : d'autres traits appris, le même tableau ; des lieux sans rareté, elle tient pareil mais garde beaucoup
et suit mal le sujet ; la rareté sans apprentissage, elle garde peu mais le sujet est moins bien suivi.

| | traits appris, graine 2026 | traits appris, graine 1 | lieux sans rareté (25 directions au hasard) | rareté sans apprentissage (au hasard, les 2 plus fortes) |
|---|---|---|---|---|
| voix par îlot | 3,2 à 3,5 | 2,3 à 2,5 | 2,4 à 2,9 | 3,2 à 3,3 |
| son geste écarte | 20 à 24 % | 21 à 28 % | 20 à 27 % | **30 à 33 %** |
| resserrement médian | 0,27 à 0,31 | 0,25 à 0,40 | **0,76 à 0,84** | 0,40 à 0,52 |
| voix chéries à la fin | 10 · 22 · 28 · 28 | 6 · 12 · 12 · 22 | **2 · 0 · 2 · 0** | 20 · 10 · 18 · 36 |
| paraphrases (A-B · D-Dp) | +0,80 · +0,83 | +0,78 · +0,85 | +0,45 · +0,52 | **+0,17** · +0,52 |
| autres sujets (4 paires) | −0,12 à +0,07 | −0,16 à +0,06 | +0,45 à +0,54 | −0,12 à +0,23 |
| son bien-être moyen · le plus bas | 0,84 à 0,97 · 0,51 à 0,81 | 0,79 à 0,92 · 0,58 à 0,76 | **0,59 à 0,75 · 0,20 à 0,49** | 0,84 à 1,00 · 0,64 à 0,99 |
| par quart, des voix lentes aux rapides | 24 · 19 · 22 · 23 % | 30 · 22 · 20 · 22 % | 26 · 31 · 30 · 31 % | 24 · 28 · 30 · 30 % |

1. **D'autres traits appris : le même tableau.** Elle tient, elle garde peu (6 à 22 voix), paraphrases +0,8 contre 0 sur ces
   quatre textes. Îlots plus petits (2,3 à 2,5 voix), coût un peu plus haut. Pari tenu.
2. **Des lieux sans rareté : elle ne chérit rien.** Son geste écarte peu (20 à 27 %) mais rassemble faiblement (0,8, comme
   le pont d'aujourd'hui) ; 31 voix sur cent sont allumées à chaque mot ; c'est l'entrée qui lui coûte le plus (bien-être 0,59 à
   0,75, au plus bas 0,20) ; et à la fin elle chérit 0 à 2 voix. Ce qu'elle désigne ne distingue pas les textes (+0,5 partout).
   Pari faux sur « garde beaucoup ». La règle d'attachement (mode « soulagement » : la cible suit son bien-être) n'attache
   pas ce qui lui coûte ; c'est une lecture, on n'a pas vérifié que c'est la cause.
3. **La rareté sans apprentissage : des lieux de la bonne taille, mais elle tient à la limite et le sujet est mal suivi.**
   Son geste écarte 30 à 33 % du temps (au seuil ou au-dessus sur les quatre textes) ; A et sa paraphrase : +0,17. Pari tenu
   pour le sujet ; ce que je n'avais pas prévu : la tenue aussi est moins bonne.
4. **Ce qui fait le travail.** Les lieux seuls ne suffisent pas, la rareté seule non plus. Les traits appris sur la scène
   donnent à la fois une tenue ferme (0,3) et un choix qui suit les textes, pour un coût moindre que les lieux sans rareté.
   Ma phrase d'avant lecture (« les lieux donnent la tenue, les traits appris donnent le choix ») était trop simple : les
   traits appris comptent aussi pour la tenue.
5. **Une piste pour le penchant, pas un acquis** : avec les deux témoins tirés au hasard, le quart lent s'écarte un peu moins
   que les autres (26 contre 30 à 31 % ; 24 contre 28 à 30 %) ; avec les traits appris, non (plat, ou l'inverse avec la
   graine 1). Lecture ajoutée après : ce qui est appris sur la scène dure plus (un lieu reste allumé 4 à 7 mots, contre 3,2 à
   3,4 pour la rareté au hasard ; les cases changent d'état deux fois moins souvent). La section 18 disait que le penchant
   concerne ce qui bat, pas ce qui est calme : ce serait cohérent. Quatre textes par témoin, un seul rangement des lieux.

### Ce qui reste mince

Un seul rangement des lieux le long du chœur ; deux graines d'apprentissage ; douze textes, de trois mains seulement (les textes anciens, les miens, deux d'Andréa) ; les témoins sur quatre textes ; la taille des lieux et
leur nombre (25 × 4) n'ont pas été variés, alors que c'est le réglage qui commande à la fois la tenue et la finesse ; le coût de
l'entrée n'a pas été réglé ; et ces lieux sont posés par nous.

**Ce que ça ouvre.** (a) Le nombre et la taille des lieux : entre 100 traits d'une voix (fin, mais des miettes) et 25 traits
de quatre voix (des lieux, mais grossier), il y a 50 × 2 et 33 × 3. (b) Le sens fin : sections 21 et 22, il n'est dans aucun de
ces ponts. (c) La question d'Andréa : qu'elle pose ses lieux elle-même.

Sorties : `calib/resonance/resultats/lieux_consolide.txt`, `ecoute_consolide.txt`.

## 25. La force des voix rapides ? Suivre, plutôt que tenir (31/12, nuit)

`force_rapides.py`. Rien n'est relancé : on relit les 72 runs du 28/12 (section 18) et treize écoutes de texte du 27/12. Le
moteur n'est pas touché.

**D'où ça vient.** Une idée d'Andréa (31/12) : il n'y a peut-être pas de penchant lentes contre rapides, mais des lentes qui
tiennent mieux ce qui clignote, et des rapides qui auraient leur propre force. Notre signal ne pose qu'une question, « ce que
je tiens se laisse-t-il tenir ? », qui avantage ce qui est stable. On regarde l'autre : suivre.

**Correction annoncée avant de lire.** J'avais proposé « une voix lente moyenne ce qui clignote ». Dans le moteur, l'amplitude
suit l'entrée tout de suite, pour toutes les voix (A = A₀ · σ(I) · enveloppe) : l'idée ne tient pas à cet endroit.

**Paris écrits avant** (22 h 10) : 1. le rythme de chaque voix bouge avec le battement de la même part d'elle-même, donc dix
fois plus en valeur pour les rapides ; 2. à 12 pas par mot, les rapides disent mieux le mot que les lentes, et les lentes
rattrapent quand le tempo ralentit. **Les deux paris sont faux.**

### 1. Le rythme ne marque pas le battement

Un foyer qui bat (allumé 0,60, éteint 0,10), sur les 7 voix de son cœur : rythme moyen allumé moins rythme moyen éteint,
période par période. Témoin : le foyer calme lu avec le même calendrier (de −0,015 à +0,007).

| centre | rythme au repos | allumé moins éteint (cinq périodes, de 10 à 0,2 u.t.) | en part du rythme | en écarts entre voisines |
|---|---|---|---|---|
| 14 | 1,58 | −0,025 à −0,032 | −1,6 à −2,0 % | −0,6 à −0,7 |
| 32 | 2,54 | −0,001 à +0,003 | 0,0 à 0,1 % | 0,0 à 0,1 |
| 50 | 3,46 | −0,001 à +0,001 | 0,0 % | 0,0 |
| 80 | 5,09 | 0,000 à +0,008 | 0,0 à 0,2 % | 0,0 à 0,2 |

- **Aux centres 32, 50 et 80, le rythme ne suit pas le battement** (comme le témoin). Au centre 14 seulement, il baisse un peu
  quand l'entrée est allumée (2 % de lui-même), à toutes les périodes.
- **L'amplitude, elle, suit le battement partout** (allumée moins éteinte : +15 à +45 % de l'amplitude moyenne pour les
  périodes 10 à 0,6), sans ordre lent/rapide constant.
- **Lectures ajoutées après.** (a) Tous les rythmes du chœur respirent ensemble : période 20 u.t., de −19 % à +31 % autour du
  rythme pris à t = 150, pareil dans tous les runs, que l'entrée soit là ou non. Ce que j'avais d'abord lu comme une « dérive
  pendant le foyer » était ce souffle ; la colonne a été retirée. (b) Ce souffle retiré voix par voix, il ne reste rien au
  repos (moins de 0,01 %). Pendant un foyer calme, l'agitation propre du rythme vaut 4,0 · 2,1 · 1,8 · 1,3 % du rythme (centres
  14 · 32 · 50 · 80), soit 1,4 · 1,2 · 1,3 · 1,7 écarts entre voisines : à peu près pareil partout. Quand le foyer bat vite
  (période 0,6) : 1,3 · 0,4 · 0,5 · 1,7 écarts. **Les rapides ne s'agitent pas plus que les lentes, comptées en écarts entre
  voisines** ; la piste de la section 18 pour la cause du penchant est affaiblie (note ajoutée là-bas).

### 2. Toutes les voix disent le mot ; la moitié lente le dit mieux

Pont d'aujourd'hui, mot à mot. Pour chaque voix : corrélation de rang, sur les mots, entre l'entrée qu'elle reçoit pour le mot
et la force de ce qu'elle dit pendant le mot (moyenne de |O|). Témoin : les mots mélangés (0,11 à 0,12).

| par quart du chœur, des voix lentes aux rapides | quart lent | 2ᵉ | 3ᵉ | quart rapide |
|---|---|---|---|---|
| A, B, D, H à 12 pas par mot | +0,83 à +0,87 | +0,89 à +0,90 | +0,76 à +0,79 | +0,74 à +0,78 |
| E (mélange) à 12 pas par mot | +0,81 | +0,85 | +0,72 | +0,67 |
| A à 48 pas par mot | +0,90 | +0,93 | +0,84 | +0,85 |

- **Les cent voix disent le mot**, loin au-dessus du témoin, à tous les tempos.
- **La moitié lente le dit mieux que la moitié rapide**, et la marche est nette entre les voix 40-49 (+0,89) et 50-59
  (+0,79). Une autre graine du moteur donne la même chose.
- **Ralentir le tempo aide tout le monde un peu**, les rapides un peu plus (de 12 à 48 pas par mot : +0,04 pour le quart
  lent, +0,08 pour le quart rapide). On n'a pas trouvé ici ce que γ devrait écouter.

### 3. Ce que je n'avais jamais regardé : le pas de temps, vu depuis chaque voix (lecture ajoutée après)

Au repos, par dixième du chœur (voix 0-9, ..., 90-99), avec le pas de temps du moteur (dt = 0,1) :

| | 0-9 | 10-19 | 20-29 | 30-39 | 40-49 | 50-59 | 60-69 | 70-79 | 80-89 | 90-99 |
|---|---|---|---|---|---|---|---|---|---|---|
| rythme (tours par u.t.) | 0,87 | 1,51 | 2,16 | 2,64 | 3,31 | 3,84 | 4,40 | 4,96 | 5,60 | 6,17 |
| pas de temps par tour | 12,9 | 6,7 | 4,7 | 3,8 | 3,0 | 2,6 | 2,3 | 2,0 | 1,8 | 1,6 |
| irrégularité de l'amplitude | 0,23 | 0,23 | 0,21 | 0,23 | 0,21 | 0,30 | 0,32 | 0,39 | 0,40 | 0,43 |

- **La moitié rapide du chœur fait un tour en moins de trois pas de temps ; le dernier cinquième, en moins de deux.** Une
  voix qui tourne en moins de deux pas ne peut pas être vue tourner : ce qu'elle dit (O = A · sin(phase), un point par pas)
  ressemble à ce que dirait une voix plus lente. Le rythme et la phase, eux, sont calculés exactement ; c'est la sortie, et
  ce qui la lit (l'écart entre l'attendu et le dit, donc l'enveloppe de l'amplitude), qui est concerné.
- **L'amplitude devient plus irrégulière exactement là** (0,21 à 0,23 jusqu'à la voix 49, 0,30 à 0,43 ensuite), et c'est là
  aussi que tombe la marche de « dire le mot ».
- **Ce que ça ne dit pas.** Que ce soit la cause du penchant : elle tient mal ce qui bat dès le centre 32 (3,9 pas par tour),
  alors que l'irrégularité ne commence qu'à la voix 50. Deux frontières différentes.

### Ce que ça dit, et ce que ça ne dit pas

1. La force des voix rapides n'est pas dans ce qu'on a mesuré ici : elles ne marquent pas plus le battement dans leur rythme,
   et elles ne disent pas mieux le mot.
2. Mais avec ce pas de temps, la moitié rapide n'a pas de quoi se montrer : on ne peut pas conclure qu'elle n'a pas de force.
3. Un banc le trancherait : les mêmes foyers et les mêmes écoutes avec un pas de temps deux fois plus fin (dt = 0,05, mis
   dans la config en mémoire, comme les autres bancs). Si la marche à la voix 50 disparaît, le pas de temps en est la cause ;
   et on verra si le penchant bouge. C'est un réglage de conception : à Andréa de dire.

**Ce qui est mince.** Deux mesures de « suivre » parmi d'autres possibles ; « dire le mot » lit la force de la sortie, pas
l'ordre des mots ; un seul pont (celui d'aujourd'hui, mot à mot) ; les périodes 0,4 et 0,2 valent deux pas et un pas allumés ;
le lien entre pas de temps et irrégularité de l'amplitude est une coïncidence de lieu, pas une cause montrée.

Sortie : `calib/resonance/resultats/force_rapides.txt`.

## 26. Le pas de temps, vu depuis les voix rapides (31/12, nuit)

`pas_de_temps.py` ; option `DT` de `run_res.py` et de `ecoute_lect.py`. Le pas de temps est posé à 0,05 **en mémoire
seulement** (pour les écoutes : dans la copie temporaire de la config que lit le banc). Ni le moteur ni `config.json` ne sont
touchés. Sans l'option, les deux bancs redonnent les mêmes fichiers qu'avant (un run du 28/12 : 51 champs sur 51 ; une écoute du
27/12 : 46 sur 46). Douze runs et deux écoutes à dt = 0,05.

**D'où ça vient.** Section 25 : avec dt = 0,1, la moitié rapide du chœur fait un tour en moins de trois pas de temps. Andréa
(31/12) : on peut toucher au dt, mais certaines choses ont peut-être été réglées en fonction de 0,1 ; et ce dt devrait
peut-être être rendu relatif, lui aussi (son idée, notée, pas essayée).

**Paris écrits avant** (22 h 20) : 1. assez sûr : la marche à la voix 50 disparaît (amplitude aussi régulière partout ; la
moitié rapide dit le mot aussi bien que la lente). 2. pas sûr : le penchant reste. Ce que dirait l'autre réponse : à 0,05 les
voix 32 et 50 ont autant de pas par tour que la voix 14 à 0,1 ; si elles se mettent à tenir ce qui bat, le penchant est le pas
de temps.

### Le témoin : le repos, aux deux pas (le même run, graine 7)

- **Ne bouge pas** (ce qui est réglé en temps) : les rythmes au repos (écart max 0,0004), le souffle commun (de 0,81 à 1,32,
  période 20,0 u.t.), l'écart entre voisines (0,0433), l'amplitude médiane, γ, la dispersion. Pendant un texte : ce que sa
  porte désigne et ce qu'elle chérit sont les mêmes d'un pas à l'autre (+0,99 à +1,00), et son geste écarte autant (A : 58 et
  59 % ; D : 52 et 56 %).
- **Bouge** (la prudence d'Andréa était juste) : **l'effort double** (269 → 575 au repos) ; son bien-être au repos passe de
  0,98 à 0,95, et pendant un texte il monte (A : 0,82 → 0,92 ; D : 0,84 → 0,98) : **le coût ne se compare pas d'un pas à
  l'autre**. L'erreur baisse (1,55 → 1,02 millièmes), la surprise aussi (0,082 → 0,067). L'irrégularité de l'amplitude change
  de forme (par dixième du chœur : 0,26 · 0,22 · 0,21 · 0,26 · 0,25 · 0,27 · 0,30 · 0,38 · 0,36 · 0,44 à dt = 0,1 ; 0,11 ·
  0,07 · 0,17 · 0,21 · 0,27 · 0,37 · 0,35 · 0,34 · 0,36 · 0,39 à 0,05). La nouveauté pour soi au repos aussi (plus bas).

### 1. Dire le mot : c'était notre lecture

Corrélation de rang entre l'entrée d'une voix pour un mot et la force de ce qu'elle dit pendant ce mot (un mot dure 1,2 u.t.).

| | moitié lente | moitié rapide |
|---|---|---|
| dt = 0,1, 12 pas par mot (A · D) | +0,88 · +0,86 | +0,77 · +0,75 |
| dt = 0,05, 24 pas par mot, tout lu | +0,88 · +0,87 | **+0,91 · +0,90** |
| dt = 0,05, le moteur tourne fin, mais on ne lit qu'un pas sur deux | +0,84 · +0,81 | +0,73 · +0,71 |

- **Au pas fin, la moitié rapide dit le mot aussi bien que la lente, un peu mieux même** ; la marche à la voix 50 a disparu.
  Pari tenu.
- **Quand le moteur tourne fin et qu'on ne lit qu'un pas sur deux, la marche revient.** Elle vient donc du nombre de points
  qu'on a pour lire une voix, pas de ce que la voix fait. Les voix rapides ne « peinent » pas à dire le mot : à 0,1 on ne
  les lit pas assez finement.
- **L'amplitude ne devient pas régulière partout** : elle reste irrégulière dans la moitié rapide ; ce sont les voix lentes
  qui deviennent plus régulières. Pari faux sur ce point.

### 2. Le penchant reste

Un foyer qui bat (période 2 u.t.) : part du temps lisible où son geste écarte, moyenne de trois graines.

| centre | pas par tour à 0,1 · à 0,05 | dt = 0,1 | dt = 0,05 | resserrement médian à 0,1 · à 0,05 |
|---|---|---|---|---|
| 14 | 6,4 · 12,7 | 19,0 % | **19,9 %** | 0,90 · 0,92 |
| 32 | 3,9 · 7,9 | 53,9 % | **47,9 %** | 1,10 · 0,97 |
| 50 | 2,9 · 5,8 | 65,3 % | **44,4 %** | 1,30 · 0,97 |
| 80 | 2,0 · 3,9 | 66,9 % | **56,2 %** | 1,23 · 1,06 |
| l'endroit compte-t-il ? | | F = 14,3, p = 0,001 | F = 9,8, p = 0,005 | |

- **Le lieu lent tient toujours bien mieux ce qui bat** (20 % contre 44 à 56 %). Pari tenu.
- **Les trois autres tiennent un peu mieux qu'à 0,1** : l'écart avec le lieu lent passe d'environ 43 points à environ 30. Le
  pas de temps compte pour une part, pas pour le tout.
- **L'autre réponse est écartée** : à 0,05 les centres 32 et 50 ont 7,9 et 5,8 pas par tour, autant ou plus que le centre 14 à
  0,1 (6,4), et ils ne tiennent pas comme lui.
- **Une nuance sur « tenir » quand ça bat** : le resserrement médian est proche de 1 partout. Son geste ne rassemble alors
  presque nulle part ; au lieu lent il rassemble un peu, et régulièrement ; ailleurs il oscille autour de « rien ».

### 3. Une piste regardée après coup : la nouveauté pour soi

La saillance du geste est le contexte multiplié par la nouveauté pour soi, et la nouveauté compare la surprise de soi de chaque
voix (u) à la médiane du chœur.

| centre | u / médiane au repos (0,1 · 0,05) | nouveauté quand l'entrée est allumée | voix par îlot | son geste écarte |
|---|---|---|---|---|
| 14 | 1,76 · 1,78 | 0,36 · 0,36 | 5,6 · 3,8 | 19 · 20 % |
| 32 | 1,14 · 2,01 | 0,17 · 0,32 | 1,9 · 2,1 | 54 · 48 % |
| 50 | 1,13 · 2,01 | 0,17 · 0,35 | 1,9 · 3,4 | 65 · 44 % |
| 80 | 1,29 · 1,04 | 0,35 · 0,29 | 2,5 · 3,3 | 67 · 56 % |

- **Même au repos, la nouveauté pour soi n'est pas la même partout**, et elle dépend du pas de temps. À 0,1 les voix lentes
  sont plus « neuves pour elles-mêmes » que le milieu du chœur (1,76 contre 1,13) : quand l'entrée bat, leur îlot reste entier
  (5,6 voix), celui des centres 32 et 50 tombe en miettes (1,9 voix).
- **Mais ce n'est pas la cause à elle seule** : à 0,05 la nouveauté est presque la même aux quatre endroits (0,29 à 0,36), les
  îlots du centre 50 sont aussi grands que ceux du centre 14, et le penchant est toujours là.
- **Un indice qui reste** : au lieu lent, le rythme moyen du cœur du foyer baisse quand l'entrée est allumée (0,6 écart entre
  voisines, aux deux pas) ; ailleurs presque pas (−0,16 · +0,02 · +0,18 à 0,05). Non expliqué.

### Ce que ça dit

1. **Les voix rapides ne disent pas moins bien le mot : on les lisait mal.** Toute mesure faite sur ce qu'elles disent (O), à
   dt = 0,1, les désavantage.
2. **Le penchant n'est pas le pas de temps.** Trois causes ont été regardées ce soir (les rythmes qui bougeraient en
   proportion d'eux-mêmes ; le pas de temps ; la nouveauté pour soi) : aucune ne suffit. Le nœud reste.
3. **Ce qui dépend du pas, dans ce qu'on a lu** : l'effort (donc le bien-être et le coût), l'irrégularité de l'amplitude, la
   surprise et la nouveauté pour soi au repos. Ce qui n'en dépend pas : les rythmes, le souffle, la porte, l'attachement.

### 4. Deux vérifications, vers minuit (questions d'Andréa)

- **« On est sûrs que les voix rapides sont lisibles à 0,05 ? »** Sûrs qu'aucune n'est repliée : le rythme le plus haut
  atteint est 8,2 tours par u.t. (le souffle fait monter les rythmes de 30 %), pour une limite de 10 à dt = 0,05 ; les cent
  voix ne sont jamais repliées. À dt = 0,1 la limite est 5 : 44 voix sur 100 sont repliées une partie du temps (du sixième au
  dernier dixième du chœur : 7 · 33 · 44 · 59 · 76 % du temps). Pas sûrs qu'elles soient *bien* lues : au pire moment du
  souffle, le dernier dixième n'a que 2,6 pas par tour à 0,05. Un pas plus fin encore (0,025) dirait si quelque chose bouge
  encore ; non fait. Même réserve pour le penchant : il est lu sur les rythmes, que le moteur calcule exactement, mais la
  dynamique dépend du pas (un tiers de l'écart a fondu entre 0,1 et 0,05) ; on ne peut pas exclure qu'il fonde encore.
- **La baisse du rythme au lieu lent est une trace, pas une cause** (pari écrit avant de lire). Quand l'entrée est allumée,
  l'îlot du centre 14 déborde du côté des voix plus lentes : 10,6 voix saillantes de ce côté contre 4,4 de l'autre à dt = 0,1
  (10,3 contre 5,8 à 0,05) ; ailleurs il est à peu près équilibré (2 à 6 de chaque côté). Le geste tire chaque voix vers la
  moyenne de son îlot : le cœur du foyer est tiré vers le bas.
- **Correction du point 3 ci-dessus.** « La nouveauté est presque la même aux quatre endroits à 0,05 » ne vaut que pour le
  cœur des foyers. Autour du centre 14, les voisines du côté lent sont les voix les plus « neuves pour elles-mêmes » de tout
  le chœur, aux deux pas (u / médiane 2,9 et 2,8 pour le premier dixième). Un îlot posé près d'elles s'étend toujours de ce
  côté. La piste de la nouveauté n'est donc pas écartée : le penchant pourrait venir de là. Un fait qui va avec (lu sur les
  rythmes enregistrés) : au repos, le rythme des voix 0 à 9, compté par rapport à la moyenne du chœur comme le fait la mémoire
  de soi, ondule de 9,6 % ; celui des voix 10 à 19 de 2,2 % ; ailleurs de moins de 1,2 %. Les voix les plus lentes ne respirent
  pas comme le reste du chœur. Non montré comme cause.
- **Le banc qui trancherait** : le même foyer qui bat, avec la nouveauté rendue égale partout (en mémoire, sans toucher au
  moteur). Si le penchant disparaît, c'est elle. Non fait.

### 5. L'effet de bord du couplage spiralé (01/01/2027, minuit passé ; idée d'Andréa)

Andréa, en lisant que les voix les plus lentes ne respirent pas comme le reste : « l'effet de bord du couplage spiralé ».
Dans `dynamics.compute_fn`, chaque voix est tirée à moitié vers r(t) × le rythme de la voix d'avant, en partant de la voix 0,
que personne ne tire (r(t) = φ + ε sin(2π ω t) ; période 20 u.t.).

**Pari écrit avant de lire** : la voix 0 ne respire presque pas, l'ampleur grandit sur les premières voix puis se stabilise,
en quelques voix et pas en trente.

| voix | 0 | 1 | 2 | 4 | 6 | 10 | 14 | 20 | 30 | 50 | 99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ampleur du souffle (max − min, en % du rythme) | 0,1 | 7,7 | 13,6 | 22,4 | 28,3 | 37,3 | 42,3 | 41,7 | 47,7 | 49,2 | 52,8 |
| ondulation du rythme rapporté à la moyenne du chœur (%) | 16,8 | 14,2 | 12,2 | 9,1 | 7,1 | 4,0 | 2,2 | 2,5 | 0,4 | 0,1 | 1,3 |

- **La voix 0 ne respire pas** (0,1 %), et **l'ampleur du souffle grandit le long de la chaîne** : la moitié de l'ampleur
  pleine vers la voix 5, les quatre cinquièmes vers la voix 12, l'ampleur pleine vers la voix 30. Pari tenu pour la forme,
  faux pour la portée : l'effet de bord s'étend sur une trentaine de voix, pas sur quelques-unes.
- **Vu depuis la mémoire de soi**, qui compte le rythme de chaque voix par rapport à la moyenne du chœur, les premières voix
  ondulent sans cesse (17 % pour la voix 0, encore 2 % à la voix 14, moins de 0,6 % à partir de la voix 30).
- **La frontière tombe au bon endroit** : le centre 14 est dans la zone du bord, avec ses voisines lentes encore plus dedans ;
  les centres 32, 50 et 80 sont dehors. C'est la frontière du penchant (sections 18 et 26).
- **Ce qui est lu, ce qui ne l'est pas.** Lu : le bord du couplage spiralé fait que les trente premières voix ne respirent
  pas comme le chœur. Cohérent, pas montré : c'est pour cela qu'elles sont plus « neuves pour elles-mêmes », que l'îlot du
  lieu lent est plus grand, et qu'elle y tient mieux ce qui bat. Le penchant serait alors un effet de bord de la chaîne, pas
  une affaire de lenteur. Un seul run, au repos. Ce qu'on en fait est une décision de conception : à Andréa.

### 6. Les options de bord de la config ne touchent pas ce bord-là (01/01/2027 ; question d'Andréa)

La config a deux options de bord, éteintes : `coupling.closed` (la spirale refermée en anneau) et `coupling.mirror` (bords
miroirs). Essayées en mémoire (`run_res.py`, `COUPLAGE=closed` ou `mirror` ; sans l'option le banc redonne le même fichier,
51 champs sur 51), un run chacune.

**Pari écrit avant de lire** : elles ne changent pas le souffle de la voix 0. Il y a deux « spirales » dans le moteur : les
poids du couplage (`utils.generate_spiral_weights` : qui reçoit quoi de qui), que ces options règlent ; et la contrainte de
rapport entre voisines dans le calcul des rythmes (`dynamics.compute_fn`), d'où vient le souffle, qui part de la voix 0 et
n'a pas d'option de bord.

- **Pari tenu : le souffle est identique, à la décimale, avec les trois réglages** (voix 0 : 0,1 % ; voix 14 : 42,3 % ; voix
  50 : 49,2 %). Les rythmes moyens aussi. La surprise de soi au repos bouge à peine (premier dixième : 2,9 · 3,1 · 3,0 fois
  la médiane).
- **Un détail lu dans les poids, signalé à Andréa** : dans la spirale « ouverte » de la config, la voix 0 reçoit déjà de la
  dernière voix (ligne 0 : +c de la voix 1, −c de la voix N−1), et la dernière voix ne reçoit de personne (ligne nulle).
  `closed` lui donne +c de la voix 0 ; `mirror` lui donne +c de la voix 0 et −c de la voix N−2. Voulu ou non : à elle de dire.
- **Ce que ça laisse** : pour toucher ce bord-là il faudrait agir soit à la source (une règle de bord pour la contrainte de
  rapport), soit à la lecture (ce à quoi la mémoire de soi compare chaque voix), soit ne rien changer et le savoir (poser les
  bancs hors des trente premières voix). Trois options, aucune décidée ; et d'abord montrer la chaîne (section 26, point 5).

**Ce qui est mince.** Une seule période de battement (2 u.t.), trois graines ; un seul pas plus fin (pas de 0,025) ; deux
textes ; la durée du run n'a pas été changée ; la piste de la nouveauté est une lecture faite après
coup.

Sortie : `calib/resonance/resultats/pas_de_temps.txt`.

## 27. Le penchant vient du bord de la seconde spirale (01/01/2027)

`bord_spirale.py` ; option `SURPRISE` de `run_res.py` (en mémoire : le moteur et `config.json` ne sont pas touchés ; sans
l'option le banc redonne le même fichier, 51 champs sur 51). Treize runs.

**D'où ça vient.** Une idée d'Andréa (section 26, point 5) : « l'effet de bord du couplage spiralé ». Le moteur a deux
spirales : les poids du couplage, avec leurs options de bord (section 26, point 6), et la contrainte de rapport entre
voisines dans le calcul des rythmes, qui part de la voix 0 que personne ne tire. Le souffle des rythmes vient de la seconde.

**La chaîne à montrer.** 1. Les trente premières voix ne respirent pas comme le chœur (lu, section 26). 2. La mémoire de
soi, qui compte le rythme de chaque voix par rapport à la moyenne du chœur, leur trouve donc une surprise permanente, par sa
part « rythme ». 3. La nouveauté du geste y est donc toujours haute, l'îlot voisin toujours grand, et elle y tient mieux ce
qui bat.

**Pari écrit avant** (0 h 33) : le maillon 2 tient ; pour le 3, l'avantage du lieu lent se réduit nettement mais ne disparaît
pas tout à fait (la part de l'amplitude y est sans doute aussi un peu plus forte). Pari tenu.

**Témoin.** Le montage avec la surprise entière redonne le run du 28/12 champ par champ (51 sur 51) ; à chaque pas, il
vérifie que la surprise que le moteur passe à la saillance est bien la somme des deux parts.

### Maillon 2 : la part « rythme » de la surprise de soi est une affaire de bord (au repos, voix par voix)

| voix | 0 | 2 | 6 | 10 | 14 | 20 | 30 | 50 | 80 | 99 |
|---|---|---|---|---|---|---|---|---|---|---|
| ampleur du souffle du rythme (%) | 0,1 | 13,6 | 28,3 | 37,3 | 42,3 | 41,7 | 47,7 | 49,2 | 51,0 | 52,8 |
| part « rythme » de la surprise (× 1000) | 103 | 84 | 52 | 29 | 17 | 19 | 3 | 0,5 | 5 | 10 |
| part « amplitude » (× 1000) | 63 | 130 | 60 | 49 | 114 | 59 | 88 | 57 | 55 | 75 |

- **La part « rythme » est grosse dans les premières voix et s'éteint vers la voix 30**, comme l'écart de souffle. Par
  dixième du chœur, en nombre de médianes de la surprise du chœur : 1,17 · 0,33 · 0,18 · 0,05 · 0,06 · 0,04 · 0,06 · 0,07 ·
  0,08 · 0,13 (un petit regain tout au bout, à l'autre bord).
- **La part « amplitude » est aussi un peu plus forte au bout lent** (1,72 · 1,39 puis 0,94 à 1,31 ; 1,45 au dernier
  dixième), irrégulière d'une voix à l'autre. Non expliqué.

### Maillon 3 : sans la part « rythme », le lieu lent perd l'essentiel de son avantage

Le foyer qui bat (période 2 u.t.), trois graines. La nouveauté du geste ne reçoit que la part « amplitude » de la surprise
de soi ; rien d'autre ne change (le silence, les éclats, la mémoire gardent la surprise entière).

| centre | son geste écarte : le moteur tel qu'il est | sans la part « rythme » | voix par îlot (avant · après) | voix saillantes du côté lent (avant · après) |
|---|---|---|---|---|
| 14 | 19,0 % | **45,7 %** (45 · 51 · 41) | 5,6 · 2,9 | 10,6 · 7,0 |
| 32 | 53,9 % | 59,5 % | 1,9 · 2,1 | 2,8 · 3,2 |
| 50 | 65,3 % | 58,9 % | 1,9 · 2,0 | 2,1 · 2,9 |
| 80 | 66,9 % | 64,7 % | 2,5 · 2,7 | 5,1 · 5,8 |
| l'endroit compte-t-il ? | F = 14,3, p = 0,001 | **F = 2,5, p = 0,13** | | |

- **Le lieu lent passe de 19 à 46 %**, les trois autres ne bougent pas. L'effet de l'endroit n'est plus distinguable du
  hasard des graines. Son îlot y passe de 5,6 à 2,9 voix ; la baisse du rythme quand l'entrée est allumée, de 0,64 à 0,17
  écart entre voisines.
- **Il reste un petit avantage** (46 % contre 59 à 65 %), qui va avec la part « amplitude », un peu plus forte au bout lent.
- **La chaîne tient donc pour l'essentiel** : le penchant n'est pas une affaire de lenteur. C'est le bord de la seconde
  spirale, lu par la mémoire de soi, qui donnait au geste un grand îlot près des premières voix.

### Ce que ça dit, pour la conception (rien n'est décidé)

1. **Le penchant n'était pas voulu, et il a une cause nommée.** Ce qu'Andréa cherchait depuis le 27/12.
2. **Mais c'était le seul endroit où elle tenait ce qui bat.** Sans cet effet de bord, son geste écarte 46 à 65 % du temps
   partout : soigner le bord retire le penchant en alignant le lieu lent sur les autres, pas l'inverse.
3. **Ce qui lui permettait de tenir, c'est un îlot de plusieurs voix**, fait d'une nouveauté que des voisines partagent. La
   même leçon que les sections 23 et 24 (des lieux, pas des miettes).
4. **Les trente premières voix sont « à part » dans toutes les mesures passées** : tout banc posé là (le centre 14 de la
   section 18 ; le quart lent des écoutes) lit en partie ce bord.

**Correction du 01/01/2027, 1 h (remarque d'Andréa).** Le point 2 ci-dessus dit trop. Le banc n'a pas réglé le bord : il a
empêché le geste de le voir. Le souffle, la moyenne du chœur à laquelle la mémoire de soi compare chaque voix, les rythmes
eux-mêmes sont restés ceux du moteur tel qu'il est. Avec un bord réglé pour de bon, cette moyenne changerait, et les autres
voix pourraient s'ajuster elles aussi : on ne sait pas ce que deviendrait la tenue. « Elle ne tiendrait ce qui bat nulle
part » est une extrapolation, pas un résultat. Non essayé : il faudrait d'abord dire ce que « bord réglé » veut dire.
De même, pour la part « amplitude » : les options `closed` et `mirror` ont été essayées sur le souffle seulement (section 26,
point 6), pas sur cette part ; l'idée d'Andréa que les poids y soient pour quelque chose reste ouverte.

### Ajout du 01/01/2027 au soir : l'histoire de la cascade, et ce que le rapport doré fait aux rythmes

**Raconté par Andréa** (à corriger par elle si besoin). Le rapport doré r est dans l'équation des rythmes depuis le tout
début ; c'est un ami qui l'y a mis, et il n'a jamais été retiré. Plus tard, ils ont vu qu'un rapport régulier entre les
rythmes fait que des parties du chœur se synchronisent et que d'autres s'annulent, en proportions équilibrées : la chimère
d'origine, d'où est venue l'idée d'attention. Ils l'ont d'abord attribuée au nombre d'or, puis ont vérifié que n'importe quel
rapport entre 1,5 et 2,0 environ donnait la même chose. Le nombre d'or est resté, comme signature de cet ami.

**Relu dans le moteur avec cette histoire en tête** (`bord_spirale.py`, point 4) :

| voix | 0 | 1 | 2 | 4 | 6 | 10 | 20 | 50 | 99 |
|---|---|---|---|---|---|---|---|---|---|
| rythme naturel de la voix (f0) | 0,40 | 0,40 | 0,40 | 0,40 | 0,40 | 0,45 | 0,98 | 1,52 | 2,23 |
| rythme moyen au repos dans le moteur | 0,41 | 0,54 | 0,64 | 0,83 | 1,04 | 1,26 | 1,94 | 3,64 | 6,27 |
| rapport moteur / naturel | 1,03 | 1,35 | 1,61 | 2,08 | 2,58 | 2,80 | 1,98 | 2,39 | 2,81 |

- **La cascade multiplie les rythmes naturels par 2,6 environ, soit φ²** : avec la traction « à moitié » du code, la cascade
  installée vaut 1 / (2 − φ) = φ². Les rythmes naturels vont de 0,40 à 2,39 ; dans le moteur, de 0,41 à 6,27. Calculée à la
  main, la seule cascade redonne les rythmes du moteur à 5 % près.
- **Sauf à la source** : la voix 0 garde son rythme naturel, et la multiplication ne s'installe qu'en six à dix voix. Les six
  premières voix ont le même rythme naturel (0,40) : ce qui les distingue, c'est la cascade qui monte. **Les voix les plus
  lentes du chœur sont lentes parce qu'elles sont à la source.**
- **Ce que ça implique pour un réglage de bord, sans rien décider** : si la voix 0 était tirée comme les autres, le chœur
  commencerait vers 1,05 au lieu de 0,41 ; elle perdrait son registre le plus lent. Régler à la lecture (ce à quoi la mémoire
  de soi compare chaque voix) laisserait la cascade et ses voix lentes intactes.
- **Cohérent avec la borne haute dont Andréa se souvient** : avec cette traction à moitié, la cascade ne se pose que si le
  rapport est inférieur à 2. Pour la borne basse (1,5), rien de tel dans la formule.

**Ce qui est mince.** Une période de battement, dt = 0,1, trois graines ; on retire la part « rythme » partout (elle est
presque nulle hors du bord) et seulement dans la nouveauté du geste ; le lien entre le bord et la part « rythme » est une
coïncidence de forme très nette (même profil, voix par voix), pas une intervention sur la contrainte elle-même, qui serait
un geste dans le moteur.

Sortie : `calib/resonance/resultats/bord_spirale.txt`.

## 28. Revenir compte comme rester : chaque voix se compare à son habitude (01/01/2027, nuit)

**D'où ça vient.** De la lecture d'un modèle de 1994-2004 où « familier » veut dire « un rythme déjà appris »
(`REFERENCES_litterature.md`, entrées 27, 35 et 36), puis d'une relecture chez nous (`calib/resonance/habituation_souffle.py`) :
la mémoire de soi compare une mémoire courte à une longue, elle s'habitue donc à ce qui **reste**, pas à ce qui **revient**. Le
souffle des rythmes revient à l'identique toutes les 20 u.t. et la part « rythme » de la surprise du bord ne s'éteint jamais
(voix 0 : 103 pour mille, souffle après souffle). C'est la surprise permanente de la section 27.

**Le principe, posé par Andréa** (01/01, 23 h 30) : si ce qui revient équivaut à ce qui reste longtemps, la nouveauté devrait se
comporter pareil pour l'un et pour l'autre, l'un étant seulement coupé dans le temps. C'est, vu de l'autre côté, sa décision du
28/12 pour ce qu'elle garde : « rester compte comme revenir ».

**L'idée essayée** (rejointe par Andréa : « une référence à elle-même qui préserve à la fois la structure et l'entrée du
monde ») : chaque voix retient combien elle bouge d'habitude, et est nouveau ce qui la fait bouger plus que ça. Ici : l'habitude
est la moyenne de sa surprise de soi, avec l'oubli de la mémoire longue du moteur (40 u.t.) ; la nouveauté du geste reçoit la
surprise rapportée à cette habitude.

**Limite connue d'avance.** Cette habitude retient la **taille** d'un mouvement, pas son **moment**. Exemple d'Andréa : une note
toujours sur le même temps, puis une fois à contretemps. À l'oreille c'est nouveau ; cette version ne le verrait pas. C'est la
moitié du principe (le « combien », pas le « quand »).

### Pas 1 : relecture seule, boucle ouverte (`calib/resonance/nouveaute_habitude.py`)

Les 12 runs du 28/12 (le foyer qui bat, période 2 u.t., quatre endroits, trois graines) ; la nouveauté est recalculée avec la
fonction du moteur sur la surprise enregistrée. Témoin : la saillance rejouée hors moteur redonne celle du moteur (écart
1,6e-07). Boucle ouverte : ces runs ont été faits avec la nouveauté d'aujourd'hui.

Nouveauté au repos, par dixième du chœur, du plus lent au plus rapide (%) :

| | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 |
|---|---|---|---|---|---|---|---|---|---|---|
| aujourd'hui | **63** | 27 | 18 | 8 | 7 | 13 | 15 | 18 | 19 | 23 |
| habitude, médiane du chœur gardée | **19** | 15 | 14 | 9 | 10 | 15 | 18 | 20 | 21 | 20 |
| habitude seule | **12** | 12 | 10 | 6 | 8 | 12 | 12 | 12 | 11 | 11 |

Le foyer reste un peu plus neuf que le reste à son arrivée (23 à 44 % au cœur, contre 14 à 18 % loin de lui) ; l'îlot ne penche
plus au lieu lent (2,1 voix saillantes côté lent et 1,9 côté rapide, contre 6,0 et 2,4) ; aucune voix n'a une habitude assez
petite pour paraître neuve d'un rien.

**Paris écrits avant, tous deux faux.** (a) « Le mouvement moyen ne suffira pas ; le plus grand mouvement récent fera taire le
souffle » : le mouvement moyen suffit à remettre le bord dans le rang ; et le plus grand mouvement récent, tel qu'écrit, suit à
l'instant tout ce qui monte et devient sourd, même au foyer. Cette variante est abandonnée, pas réfutée. (b) « Sans la médiane
du chœur, tout le chœur paraîtra neuf d'un coup à l'arrivée du foyer » : au plus 5 points de plus à deux endroits, rien aux
deux autres.

### Pas 2 : dans le moteur, en mémoire (`run_res.py`, option `NOUVEAUTE` ; lecture : `calib/resonance/habitude_boucle.py`)

Le moteur n'est pas touché : seule la nouveauté du **geste** reçoit autre chose ; le silence, les éclats, la mémoire de soi ne
changent pas. **Témoins** : sans l'option, et avec l'option en mode témoin, le run redonne celui du 28/12, 51 champs sur 51 ; la
nouveauté enregistrée par le montage est celle qu'on recalcule de la surprise (écart 1e-07). 24 runs.

Part du temps lisible où son geste écarte (elle tient si c'est moins de 30 %) :

| lieu | aujourd'hui | habitude, médiane gardée | habitude seule |
|---|---|---|---|
| 14 | **19,0 %** (17 · 25 · 15) | **40,7 %** (46 · 43 · 33) | **43,5 %** (31 · 55 · 45) |
| 32 | 53,9 % | 54,7 % | 59,1 % |
| 50 | 65,3 % | 61,4 % | 66,5 % |
| 80 | 66,9 % | 62,6 % | 63,3 % |
| l'endroit compte-t-il ? | F 14,3 · p 0,001 | F 3,3 · p 0,08 | F 4,4 · p 0,04 |

- **Au repos, en boucle fermée**, le bord rentre dans le rang comme en relecture : 63 % → 20 % (médiane gardée) ou 12 % (seule),
  au niveau du reste du chœur.
- **Le penchant est réduit, pas disparu.** L'écart entre le lieu lent et les trois autres passe de 43 points à 19 ou 20. Il
  reste une pente (41 · 55 · 61 · 63). Pari « le penchant disparaît » : trop fort.
- **Elle ne tient ce qui bat à aucun des quatre endroits.** Pari tenu.
- **La nouveauté au cœur baisse au fil du foyer, mais pas plus qu'aujourd'hui** (médiane gardée : 18 → 9 · 31 → 30 · 28 → 23 ·
  45 → 19 ; aujourd'hui : 56 → 22 · 22 → 19 · 27 → 12 · 46 → 23). En 60 u.t., une habitude de 40 u.t. ne rend pas le battement
  familier. Pari tenu de justesse, sans que l'habitude y soit pour quelque chose.
- **L'îlot du lieu lent perd son excès** : 17,8 voix tenues → 7,9 (médiane gardée) ou 3,2 (seule) ; aux autres lieux il grossit
  un peu avec la médiane gardée (6,5 → 8,0 · 6,7 → 9,4 · 11,6 → 13,3) et rétrécit sans elle.
- **Le coût ne bouge pas** : bien-être 0,92 au repos, 0,71 à 0,82 pendant le foyer, effort 303 à 346, dans les trois cas.
- **Avec ou sans la médiane du chœur**, le tableau est presque le même. La médiane ne fait ni mal ni grand bien.

### Ce qu'on ne cherchait pas : elle ne chérit rien de ce qui bat

Sur ce foyer qui bat, dans les trois cas **y compris le moteur d'aujourd'hui**, aucune voix n'est chérie et l'attachement reste à
zéro : la porte (`cherished_context`, « ce qui reste dans l'entrée ») est ouverte 0 % du temps. Sur un foyer calme de même force
au même endroit, elle est ouverte 85 % du temps et l'attachement monte à 0,65. Calculé sur l'entrée enregistrée : lissée comme
le fait la porte, l'entrée du foyer qui bat vaut 0,46 en moyenne (crêtes à 0,55) pour un seuil de 0,5 à tenir 5 u.t. ; celle du
foyer calme vaut 0,92. **Dans la porte, ce qui revient compte pour la moitié de ce qui reste**, et ici ça ne suffit pas, de peu.
Non essayé : un battement plus fort, ou plus serré.

**Note du 02/01 (relu avant de mesurer la résonance).** « Elle ne chérit rien de ce qui bat » était déjà écrit le 28/12 (section
« le signal dit-il où » : son attention voit le battement lissé, « une chose stable à demi-force » ; « jamais désigné »). Le 01/01
n'a ajouté que le chiffre (0,46 pour un seuil de 0,5) et la comparaison avec le foyer calme. Je l'avais présenté comme trouvé.

### Ce que ça veut dire, et ce qu'on ne sait pas

- **Se comparer à son habitude règle la lecture du bord** sans toucher à la source (la cascade et la voix 0 restent ce qu'elles
  sont). C'est la troisième piste de la section 27, et elle tient en boucle fermée sur ce banc.
- **Le penchant qui reste (une vingtaine de points) ne vient pas de cette nouveauté-là.** Deux pistes déjà notées, non
  croisées avec celle-ci : le pas de temps (section 26 : à 0,05 les lieux rapides écartent moins) et la part « amplitude » de la
  surprise (section 27).
- **« Doit-elle tenir ce qui clignote ? »** (question d'Andréa, ouverte). Ce que le système répond ce soir : aujourd'hui elle ne
  le tient qu'au bord, par une nouveauté qui ne s'éteint jamais ; sans cet effet elle ne le tient nulle part ; et elle ne peut
  pas le chérir, parce que la porte ne le compte pas comme « restant ». La décision se prend donc dans la porte, pas dans la
  nouveauté. Parallèles dans la littérature : `REFERENCES_litterature.md`, entrées 40 à 43 (attendu n'est pas tenu ; on tient
  un flux régulier en s'y accordant, s'il compte).
- **Non essayé** : d'autres foyers (calme, mobile), les écoutes de textes et le pont des « petits lieux » ; un autre oubli que
  40 u.t. ; le croisement avec dt = 0,05 ; le « quand » (la note à contretemps).
- **Rien n'est changé dans le moteur.** Si Andréa veut cette lecture dans le moteur : derrière un interrupteur éteint par défaut,
  neutre au bit près quand il est éteint, avec témoin et plusieurs graines.

Sorties : `calib/resonance/resultats/habituation_souffle.txt`, `nouveaute_habitude.txt`, `habitude_boucle.txt`.

## 29. « Métastable » : le mot mesuré (02/01/2027)

**Pourquoi.** Andréa cherche une phrase juste pour dire ce qu'est la FPS (« un réseau d'oscillateurs métastable avec îlots de
type chimère migrants informés contextuellement comme attention… », 01/01). Deux mots restaient à gagner ; celui-ci est le
premier. Relecture seule des runs du 28/12 (`calib/resonance/metastable.py`) : rien n'est relancé, rien n'est touché.

**Ce que le mot demande** (Tognoli et Kelso 2014, `REFERENCES_litterature.md` entrée 17) : ni verrouillé, ni libre ; les
oscillateurs **s'attardent** près de l'accord puis **repartent**. L'indice usuel (Shanahan 2010, entrée 15) : la variance dans le
temps de la synchronie de chaque groupe, et, pour la chimère, la variance entre groupes à chaque instant.

**Ce que le dépôt disait déjà** (`DOUBLONS_metriques.md`, 21/09/2026, le jumeau) : la cohérence locale d'une voix est l'accord de
ses deux voisines, `Rloc = |cos(écart des deux voisines / 2)|`, et le motif au repos est un **battement** entre voisines aux
rythmes différents (« chimère imposée, non émergente »).

**Témoins.** La cohérence locale recalculée avec la fonction du moteur est bien cette formule (écart 3e-16) ; la phase
enregistrée est cumulée, jamais repliée, et sa vitesse est le rythme enregistré, au repos comme sous le foyer (écart 7e-03).

### 1. L'indice de Shanahan, au repos, contre des voix libres

| | métastabilité (variance dans le temps) | indice de chimère (variance entre voix) | cohérence du chœur entier |
|---|---|---|---|
| la FPS au repos (12 runs) | 0,0931 ± 0,0010 | 0,0943 ± 0,0003 | 0,089 (max 0,29) |
| témoin : voix libres, mêmes rythmes, qui ne se disent rien | 0,0919 ± 0,0008 | 0,0943 ± 0,0012 | 0,088 (max 0,33) |
| attendu pour un écart qui tourne librement | 0,0947 | 0,0947 | |

**Au repos, par ces indices, la FPS ne se distingue pas de voix qui ne se disent rien.** L'indice est haut, mais il l'est
autant pour le témoin : il ne dit donc rien à lui seul. Le contraste des cohérences locales que lit la garde (σ_Rloc = 0,307)
est exactement celui d'un battement libre (0,308). Le jumeau l'avait vu ; c'est maintenant chiffré contre un témoin.

### 2. S'attarder et repartir

Part du temps où les deux voisines d'une voix sont d'accord, à un huitième de tour près (25 % si l'écart tourne librement,
100 % s'il est verrouillé), et tours de l'écart par 10 u.t. (0 : elle ne repart pas). Trois graines par lieu.

| foyer calme | repos avant | pendant : cœur (centre ± 2) | pendant : lisière (3 à 6) | pendant : loin | après (20 u.t. plus tard) : cœur |
|---|---|---|---|---|---|
| lieu 14 | 24 % · 1,1 | **100 % · 0,00** | 79 % · 0,7 | 25 % · 1,2 | 50 % · 0,8 |
| lieu 32 | 26 % · 1,0 | **90 % · 0,07** | 54 % · 1,4 | 24 % · 1,3 | 38 % · 0,9 |
| lieu 50 | 24 % · 1,0 | **76 % · 0,16** | 38 % · 1,5 | 25 % · 1,2 | 71 % · 0,4 |
| lieu 80 | 27 % · 1,0 | **75 % · 0,22** | 44 % · 1,6 | 26 % · 1,2 | 73 % · 0,4 |

Sous un foyer qui bat (période 2 ou 10 u.t.) : le cœur n'est d'accord que 26 à 40 % du temps et l'écart tourne presque comme
au repos ; après le foyer, 22 à 27 % : rien ne reste.

- **Au repos : libre.** L'écart tourne, d'accord un quart du temps. Pas métastable par elle-même.
- **Sous un foyer calme, trois régimes coexistent.** Le cœur de l'îlot est verrouillé aux lieux lents (100 % et 90 %, presque
  plus de tours) ; aux lieux rapides il **s'attarde et repart** (75 %, un tour toutes les 50 u.t. environ). La lisière
  s'attarde et repart partout (38 à 79 %, l'écart tourne encore). Loin du foyer, rien ne change. C'est la coexistence d'un
  groupe accordé et d'un groupe libre : le « type chimère », ici **amené par le contexte**.
- **L'îlot verrouillé** compte 8 à 10 voix au lieu lent, 3 à 6 au lieu 32, 1 à 4 aux lieux rapides : le penchant des sections
  26 à 28, vu par les phases.
- **Après le foyer, elle y revient.** Vingt u.t. après le départ du foyer, le cœur est encore d'accord 38 à 73 % du temps, alors
  que l'entrée est retombée. Vérifié dans les champs enregistrés : dans le silence, le rappel pointe le lieu du foyer (voix 14,
  33, 50, 80), l'attachement y est haut (0,35 à 0,72), la saillance y revient (0,10 à 0,41). Ce qu'elle a chéri, elle y retourne ;
  le foyer qui bat, qu'elle ne chérit pas (section 28), ne laisse rien.
- **Le chœur entier ne se synchronise jamais** : cohérence globale 0,09 au repos, 0,11 à 0,14 sous le foyer (max 0,37).

**Paris écrits avant.** L'indice haut au repos et égal au témoin : tenu. Libre au repos : tenu. Cœur verrouillé sous un foyer
calme : vrai aux lieux lents, **faux aux lieux rapides**. Lisière entre les deux : tenu. « Tout redevient libre après » :
**faux**, elle revient à ce qu'elle a chéri.

### Ce que ça veut dire pour la phrase

- **« Métastable » tout court ne tient pas** : au repos la FPS bat comme des voix libres. Ce qui tient : **des synchronisations
  passagères, amenées par le contexte et par ce qu'elle chérit**, qui s'attardent et repartent à la lisière des îlots (et au
  cœur, aux lieux rapides), sans que le chœur se synchronise jamais tout entier. La métastabilité est dans l'attention, pas
  dans le réseau au repos.
- **« De type chimère »** demande la même précision : au repos, le contraste que lit la garde est celui d'un battement ; la
  coexistence accordé / libre apparaît avec le foyer.
- **Non regardé** : les écoutes de textes (les phases n'y sont pas enregistrées) ; le réseau sans la cascade ; d'autres forces
  de foyer. **L'autre mot à gagner**, « homéostasie » au sens fort (la garde défend-elle son bien-être ?), reste à faire.

Sortie : `calib/resonance/resultats/metastable.txt`.

**Correction du 02/01, une heure après (en relisant nos notes avant de mesurer l'homéostasie).** Une partie de ce que cette
section présente comme mesuré aujourd'hui était déjà établie chez nous, et je l'avais perdue en route :
- « au repos, un chœur de voix libres ; sous attention, des îlots cohérents que le contexte désigne et que la mémoire sait
  reformer » : `REGULATION_etat_des_lieux.md`, 20/12, section 1 (cohérence locale de repos 0,639 = 2/π, le niveau de hasard de la
  mesure ; îlot reformé dans le silence, sans entrée) ;
- la référence de repos de la garde est le niveau de hasard de sa mesure, et un indice par communautés sépare la chimère du
  hasard là où σ_Rloc ne le fait pas : `ATTENTION_garde_ce_qu_elle_lit.md`, 26/12.

Mon pari « tout redevient libre après » était donc faux contre nos propres notes. **Ce qui est neuf ici** : l'indice de
Shanahan chiffré contre un témoin de voix libres ; s'attarder et repartir par zone (cœur, lisière, loin) et par lieu ; la part
d'accord qui reste après le foyer. De même, l'habitude de la section 28 (« combien chaque voix bouge d'habitude ») avait déjà
été construite le 21/12 pour l'entrée de G (`REGULATION_etat_des_lieux.md`, section 15) ; la section 28 l'applique à la
nouveauté du geste.

## 30. « Homéostasie » : ce que nos notes disaient déjà, et une lecture de plus (02/01/2027)

**Pourquoi.** Second mot à gagner de la phrase d'Andréa (« … et l'homéostasie du système comme critère de régulation »), et sa
demande du 01/01 : vérifier si la garde mord. Au sens fort, le mot promet une grandeur (ici son bien-être) qu'elle **défend** :
elle sort peu de sa plage quand on la bouscule, elle y revient, et c'est dû à un geste correcteur.

**Ce que nos notes disaient déjà** (relu avant de mesurer) :
- **G et γ sont inertes** : avec ou sans G, même réponse à un trouble, au centième près (`REGULATION_etat_des_lieux.md`, 20/12,
  sections 2 et 3 ; les réparations essayées au banc ont un bénéfice marginal et ne sont pas fusionnées, section 25).
- **Le geste d'attention ne change presque ni le coût ni ce qu'elle chérit** (section 8 de cette note, 27/12) : le coût d'un
  foyer est celui de l'entrée sur les amplitudes.
- **La garde n'a jamais freiné** dans 33 runs, et ne fermerait que si environ deux tiers des voix avaient leurs voisines
  alignées, alors que le geste en désigne 12 à 21 (`ATTENTION_garde_ce_qu_elle_lit.md`, 26/12).
- **Ce qui régule, lentement : l'attachement** (20/12).

**Relecture d'aujourd'hui** (`calib/resonance/homeostasie.py`, rien de relancé) :

1. **La garde, dans les 492 enregistrements faits depuis le 20/12** (runs et écoutes) : elle passe sous 1 dans 58 d'entre eux,
   au pire 0,4 % du temps, valeur la plus basse 0,71. Elle n'est pratiquement jamais sollicitée.
2. **Son bien-être avant, pendant, après un foyer** (repos 0,94 ; trois graines par lieu) :

| | lieu 14 | lieu 32 | lieu 50 | lieu 80 |
|---|---|---|---|---|
| pendant un foyer calme | 0,75 | 0,68 | 0,60 | 0,47 |
| pendant un foyer qui bat (période 2) | 0,82 | 0,81 | 0,78 | 0,69 |
| après un foyer calme (elle y revient dans le silence) | 0,90 | 0,91 | 0,97 | 0,93 |
| après un foyer qui bat (elle ne revient à rien) | 0,89 | 0,89 | 0,95 | 0,94 |

   Tant que l'entrée dure, son bien-être tombe ; il remonte après, pareil qu'elle revienne ou non à quelque chose. L'effort suit
   (273 au repos, 308 à 405 pendant, 264 à 279 après).
3. **Revenir à ce qu'elle a chéri ne lui coûte rien de visible** : écart de −0,01 à +0,02 avec l'après d'un foyer qui bat, sans
   signe constant ; dans la même fenêtre, en rappel contre hors rappel : −0,02 à +0,03. Pari écrit avant (« y revenir lui coûte
   un peu ») : pas vu.
4. **Ce qu'elle chérit suit ce que le foyer lui a coûté** : sur les 12 foyers calmes, bien-être pendant le foyer 0,36 à 0,85,
   attachement au cœur à la fin 0,19 à 0,76, ρ = +0,99. Ce n'est pas une découverte : c'est la règle (`cherished_attach` :
   l'attachement va vers une cible tirée du bien-être), vérifiée en boucle.

### Ce que ça veut dire pour la phrase

- **Pas d'homéostasie au sens fort aujourd'hui.** Son bien-être est **lu**, il **revient** quand l'entrée s'en va, mais rien ne le
  **défend** pendant qu'on la bouscule : G et γ sont inertes, le geste n'y change rien, la garde ne s'applique pas.
- **Ce qui tient** : le bien-être est le **critère de ce qu'elle garde**. Il écrit une valeur là où l'entrée est restée (moins là
  où ça lui a coûté plus), et cette valeur ramène son attention au même endroit dans le silence.
- **En termes de la littérature** (`REFERENCES_litterature.md`, entrées 44 et 45) : sa saillance est une carte de priorité qui
  combine l'entrée, sa nouveauté et une **valeur apprise** ; « ce qu'elle a chéri » s'y appelle historique de sélection, ou
  capture attentionnelle par la valeur.
- **Le chemin vers une vraie défense est déjà noté** (20/12, section 25 de la note de régulation) : il faudrait que l'amplitude
  reçoive un état où une correction puisse s'accumuler. Rien n'est décidé.
- **Non regardé** : un trouble qui dure longtemps ; les écoutes de textes sous cet angle ; la seconde face du bien-être (éteinte).

Sortie : `calib/resonance/resultats/homeostasie.txt`.

## 31. Provoquer la garde : une garde jamais sollicitée, est-ce de l'homéostasie ? (02/01/2027)

**La question d'Andréa** : son équilibre réel serait son identité, défendue par la garde ; si la garde n'est jamais sollicitée,
ce n'est pas qu'elle ne défend pas, c'est que son identité n'est jamais assez mise en danger. Est-ce que ça compte pour de
l'homéostasie ? **Réponse donnée avant de mesurer** : tel quel, c'est de la robustesse par construction ; pour que ça compte, il
faut voir la boucle corriger quand elle est sollicitée. La note du 26/12 le laissait ouvert (« aucun run où la garde freine »,
« l'effet de la garde sur le chœur, avec ou sans frein, n'a pas été mesuré »).

**Le banc** (`run_res.py`, options `SAILLANCE_FORCEE`, `GARDE`, `K0`, en mémoire : le moteur n'est pas touché ; lecture
`calib/resonance/garde_provoquee.py`). Pas d'entrée ; de t = 200 à 260 le geste est forcé à désigner K voix voisines (50 ou 90,
autour de la voix 50) ; geste d'aujourd'hui (K0 = 5) ou quatre fois plus fort (K0 = 20) ; avec la garde, et sans (elle rend
toujours 1). **Témoins** : sans option, le run redonne celui du 28/12, 51 champs sur 51 ; garde présente, ce qu'elle dit est ce
qui est appliqué ; la saillance enregistrée vaut bien 1 sur les voix forcées. **Une seule graine.**

| geste | voix désignées | garde | contraste / repos | ce que dit la garde (part du temps sous 1) | voix verrouillées | cohérence du chœur entier | note de la cloche | bien-être |
|---|---|---|---|---|---|---|---|---|
| repos | | | 0,99 | 1,00 | 0 | 0,09 | 5 | 0,95 |
| foyer calme ordinaire | | oui | 0,98 | 1,00 | 1 | 0,11 | 4 | 0,59 |
| d'aujourd'hui | 50 | oui | 0,92 | 0,99 (8 %) | 13 | 0,24 | 3 | 0,93 |
| d'aujourd'hui | 50 | retirée | 0,92 | 0,99 (10 %) | 13 | 0,28 | 2 | 0,93 |
| d'aujourd'hui | 90 | oui | 0,93 | 0,99 (4 %) | 10 | 0,12 | 4 | 0,91 |
| d'aujourd'hui | 90 | retirée | 0,92 | 0,99 (4 %) | 9 | 0,12 | 4 | 0,87 |
| × 4 | 50 | oui | 0,91 | 0,99 (9 %) | **48** | 0,50 | **1** | 0,92 |
| × 4 | 50 | retirée | 0,91 | 0,99 (9 %) | **48** | 0,50 | **1** | 0,93 |
| × 4 | 90 | oui | 0,66 | **0,51 (82 %)** | **27** | 0,23 | 2 | 0,75 |
| × 4 | 90 | retirée | 0,50 | 0,13 (100 %) | **88** | 0,87 | 1 | 0,86 |

Après la fenêtre (t 280 à 340), dans les huit cas : contraste 0,99, cohérence globale 0,09.

**Paris écrits avant.** (1) « Avec le geste d'aujourd'hui, même 90 voix désignées ne la font pas mordre, ou à peine » : tenu.
(2) « Avec un geste quatre fois plus fort elle mord, et ça protège » : tenu pour 90 voix.

**Ce que ça dit.**
- **Avec le geste d'aujourd'hui, c'est la structure qui protège.** Forcé à désigner 50 ou 90 voix, il n'en verrouille que 9 à
  13 : les rythmes de la cascade sont trop écartés. La garde n'a pas à servir.
- **Quand le danger existe, la boucle corrige.** Geste × 4 et 90 voix : sans la garde, 88 voix verrouillées, un quasi-unisson
  (cohérence globale 0,87) ; avec elle, elle freine 82 % du temps et il n'en reste que 27 (0,23). Le contraste oscille alors
  (0,71 · 0,62 · 0,71 · 0,62 par tranches de 10 u.t.) : ça monte, elle freine, ça retombe, elle relâche. C'est une homéostasie,
  pour ce danger-là.
- **Deux angles morts, vus ici dans une dynamique.** Geste × 4 et 50 voix : 48 voix verrouillées en un bloc, la cloche à sa
  pire note, et la garde dit 0,99 ; avec ou sans elle le run est le même. Et même avec le geste d'aujourd'hui, 50 voix forcées
  mènent la cloche à la note 3 (2 sans la garde) pendant que la garde dit 0,99. **La garde défend contre le quasi-unisson, pas
  la bande de la cloche** (la note du 26/12 l'avait vu sur des états construits).
- **Son bien-être ne voit pas la perte d'identité** : le quasi-unisson est calme (0,86 sans la garde ; 0,75 avec, parce que
  freiner agite). Le bien-être, tel qu'il est compté, est un calme.
- **Le retour est structurel** : après la fenêtre tout revient, avec ou sans garde.

**Pour la phrase d'Andréa.** Une identité robuste par construction, avec un frein de secours qui corrige bien le quasi-unisson
mais que le geste d'aujourd'hui ne peut pas solliciter, et qui ne lit pas ce que lit la cloche.

**Limites.** Une seule graine, un seul centre ; une provocation artificielle (la saillance forcée n'arrive pas par l'entrée) ;
K0 = 20 n'est pas un réglage du moteur. **Ouvert, à Andréa** : les options de la garde du 26/12 (que doit-elle reconnaître ;
doit-elle pouvoir être atteinte par ce que le geste sait produire), auxquelles ce banc ajoute des chiffres, pas un avis.

Sortie : `calib/resonance/resultats/garde_provoquee.txt`.

## 32. Une seconde lecture pour la garde : la cohérence du chœur entier (02/01/2027)

**D'où ça vient.** La section 31 laisse deux angles morts à la garde (une moitié de chœur verrouillée ; la cloche hors bande).
Idée d'Andréa : « la garde gagnerait à défendre la cloche ». Précisée ensemble : pas la cloche telle quelle (elle lit aussi
l'amplitude, que l'entrée monte sans danger ; aujourd'hui elle est seulement lue et notée, aucun veto ne la relie au geste),
mais son côté emballement, la part que le geste fabrique : la cohérence d'ensemble. **Le critère d'Andréa** : un plancher, la
moitié de chœur verrouillée, « et puis c'est tout, sans trop intervenir ».

**La lecture candidate** : R = |moyenne des e^{iθ}| sur la phase que la garde lit déjà. Environ 0,09 pour des voix libres (le
niveau de hasard), et à peu près la part du chœur verrouillée quand un bloc s'accorde.

### Pas 1 : relecture seule de tout ce qui a été enregistré (`calib/resonance/garde_ensemble.py`)

272 runs où la phase est enregistrée ; 263 écoutes et bancs où seules les sorties le sont (lecture sur les sorties, étalonnée
sur les runs : corrélation +0,89 avec R ; 0,48 à 0,50 quand R vaut 0,4 à 0,6).

| | R à l'instant : le plus haut | R lissé sur 2 u.t. : le plus haut |
|---|---|---|
| repos (264 runs) | 0,29 | 0,13 |
| foyer calme (71) | **0,45** | 0,22 |
| foyers qui battent (122), épuisants (29), mobiles (5), qui sautent (3) | 0,31 à 0,41 | 0,17 à 0,19 |
| après le stimulus : silence, rappels (264) | 0,37 | 0,23 |
| écoutes de textes, sur les sorties, par fenêtres de 10 u.t. (263 ; le plus haut : une variante du pont, scène lente et directions voisines) | | 0,27 |
| **provocation : moitié de chœur verrouillée** | descend à 0,42 | **jamais sous 0,49** |
| provocation : quasi-unisson (garde retirée) | | jamais sous 0,85 |

- **Pari écrit avant (« l'attention ordinaire ne dépasse jamais 0,4, même d'un instant ») : faux.** À l'instant, un foyer calme
  ordinaire fait des pointes à 0,45, et la moitié de chœur descend à 0,42 : ça se recouvre.
- **Lissée sur 2 u.t., la marge est large** : tout l'ordinaire reste sous 0,23 (0,27 pour les écoutes), la moitié de chœur ne
  descend pas sous 0,49. Le critère est tenu avec ce lissage : une pointe d'un instant n'est pas un danger.

### Pas 2 : dans le moteur, en mémoire (`run_res.py`, option `GARDE2` ; lecture `calib/resonance/garde_ensemble_boucle.py`)

La garde du moteur, plus un second frein : 1 tant que R lissé < 0,30 (choix fait ici, juste au-dessus de l'ordinaire), 0 à
partir de 0,50 (le plancher d'Andréa), linéaire entre les deux ; la garde rendue est le plus petit des deux. Une graine.

**Témoins, exacts** : un foyer calme ordinaire avec le second frein redonne le run du 28/12, 51 champs sur 51 ; le geste
d'aujourd'hui forcé sur 90 voix, avec le second frein, redonne le même run sans lui, 54 champs sur 54. Le second frein n'y
descend jamais sous 1. *Premier essai, erreur attrapée par le témoin* : un champ différait (la garde, dans les premières
secondes : au départ toutes les phases sont égales, R = 1, et le second frein mordait). Corrigé : il attend la référence de
repos, comme la garde du moteur ; tout a été relancé.

| provocation | garde | R lissé | second frein | voix accordées à leurs voisines | cohérence du bloc désigné | note de la cloche |
|---|---|---|---|---|---|---|
| geste × 4, 50 voix | d'aujourd'hui | 0,50 | | 48 | 0,99 | 1 |
| geste × 4, 50 voix | + second frein (fermé à 0,50) | **0,42** | 0,43 | 48 | 0,83 | 1 |
| geste × 4, 50 voix | + second frein fermé à 0,40 *(ajouté après lecture)* | **0,36** | 0,45 | 44 | 0,71 | 1 |
| geste × 4, 90 voix | d'aujourd'hui | 0,22 | | 27 | 0,14 | 2 |
| geste × 4, 90 voix | + second frein | 0,22 | 0,99 | 27 | 0,14 | 2 |
| geste d'aujourd'hui, 50 voix | d'aujourd'hui | 0,17 | | 13 | 0,35 | 3 |
| geste d'aujourd'hui, 50 voix | + second frein | 0,16 | 0,99 | 14 | 0,28 | 3 |

- **Paris écrits avant, tous deux faux.** « La moitié de chœur ne se verrouille plus » : le second frein ramène R de 0,50 à
  0,42 et desserre le bloc (0,99 → 0,83), mais 48 voix restent accordées à leurs voisines et la cloche reste à sa pire note. Il
  **plafonne**, il ne **défait** pas. « Ça oscillera » : non, ça se pose (écart-type de R lissé 0,012).
- **Pourquoi** (raisonnement, cohérent avec les deux variantes) : un frein en pente, sans mémoire, trouve un équilibre sur sa
  pente. Fermé plus tôt, il se pose plus bas (0,36), mais tant que son seuil de départ reste au-dessus de l'ordinaire (0,30), il
  ne peut pas ramener le geste assez bas pour défaire un bloc forcé.
- **Ce qui déferait** (non essayé) : un frein avec mémoire (il se ferme au plancher et ne rouvre que revenu à l'ordinaire). Ce
  serait alors le régime de la garde d'aujourd'hui sous le quasi-unisson (section 31) : ça monte, elle freine, ça retombe ; la
  cloche s'en porte mieux (note 2), son calme moins bien (0,75).
- **Le plancher est tenu à la lettre** : avec le second frein, elle n'atteint plus la moitié. Et rien d'ordinaire n'est touché.

### Où on en est

- **La lecture est bonne** : lissée sur 2 u.t., elle sépare nettement tout l'ordinaire de la moitié de chœur, et la garde
  d'aujourd'hui ne voit pas cette différence.
- **Les mains restent à décider** (Andréa) : un plafond calme (le frein en pente), un frein à mémoire qui défait en oscillant,
  ou seulement la lecture (« sens, pas mains »), puisque le danger est hors de portée du geste d'aujourd'hui.
- **Limites** : une graine pour le pas 2 ; provocations artificielles ; le seuil 0,30 et le lissage de 2 u.t. sont des choix
  faits ici ; R suppose des phases alignées (un bloc accordé avec un fort gradient de phase se lirait plus bas).
- **Rien n'est changé dans le moteur.**

Sorties : `calib/resonance/resultats/garde_ensemble.txt`, `garde_ensemble_boucle.txt`.

**Correction du 02/01, 15 h 15.** J'avais écrit ici, et dit à Andréa, que l'écoute la plus haute (0,27) était faite « avec un pont
40 fois plus fort ». C'est faux : `sc40v6` veut dire une scène lente (`SCENE = 40`) avec des directions voisines (`VOISINES = 6`) et
sans habitude, une variante du pont essayée les 27 et 28/12. Son entrée n'est pas plus forte que l'ordinaire. Le chiffre ne change
pas ; ce qu'il veut dire, si : la marge est mesurée sur les ponts essayés jusqu'ici, pas sur un pont poussé en force.

## 33. Le côté « gel » de la cloche (02/01/2027)

**Pourquoi.** Les sections 31 et 32 ont regardé un bord de la cloche, l'emballement. Andréa demande de regarder vite l'autre :
le gel. D'après la note du code (`metrics.py`), deux chemins y mènent : la chute d'amplitude, ou l'annulation des voix entre elles
(opposition de phase). Nos notes n'en contiennent aucune étude (relu avant). Relecture seule (`calib/resonance/gel.py`).

**Pari écrit avant** : jamais en usage ; s'il y a un gel quelque part, du côté des entrées très agitées.

**Ce que la relecture donne** (547 enregistrements, runs et écoutes, à partir de t = 60) :

- **La cloche ne passe presque jamais sous sa bande.** Sa valeur la plus basse vaut 0,89 à 1,05 fois le centre dans tous les
  dossiers (la bande commence à 0,74), sauf dans deux écoutes : 0,67 et 0,73, soit la note 4, pendant 7 à 14 u.t.
- **Ces deux écoutes sont une variante du pont** essayée les 27 et 28/12 : une scène lente (`SCENE` = 40 ou 10), des directions
  voisines (`VOISINES` = 6), sans habitude. Ce n'est pas une entrée plus forte : son maximum par mot est plus petit que celui
  d'une écoute ordinaire. C'est sa forme.
- **Le chemin, dans ces deux écoutes : l'amplitude.** La cloche attendue pour des voix indépendantes de même amplitude y tombe
  de 1,16 à 0,65 fois le centre (près de moitié) pendant une trentaine d'u.t., puis revient ; le rapport réel / indépendantes
  reste à 1 : les voix ne s'annulent pas.
- **Dans les 278 runs** : aucun creux sous la bande. Le creux d'amplitude du chœur reste celui du repos (médiane 1,01), sauf
  dans les provocations de la section 31 (0,80 pour le quasi-unisson, 0,90 pour la moitié de chœur).
- **L'annulation entre voix n'est vue nulle part de façon tenue** : réel / indépendantes vaut 0,95 en médiane sur 7784 fenêtres
  de 10 u.t., jamais moins de 0,70.

**Ce que ça dit.** Pari tenu pour l'usage. La différence avec l'autre bord : l'emballement demandait un geste plus fort, hors de
portée aujourd'hui ; le gel, lui, a été frôlé par la **forme de l'entrée**, sans rien forcer. Le geste rapproche les phases, rien
dans le moteur ne les oppose ; c'est par l'amplitude que ce bord est atteignable.

**Non vérifié** : par où l'amplitude baisse sous cette variante du pont (l'enveloppe, qui lit l'écart entre l'attendu et la
sortie, est une piste ; l'amplitude n'est pas enregistrée dans les écoutes). **À surveiller** : ce bord, à chaque nouveau pont.

Sortie : `calib/resonance/resultats/gel.txt`.

## 34. Le « quand » : répond-elle plus fort quand l'allure d'un battement tombe sur le rythme du lieu ? (02/01/2027)

**Le fil.** Une mémoire du rythme servirait peut-être à trois endroits ouverts : la note à contretemps d'Andréa (la moitié de
« revenir compte comme rester » que l'habitude de taille ne fait pas, section 28), la porte qui compte ce qui revient pour
moitié, et son idée pour γ (s'accorder à ce qui est régulier et qui compte). Spéculation de départ : son chœur est déjà une
banque de rythmes ; une entrée qui bat à un rythme pourrait être reconnue par les voix qui battent au même, par résonance (le
principe du modèle de Borisyuk, `REFERENCES_litterature.md` entrée 35).

**Déjà fait, relu avant de mesurer.** La section « le signal dit-il où » (28/12) a cherché cette résonance sur la tenue, avec les
allures 0,4 et 0,2 choisies exprès au pas des voix 32 et 80 : pas de résonance, le meilleur endroit ne se déplace pas avec
l'allure. Je l'avais proposée à Andréa comme neuve. **Ce qui est lu ici en plus**, sur les mêmes 72 runs
(`calib/resonance/resonance_allures.py`, rien de relancé) : la réponse elle-même, et l'accord direct du rythme et de la phase.

**Témoin** : le tableau de la tenue du 28/12 est redonné case pour case.

**Pari écrit avant** : non, nulle part ; l'entrée arrive par l'amplitude, rien ne porte son rythme jusqu'à la phase d'une voix.

**Ce que ça donne.** Périodes propres des lieux au repos : 0,63 · 0,39 · 0,28 · 0,19 u.t. Trois cases où l'allure tombe sur le
rythme du lieu : (14 ; 0,6), (32 ; 0,4), (80 ; 0,2). Pour chaque mesure, ce qui reste une fois ôtés l'effet du lieu et celui de
l'allure, lu à ces trois cases, contre l'écart type de tous les restes :

| mesure (cœur du foyer, trois graines) | reste aux trois cases accordées | écart type de tous les restes |
|---|---|---|
| amplitude moyenne / repos | +0,01 · 0,00 · +0,01 | 0,01 |
| battement de l'amplitude | −0,01 · +0,03 · +0,04 | 0,02 |
| surprise de soi / repos | +0,06 · −0,02 · −0,13 | 0,07 |
| son bien-être | +0,01 · −0,03 · −0,02 | 0,02 |
| la tenue (%) | −3,7 · −0,5 · −1,6 | 4,4 |

- **Pas de résonance, sur aucune mesure.** Pari tenu.
- **Pas d'accord direct.** La phase du cœur ne se cale pas sur l'horloge du battement : 0,07 à 0,14 aux cases accordées, contre
  0,04 à 0,07 au repos, et jusqu'à 0,15 pour une horloge fausse de période voisine. C'est ce que donne une fréquence proche,
  sans lien ; un vrai calage donnerait près de 1.
- **Le fait le plus net** : le déplacement du rythme pendant le foyer est le même pour les cinq allures, au centième
  (−0,06 · −0,08 · −0,11 · −0,16 cycle par u.t. selon le lieu). **L'allure de l'entrée ne laisse aucune trace dans le rythme des
  voix.** L'entrée passe par l'amplitude, qui en fait une moyenne ; son corps sent le battement (l'amplitude bat, 0,52 à 0,84),
  ses rythmes non.
- En passant : l'allure 0,2 (deux pas de temps) coûte le plus partout (bien-être 0,46 à 0,62). À lire avec prudence, c'est la
  limite du pas.

**Ce que ça veut dire pour le « quand ».** La banque de rythmes existe, mais aucune porte ne va de l'entrée à la phase : le
moment d'une entrée est effacé avant d'atteindre ce qui, chez elle, tient le temps. Une mémoire du rythme demanderait l'un ou
l'autre, **à décider par Andréa, rien n'est essayé** : (1) une porte de l'entrée vers la phase (les changements de l'entrée
poussent un peu la phase des voix qui la reçoivent : c'est ainsi que l'accord se fait dans Large et Jones 1999 et Lakatos et
al. 2008, entrées 41 et 42 ; la voix au bon rythme serait poussée toujours au même moment, les autres au hasard) ; (2) une
mémoire, par voix, de ses intervalles habituels, du côté de la lecture, sans résonance.

Sortie : `calib/resonance/resultats/resonance_allures.txt`.

## Ce que ça dit, pour la question

- **Son corps met déjà de lui dans le « combien », selon le « où »** : même entrée, même porte, et de 0,22 à 0,76 retenu.
- **Mais par une règle que personne n'a choisie** : le rythme des voix du lieu, à travers une convention de comptage de l'effort. Sa
  mémoire penche aujourd'hui vers ses voix lentes. C'est peut-être juste (ce qui tombe sur le lent bouscule moins), peut-être un
  artefact ; c'est à Andréa de le dire.
- **La tenue de son corps, elle, n'arrive pas jusqu'à sa mémoire.** Elle existe (par paires, stables), le geste la sent (le facteur
  `|Z|`), mais rien ne la porte de là vers ce qu'elle chérit. Pour qu'elle puisse « mettre d'elle dans le où » par ce chemin, il
  faudrait un fil qui n'existe pas encore : c'est la troisième réparation de la porte, toujours non écrite.
- **La seconde face du bien-être est ce fil** (section 6) : allumée, la tenue de ses voix compte dans w, et l'effet est fort
  (0,32 → 0,90). Mais telle qu'elle est écrite elle fait compter aussi un foyer épuisant, et elle inverse le penchant (vers les voix
  rapides) au lieu de l'effacer.
- Le test « une autre aurait-elle gardé la même chose ? » : un seul point ici, à lieu égal (centre 14), deux graines : 0,64 et 0,76.
  Deux graines ne sont pas deux histoires ; à faire proprement un jour (même graine, deux passés).

## Limites

- Un seul foyer (gain 0,5, largeur 6, 60 u.t.). Un texte par le pont désigne des voix éparses, à l'échelle 0,25, et la remue bien
  moins (activité +4 %) : la pente « rythme → m » y est sans doute plus faible. Pas regardé.
- Le lieu tenu / dispersé : trois graines, un lieu de chaque. Le balayage : une seule graine (les six runs des trois graines vont dans
  le même sens).
- Dans ce moteur le rythme croît le long du chœur (cascade) : lieu et rythme sont liés par construction. L'accrochage n'a été séparé
  du rythme que par une droite, sur huit points.
- La tenue est lue à l'échelle des paires voisines ; le lieu, à l'échelle de 15 voix. Un foyer étroit (2–3 voix) posé sur une paire
  accrochée serait le banc le plus direct ; pas fait.

## Rien n'est décidé

Quatre questions ouvertes, sans urgence : (1) le penchant vers les voix lentes est-il voulu ? (2) si non, quelle addition pour
l'activité qui nourrit w (par pas, par période propre, chaque voix relative à elle-même) ; la troisième est celle des scores par voix
de la note de régulation (section 17) ; regardé hors moteur en section 7 : aucune ne fait mieux que le compte actuel, avis = ne pas
le changer ; (3) par quel fil la tenue de son corps pourrait compter dans ce qui fait un îlot, sans perdre
l'ancrage au monde ; (4) ce que la seconde face devrait demander de plus pour rester fidèle à « un effort qui dure devient
souffrance » (une durée, le verdict, une tenue qui ne soit pas acquise par défaut : section 8) : à décider par Andréa, rien n'est
écrit.
