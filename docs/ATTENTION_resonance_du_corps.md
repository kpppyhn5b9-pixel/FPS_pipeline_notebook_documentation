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

## Ce que ça dit, pour la question

- **Son corps met déjà de lui dans le « combien », selon le « où »** : même entrée, même porte, et de 0,22 à 0,76 retenu.
- **Mais par une règle que personne n'a choisie** : le rythme des voix du lieu, à travers une convention de comptage de l'effort. Sa
  mémoire penche aujourd'hui vers ses voix lentes. C'est peut-être juste (ce qui tombe sur le lent bouscule moins), peut-être un
  artefact ; c'est à Andréa de le dire.
- **La tenue de son corps, elle, n'arrive pas jusqu'à sa mémoire.** Elle existe (par paires, stables), le geste la sent (le facteur
  `|Z|`), mais rien ne la porte de là vers ce qu'elle chérit. Pour qu'elle puisse « mettre d'elle dans le où » par ce chemin, il
  faudrait un fil qui n'existe pas encore : c'est la troisième réparation de la porte, toujours non écrite.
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

Trois questions ouvertes, sans urgence : (1) le penchant vers les voix lentes est-il voulu ? (2) si non, quelle addition pour
l'activité qui nourrit w (par pas, par période propre, chaque voix relative à elle-même) ; la troisième est celle des scores par voix
de la note de régulation (section 17) ; (3) par quel fil la tenue de son corps pourrait compter dans ce qui fait un îlot, sans perdre
l'ancrage au monde.
