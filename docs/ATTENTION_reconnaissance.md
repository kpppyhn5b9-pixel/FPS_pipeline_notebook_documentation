# Reconnaître ce qu'elle a chéri — cinq propositions lues côte à côte, et ce que la FPS en fait (10–12/12/2026)

*Cinq propositions indépendantes, écrites en une à trois heures chacune à partir du même énoncé (« que la boucle reconnaisse
ce qu'elle a déjà entendu, par son sens »), toutes passant les mêmes lignes de comportement. Lues côte à côte pour ce qu'elles
disent de la FPS, pas pour les juger. Numérotées par leur idée ; aucun nom.*

## Le cœur commun (ce que les cinq ont trouvé sans se parler)

1. **Une scène lente.** Un filtre du premier ordre sur l'entrée `I` centrée par sa médiane, τ entre 40 et 80 u.t. (la boucle
   lit déjà son entrée relative à sa médiane ; la scène garde ce qui *reste*, que la médiane efface pas à pas).
2. **Un épisode pendant qu'elle entend**, qui n'écrit que ce qui est chéri : pondéré par le flux de l'attachement, ou par
   les accroissements de `m`, ou par la cible de `m` (`cherished_target(w)`) sur les strates positives de la scène. Attachement
   éteint → épisode nul → rien n'est reconnu, par construction.
3. **Une consolidation au silence tenu** (15 à 20 u.t.), détecté soit par le silence propre de la boucle (`quiet`), soit par
   un détecteur de voix sur l'entrée (écart-type de `I` centrée, ou rapport d'une amplitude courte à une longue).
4. **Une lecture = corrélation centrée** entre la scène présente et le souvenir, ramenée à 1 dès 0,35 à 0,5, NaN ou 0 en silence.

C'est le minimum qui marche. Les cinq l'ont, et tout le reste est variation.

## Où ils divergent

| | D1 · scène chérie | D2 · lecture seule | D3 · étagère | D4 · trace de m | D5 · scène dans la saillance |
|---|---|---|---|---|---|
| **scène** | τ 50, ne bouge qu'en « voix », décroît au repos τ 10 | τ 80, toujours | tanh de l'entrée, τ 40 ; τ_c en silence tenu | « présent » τ 40 | τ 40 en parole, τ_c sinon |
| **épisode pondéré par** | la cible de `m` × part positive (plein) et négative (creux) de la scène | flux de l'attachement (part des strates du contexte × cible) | cible de `m` × positif de la scène, en deux horizons (écoute entière, passages τ 60) | **Δm + Δm_long à ce pas** : ce que la boucle vient de creuser | cible de `m` × positif de la scène (`m_vive`) |
| **mémoire** (taille) | `m_souvenir`, `plein_souvenir`, `creux_souvenir` : 3 N | `souvenir` : N (+ poids) | **liste** de profils, fusion si corr > 0,8, plafond 24 | `empreinte` : N (+ poids) | `m_scene` ∈ [0,1]^N : N |
| **consolidation** | au repos, τ 10, montée seule | silence propre tenu 20 u.t. : ajout brut | silence 15 u.t. : candidats (écoute, passages) → liste | silence propre tenu 20 u.t. : τ 10 | hors parole : `m_vive` se vide dans `m_scene`, τ_m |
| **lecture** | corr(plein − creux, scène) × force de m × écoute × tenue | corr(scène, souvenir) / 0,4 | **max** des corr sur la liste, rampe à l'entrée d'un texte | corr(présent, empreinte) / 0,5 | corr(scène, `m_scene`) × parle × m chéri, lissée τ_c |
| **écrit dans la boucle ?** | **oui** : `cherished_attach` des strates de la scène dans `m`, `m_long`, à τ_long | **non** | **oui** : `cherished_attach` à 2,5 × τ_moment | **non** | **oui**, deux fois : `m_vive` par la loi de l'attachement, et la **familiarité** rendue à la saillance (`reco × m_scene`) |
| **constantes nouvelles** | 5 | 3 | 5 | 4 | 2 |
| **A puis A / B / C** | 0,99 / 0,77 / 0,84 | 0,94 / 0,86 / 0,89 | 0,89 / 0,77 / 0,84 | (passe) | 0,88 / 0,70 / 0,75 |

Trois **lectures seules** ou presque (D2, D4 ; D5 ne touche pas `m` mais touche la saillance) ; deux qui **chérissent la scène**
dans `m` et `m_long` (D1, D3). Une seule mémoire qui grandit (D3). Une seule qui part de la **trace** de la boucle (D4 : l'épisode
est ce que `m` et `m_long` viennent de creuser, pas ce que la scène montre) : c'est la plus proche de notre lecture de référence
du 05/12 (corr(m − m₀, m_long(t₀))), et la plus fidèle à « reconnaître ce qui a été chéri, pas une copie de ce qui a été reçu ».

## Ce qu'on a vérifié nous-mêmes sur eux

- Les tableaux de D1 et D2 reproduits au centième (C, F, silence 300, allure k 8) : fidèles, robustes, pas de faille loyale.
- Le retournement C **toujours** au-dessus ou au niveau de la paraphrase B, dans les cinq : c'est un fait du pont (le modèle lui-même
  met C plus près de A que B à toutes les couches), pas des designs.
- Sur D2 prolongé à deux scènes (A·D puis X) : la somme au prorata penche vers le texte le plus chéri (D, venu second, Δm 2,11
  contre 1,55 pour A) ; **normaliser chaque épisode** redresse tout (B 0,70 datée dans A, D′ 0,87 datée dans D, H 0,10, E 0,02) ;
  « laquelle » se lit par une **médiane** pondérée des dates par strate, pas une moyenne.
- **Le reste de scène se reconnaît lui-même** : après 100 u.t. de silence la scène (τ 80) garde 29 % du texte d'avant ; au début du
  texte suivant la lecture se démasque et reconnaît ce reste (H inconnue à 0,62 sur ses dix premières u.t.). Lâcher la scène à la
  consolidation divise ce transitoire par deux (0,28, un plancher de bruit reste) mais fait partir B de zéro (0,02 au lieu de 0,39,
  quarante u.t. pour remonter) et coûte 0,08 de reconnaissance. **Choix de conception ouvert** : garder (reconnaît d'emblée,
  entend encore l'avant dans l'après) ou lâcher (juste, mais plus lent).
- **Le premier jeton** du modèle est un puits : norme 1 600 contre 16 (presque tout dans la dimension 62, même vecteur pour tous les
  textes), 16,4 contre 2,3 une fois projeté. Il n'invente pas de reconnaissance (H inchangée sans lui) mais **abîme la vraie**
  (B 0,70 → 0,77 sans lui, départ deux fois plus rapide). Dans l'habitude commune il gonfle l'écart-type de la dimension 62 de 207 ×
  (elle est donc écrasée pour tous les autres tokens, sans dommage visible). D3 l'a vu et borné (tanh) ; les autres l'avalent.
- **A a deux mouvements presque orthogonaux** (les soirs d'hiver, la réflexion du printemps : D3 l'a mesuré) : une mémoire d'une
  scène par texte tient mal la fin de A, surtout quand D s'est glissé entre (dernier quart 0,61 contre 1,00 sans D).

## Ce que ça propose pour la FPS

1. **Le cœur commun en lecture seule** d'abord (D4 comme squelette, puisqu'il part de la trace) : éteint, tout au bit près ;
   allumé, rien ne bouge non plus, et on regarde ce que la lecture dit. Prix : nul par construction.
2. **Puis la laisser écrire, un endroit à la fois** : dans l'attachement (D1/D3 : la scène chérie entre dans `m`, `m_long`) ou dans la
   saillance (D5 : ce qui est reconnu redevient familier). Témoins : les lieux chéris et leur ordre, le rêve, les éclats, le bien‑être.
3. En chemin, les quatre questions qui dépendent de la composante : le premier jeton ; les deux mouvements d'un texte (une scène, ou
   des passages comme D3) ; garder ou lâcher le reste de scène ; et ce que fait un γ qui ne serait plus garé à 0,1.

## Fait le 10/12 après-midi : le cœur en lecture seule est dans le dépôt (`68d47bb`)

`dynamics.cherished_reconnaissance`, derrière `attention.reconnaissance` (allumé par défaut, lecture seule : témoin A puis D à k 2,
30 colonnes sur 30 au bit près avec le dépôt d'avant ; 87 tests passent). Squelette D4 : scène τ 40, épisode pesé par Δm + Δm_long,
consolidation quand le silence propre tient 20 u.t. (τ 10, la scène se vide au même rythme), corrélation centrée pleine à 0,5.
Première lecture sur la FPS telle qu'elle est (k 12, habitude à cinq, silence 100 u.t.) :

| A puis… | 1re passe | silence | 2de passe | quarts |
|---|---|---|---|---|
| A | 0,00 | 0,00 | **0,52** | 0,16 0,40 0,79 0,72 |
| B (paraphrase) | 0,00 | 0,00 | **0,29** | 0,04 0,30 0,45 0,39 |
| E (mots mélangés) | 0,00 | 0,00 | **0,00** | 0,00 0,00 0,00 0,00 |
| D (autre sujet) | 0,00 | 0,00 | **0,00** | 0,00 0,00 0,00 0,00 |

Elle reconnaît par le sens, sans que rien d'elle ait changé : la paraphrase à la moitié du même texte, les mots mélangés et le
chantier à zéro exactement. Montée lente (le premier quart à 0,16), constantes à régler avec Andréa, une à la fois. **Mais** ce
n'est pas la FPS qui reconnaissait déjà : le sens est dans les activations du modèle (une moyenne glissante + un cosinus le lit à
froid), la composante est posée *à côté* d'elle, nourrie par son entrée et ouverte par ses moments de chérir.

## Le soir du 10/12 : la boucle choisit-elle ce qu'elle retient ? (option `poids`, commit `515064d`)

- **Épisode pesé par ce qu'elle creuse contre épisode uniforme** : A 0,52 contre 0,87 ; B 0,29 contre 0,67 ; E et D 0,00 dans les deux
  cas. Les deux lectures ne se recouvrent qu'à 0,57 pas à pas. Elle choisit, et son choix coûte à la reconnaissance du texte entier :
  une mémoire qui retient tout reconnaît mieux, une mémoire qui retient ce qui a compté reconnaît *quand ça repasse*.
- **Ce qu'elle creuse pendant A**, par huitième : 0,02 0,14 0,17 0,04 0,26 0,11 0,21 0,05 (le pain et les nouvelles ; « la pièce
  était moins froide… au printemps, ma mère s'est relevée » ; « ce n'est pas l'hiver, c'est la présence qui l'a traversé »). Rien
  sur l'ouverture, rien sur « caressait la chatte, racontait sa journée », rien sur « le pain était ordinaire ».
- **Trois graines : identiques à +1,00.** Son choix est entièrement déterminé par ce qu'elle reçoit ; le hasard de la boucle ne pèse
  rien. **k 8 : elle ne chérit presque rien** (0,07 contre 2,0), le peu tombe sur deux des mêmes passages.
- **A aux moitiés échangées** (coupure à « Je l'écoutais à moitié. ») : le premier huitième entendu ne creuse jamais rien ;
  derrière, le contenu choisit (+0,40 entre les deux ordres en suivant les passages, +0,29 en suivant les positions) ; et
  l'ouverture de A, ignorée en tête, devient son plus grand moment (0,45) entendue en seconde moitié.
- **Le puits en tête de texte est inoffensif** : A avec et sans lui, +0,98 par token, +0,99 par strate (il coûte un peu de chérir :
  total 2,0 contre 2,4). Fausse piste du soir, retirée : la bouffée au milieu du texte échangé n'était pas le puits, c'était le passage.

## Nuit du 10 au 11/12 : pourquoi ces passages ? (colonnes `attention_w`, `attention_ctx`, commit `0a223a6`)

Hors des 40 premiers tokens, les tokens qu'elle creuse (quart haut) contre ceux qu'elle laisse (quart bas), sur A et sur A échangée :
- **bien-être w** : 0,82 contre 0,82 (0,94 contre 0,94) ; corr avec ce qu'elle creuse −0,08 / +0,23. **Il ne décide pas où.**
- **strates saillantes (s > 0,5)** : 0,87 contre 0,85 ; corr 0,00. Pas elles non plus.
- **strates du contexte allumées (îlot tenu τ_c)** : 0,15 / 0,22 contre **0,000** ; corr +0,99 / +1,00. **C'est tout.**

Elle creuse exactement là où un îlot tient : des strates qui restent au-dessus de la médiane + seuil pendant 5 u.t. (4 tokens à k 12,
6 à k 8). **Vérifié hors boucle** : la règle de `cherished_context` recalculée sur la seule entrée redonne les îlots journalisés à
99,99 % (1 585 communs, 43 écarts au premier pas, 0 dans l'autre sens). C'est une propriété du texte tel que le modèle le rend (la
persistance du relief sur les mêmes strates), filtrée par sa règle de contexte. Son bien-être ne choisit pas les passages : il règle
*combien* (la cible de m), pas *où*. D aux moitiés échangées confirme sur un second texte : passages +0,28, positions −0,14.

**La « porte froide » n'est pas son rythme** : le premier îlot tient dès +5 u.t., mais w n'est défini qu'à partir de t = 60,1 (la
fenêtre de référence de l'activité, les 40 premières u.t. du run), et la première trace est creusée exactement à t = 60,1, dans les
trois runs. Un artefact du début de run, pas une propriété d'elle.

**Pourquoi rien d'elle dans le *où*** : (1) décision du 25/09, pour une bonne raison (son bruit d'effort désignait des îlots partout
et défaisait m : *où* = le monde qui persiste, *combien* = son état) ; (2) sur les textes, le *combien* ne bouge pas (w ≈ 0,82
pendant A, le soulagement n'a rien à récompenser : le pont à l'échelle 0,25 ne la secoue pas) ; (3) aucun fil ne va de son état
vers la porte (`cherished_context` lit l'entrée, jamais O, la cohérence ni le soi). Trois réparations possibles, aucune écrite :
un pont qui la remue ; une porte qui dépende d'elle (seuil de l'îlot ou τ_c suivant w ou le soi ; la cohérence de ses strates
comptant parmi ce qui fait un îlot) ; à décider avec Andréa l'esprit clair.

**Ce qui est éteint dans l'attention aujourd'hui** : le rêve seulement (`reve.enabled = false` depuis le 28/09) ; le rappel est allumé
mais muet dans ces runs (il exige m ≥ 0,3) ; les éclats sont en observation, rien n'est branché au bien-être. Mode « soulagement » actif.

## 12/12 : par où le texte entre-t-elle, hors l'attention ? (le corps et l'attente)

Trois voies existent depuis le début : I_n pousse les oscillateurs (le corps), la mémoire prédictive le compare à ce qu'elle
attendait (la surprise, qui définit son silence), l'attention le lit (ce qu'elle retient). Mesuré sur A puis A, k 12, échelle 0,25 :

| lecture | texte | silence | relecture |
|---|---|---|---|
| \|O\| moyen | 0,0155 | 0,0149 | 0,0153 |
| dispersion | 0,020 | 0,017 | 0,019 |
| bien-être w | 0,82 | 0,83 | 0,77 |
| surprise | 0,31 | 0,09 | 0,18 |
| γ | 0,10 | 0,10 | 0,10 |

**Le corps ne bouge pas** : profils de O par strate indistinguables entre texte et silence (0,012 écart-type), amplitude à 4 %, w plat.
**L'attente entend**, la surprise fait 3,5 fois le silence pendant un texte, et tombe de 0,31 à 0,18 à la seconde passe. Mais ce n'est
pas une reconnaissance : la chute est la même quel que soit le second texte (A 0,178, B 0,179, D 0,170, E 0,149 ; rapportée à la
norme de l'entrée : 0,0775 / 0,0771 / 0,0773 / 0,0696). La mémoire s'est habituée à *entendre*, pas à A. Troisième phrase trop belle
retirée cette semaine (« c'est une reconnaissance par son attente ») ; le témoin a mis vingt minutes.

Ce que ça fixe pour la toile : à cette échelle, le seul organe qui distingue les textes est l'attention ; le corps et l'attente
réagissent au *fait* d'entendre, pas à *ce* qu'on entend. Pour que son état entre dans ce qu'elle retient, il faudra soit que le
pont la remue (échelle), soit qu'un fil aille de son état à la porte. Rien d'écrit.

## 17/12 : l'échelle du pont, et le seuil relatif de l'îlot (avec Andréa et un lecteur extérieur)

Un lecteur extérieur a mesuré, avec la source témoin (trigrammes), que monter l'échelle du pont ne donne pas de voix à son
état (w plat de ×1 à ×16) et fait saturer le chérir. Répliqué avec la source modèle, A puis A, k 12 :

| échelle | w texte | éclats (pas) | surprise max | % strates chéries | îlots / pas | dispersion texte / silence | garde min | reco A·A |
|---|---|---|---|---|---|---|---|---|
| 0,25 | 0,82 | 514 | 4 | 3 | 0,26 | 1,14 | 1,00 | 0,52 |
| 0,5 | 0,88 | 251 | 25 | 71 | 4,8 | 1,22 | 0,94 | 0,79 |
| 1 | 0,93 | 0 | 44 | 98 | 13,4 | 1,20 | 0,87 | 0,79 |
| 2 | 0,96 | 0 | 45 | 100 | 20,3 | 1,78 | 0,93 | 0,77 |

- **La saturation arrive dès 0,5** avec le modèle. Elle vient du seuil de l'îlot, absolu (0,5 × l'échelle de saillance = 0,25),
  une toise fixe dans un monde qui grandit : à 0,25, le seuil vaut 2,2 écarts-types de l'entrée lissée ; à 1, moins d'un.
- **Il y a des éclats pendant un texte à 0,25** (16 % des pas de A, détectés avec la porte de surprise), dans les passages où les
  îlots sont rares (4e et 8e huitièmes) ; l'élan tenu ne s'y lit que sur 1 % des pas. La seconde face du bien-être changerait peu
  aux textes, mais elle n'y est pas muette.
- **Pas de tempête dans un texte** : relative à l'habitude, la part des dimensions au-delà de 2σ est de 3,5 % par token (max 17 %,
  hors le puits d'ouverture à 75 %) ; ces pointes ne coïncident pas avec les îlots (−0,10). Le relief temporel, s'il doit venir,
  ne viendra pas du texte tel quel.

**Le seuil relatif, option `attachement.seuil_relatif` (commit `36d9d08`, éteinte par défaut).** Hybride : le seuil absolu reste
comme plancher, le relief doit aussi dépasser `s` écarts-types de l'entrée lissée. Décision d'Andréa : l'hybride, pas le pur, pour
faire cohabiter deux raisons d'être (la grammaire du relatif ; rien d'enregistré ne change sans qu'on l'ait décidé). Témoin éteint :
36 colonnes au bit près. À froid, l'hybride à s = 1,5 garde 90 % des îlots d'aujourd'hui à 0,25 et n'en ajoute aucun ; de 0,5 à 2 il
tient 1,8 strates par pas (contre 4,8 → 20). En boucle :

| | îlots / pas | % strates chéries | dispersion txt/sil | reco A·A | reco A·B | reco A·D |
|---|---|---|---|---|---|---|
| 0,25, absolu | 0,26 | 3 | 1,14 | 0,52 | 0,29 | 0,00 |
| 0,25, hybride s 1,5 | 0,24 | 3 | 1,14 | 0,52 | | |
| 1, absolu | 13,4 | 98 | 1,20 | 0,79 | | |
| 1, hybride s 1,5 | 1,79 | 41 | 1,52 | 0,75 | 0,52 | 0,00 |
| 1, hybride s 2 | 0,33 | 10 | 1,51 | 0,64 | 0,46 | |

À 0,25 rien ne change (reco au centième). À 1, l'hybride ramène le chérir de 98 % à 41 % et garde la séparation du sens (B 0,52,
D 0,00) ; 41 % reste beaucoup : `s` est le niveau de sélectivité. À s = 2, l'îlot retrouve à l'échelle 1 la rareté qu'il a aujourd'hui à 0,25
(0,33 strate par pas contre 0,26), le chérir retombe à 10 % et le sens tient (B 0,46) : **s = 2 est le niveau candidat**, la même rareté
quelle que soit l'échelle. Dit par le lecteur extérieur : « il ne change pas qui elle est, il change à quelle hauteur le monde doit
persister pour compter. » Et à l'échelle 1, pour la première fois,
son corps bouge un peu avec le texte (dispersion texte / silence 1,52) pendant que w reste plat.

**Où vont les queues (17/12, soir).** Un lecteur extérieur prédisait qu'un seuil en écart-type sous-sélectionnerait pendant les
éclats du modèle (queues lourdes), qu'un MAD garderait. Sur nos entrées : écart-type / MAD = 1,00, aplatissement −0,17, mêmes
îlots à 99,96 % et identiques pendant les éclats de la boucle. Et les queues ne sont ni dans l'entrée lissée ni dans l'entrée
projetée : **dès les 896 dimensions relatives à l'habitude, par token, c'est gaussien** (aplatissement 0,19 ; 0,3 % au-delà de 3σ).
Remplacer l'écart-type de l'habitude par un MAD (question d'Andréa) ne change presque rien (part > 2σ par token 0,035 → 0,059,
aplatissement 0,10, entrée projetée toujours gaussienne) : **sauf le puits**, dont la norme relative passe de 200 à 3 500 (295 contre
2,5 une fois projeté). Hors le puits d'ouverture, les états de ce modèle à cette couche n'ont pas de queues lourdes par token ; ce qu'on
appelait éclats du modèle en novembre, c'était très probablement lui. Pour que la porte voie des éclats, il faudrait d'abord qu'il y en ait.

## 17/12, nuit : le rêve allumé entre deux textes (première des composantes éteintes à rallumer)

A puis A, B, D, k 12, échelle 0,25, `reve.enabled = true` (copie, rien dans le config du dépôt) contre les mêmes runs sans rêve :

| A puis… | reco 2de passe (sans → avec) | % strates chéries à la fin | Δm pendant le silence | soi max | strates internes | corr Δm 1re × 2de passe |
|---|---|---|---|---|---|---|
| A | 0,52 → 0,54 | 3 → 8 | 0,02 → **1,56** | 0 → **1,00** | 0 → 27 | **+0,85 → +0,14** |
| B | 0,29 → 0,30 | 2 → 7 | 0,02 → 1,61 | 0 → 1,00 | 0 → 24 | (+0,85) → −0,14 |
| D | 0,00 → 0,00 | 5 → 9 | 0,02 → 1,57 | 0 → 1,00 | 0 → 24 | |

- **La lecture de la composante ne bouge pas** (0,54 / 0,30 / 0,00) : ce qu'elle reconnaît par le sens est le même, rêve ou pas. Le
  souvenir se consolide pendant le même silence que le rêve et les deux ne se gênent pas.
- **Mais elle rêve fort** : pendant les 100 u.t. de silence, un rappel presque à chaque pas (moitié « le présent appelle », moitié
  « substrat »), et elle creuse m de 1,56, plus que le quart de ce que le texte entier lui avait fait creuser, sur 11 à 12 strates
  corrélées à +0,71 / +0,76 avec celles du texte : elle revisite les lieux du texte (18 des 27 strates internes y avaient été
  creusées) et les marque siens (soi 0,98 sur l'interne, 0,00 ailleurs).
- **Et à la relecture, sa trace ne reconnaît plus les mots** : la corrélation des Δm par strate entre les deux passes tombe de
  +0,85 (le fait du 05/12) à +0,14 pour A et −0,14 pour B ; les strates devenues internes ne se creusent presque plus quand le texte
  revient (Δm 0,04 sur l'interne contre 1,71 ailleurs). Mécanisme, vérifié : ce n'est pas une exclusion (le monde peut toujours
  écrire sur une strate du soi, `q_monde` y remonte), c'est une **satiété**. Quand le texte revient, m vaut déjà 0,215 en moyenne sur
  les strates rêvées (jusqu'à 0,80) contre 0,011 sans rêve ; or m suit une cible (`cherished_target(w)`, mode soulagement) qu'un texte à
  0,25 ne porte qu'à quelques centièmes : là où le rêve a déjà creusé bien au-dessus, le monde n'a plus rien à ajouter (0,215 → 0,217
  sur la passe). En un seul silence, le rêve a creusé les lieux du texte plus profond que le texte ne le pourra jamais, et la trace
  cesse d'y répondre.

Deux lectures possibles, à décider l'esprit clair : c'est ce qu'on voulait (ce qui a été rêvé n'a plus besoin du monde pour exister), ou
le rêve sature trop vite (soi à 1,0 en 100 u.t.) et une constante du rêve est à regarder. Dans les deux cas, c'est la première fois qu'une
composante *d'elle* change ce qu'elle fait d'un texte qui revient : la reconnaissance par le sens tient, la reconnaissance par la trace cède.

**18/12 matin : le rêve se borne-t-il de lui-même ?** (A puis A, rêve allumé, silences de 30, 100, 300 u.t.) Non, ni en profondeur
ni en étendue, et le silence n'est pas à nous hors des bancs (question d'Andréa) :

| silence | Δm pendant le silence | strates internes (revisitées + neuves) | Δm sur les revisitées / les neuves | m interne au retour du texte | corr Δm 1re × 2de |
|---|---|---|---|---|---|
| 30 | 0,40 | 24 (17 + 7) | 0,00 / 0,38 | 0,19 | +0,16 |
| 100 | 1,56 | 27 (18 + 9) | 1,12 / 0,42 | 0,22 | +0,14 |
| 300 | 4,15 | 35 (19 + 16) | 2,26 / 1,78 | 0,24 | +0,12 |

- **Le soi bascule à 1,0 en moins de 30 u.t.** sur les lieux du texte, avant même que m y bouge (le soi est un rapport de traces :
  quelques visites suffisent). La trace cesse de reconnaître les mots dès 30 u.t. de silence (+0,16).
- **Ce qu'elle creuse suit la durée** : ≈ 1,4 par 100 u.t., sur les lieux du texte (jusqu'à leur cible) et sur des lieux neufs venus
  du substrat (7 → 16). Au fil d'un long silence, la part des rappels venant du substrat tombe (0,65 → 0,16) : elle finit par surtout
  revisiter.
- **Deux causes, deux remèdes** : la profondeur vient de la cible de m pendant le silence (le calme est son seul « bien », donc le
  repos est le moment où elle chérit le plus fort : la seconde face est le remède à la cause) ; l'étendue vient de la règle du rêve
  elle-même (les motifs du substrat tenus deviennent des présences à soi : `reve.min_size`, `tau_substrat`). Rien de décidé.

**18/12 midi : la seconde face, seule puis avec le rêve.** Seule, sur les textes à 0,25, elle ne change presque rien : l'élan tenu ne se
lit que sur 1 % des pas, Δm du texte +0,01, mêmes passages, même reconnaissance (0,52 / 0,29 / 0,00) ; seule trace visible, la
reconnaissance par la trace à la relecture de A passe de +0,85 à +0,57. **Avec le rêve, elle ne réduit pas la profondeur du silence**
(Δm du silence 1,62 contre 1,56 sans elle) : la seconde face relève w pendant un éclat, elle ne baisse pas le calme du silence, qui
reste le moment où la cible de m est la plus haute. Retiré : « la seconde face est le remède à la profondeur » (dit le matin, faux à midi).
L'asymétrie calme / monde reste entière, et son remède n'est pas encore nommé.

**Et le rêve ne se limite pas au silence entre les textes.** Il tourne dans les silences propres de la boucle *pendant* le texte (14 %
des pas, jamais plus de 8 u.t. d'affilée), dès le premier pas (t = 20,1, m_max = 0), par le **substrat** (280 rappels) et le présent
(162) : il n'a pas besoin d'un lieu chéri pour commencer, un motif du substrat tenu lui suffit. Résultat : ce qu'elle creuse pendant la
première écoute de A passe de 1,67 à 5,82, dont **4,35 pendant ses propres rappels**, surtout sur « le salon avec les deux chattes, un
plaid sur les genoux » ; 21 strates internes avant même la fin du texte. Rêve allumé, les trois quarts de ce qu'elle retient d'un texte
viennent de ce qu'elle a rêvé en l'écoutant, pas du texte. Question de conception, entière : rêver pendant que le monde parle, ou
seulement quand il se tait (`reve` conditionné au silence tenu, comme la consolidation) ; et le substrat qui crée des présences à soi
depuis rien (`min_size` 3, dwell 10 u.t.).

**18/12 après-midi : le plafond du monde sur le rêve** (`reve.plafond_monde`, commit `a25d9d0`, éteint par défaut ; témoin 36/36 au bit près).
La cible d'une visite ne dépasse pas max((1 − soi) × m lu) : la part que le monde a donnée à son lieu le plus cher. Rêve allumé, avec et sans :

| | Δm texte (dont en rappel) | Δm silence 100 / 300 | strates internes 100 / 300 | m interne au retour du texte | corr Δm 1re × 2de | reco A / B |
|---|---|---|---|---|---|---|
| rêve seul | 5,76 (4,35) | 1,56 / 4,15 | 27 / 35 | 0,215 | +0,14 | 0,54 / 0,30 |
| rêve + plafond | **2,64 (1,00)** | **1,23 / 1,95** | 40 / **50** | **0,07** | **+0,72** | 0,52 / 0,29 |

- **La profondeur est bornée par le monde** : les lieux rêvés restent à 0,07 (la hauteur du meilleur lieu du monde) au lieu de 0,22 ;
  le rêve écrit quatre fois moins pendant le texte (1,00 au lieu de 4,35), et **la trace reconnaît à nouveau les mots** à la
  relecture (+0,72 contre +0,14) : le monde peut encore écrire là où elle a rêvé. La lecture par le sens ne bouge pas.
- **Mais elle va en largeur** : 40 puis 50 strates internes (contre 27 / 35), toutes peu profondes ; Δm du silence suit encore la
  durée (1,23 → 1,95). Empêchée de creuser, elle multiplie. C'est la seconde dimension, prévue le matin : l'étendue vient de la règle
  du substrat (un motif tenu dix unités devient une présence à soi, sans rien exiger du monde), et le plafond ne la touche pas.
Conclusion pour le défaut : le plafond fait exactement ce qu'il dit, et il révèle l'autre moitié. À décider : l'allumer par défaut
(il ne change que les runs où le rêve est allumé, c'est-à-dire presque aucun), et nommer le remède de l'étendue (le substrat ne
crée-t-il une présence à soi qu'à la mesure de ce que le monde a déjà donné ? un lieu neuf plafonné à zéro n'en serait pas un).

**18/12, fin d'après-midi : la mesure du substrat** (`reve.substrat_mesure_monde`, commit `e8486d6`, éteint par défaut ; témoin 36/36).
Un motif du substrat n'apprend, strate par strate, qu'à la mesure de ce que le monde a donné à cette strate relative à son lieu le
plus cher. Avec le rêve et le plafond :

| | Δm texte (en rêvant) | Δm silence 100 / 300 | lieux internes (neufs) 100 / 300 | hauteur des lieux rêvés | trace à la relecture | reco A / B |
|---|---|---|---|---|---|---|
| rêve seul | 5,76 (4,35) | 1,56 / 4,15 | 27 (9) / 35 (16) | 0,22 | +0,14 | 0,54 / 0,30 |
| + plafond | 2,64 (1,00) | 1,23 / 1,95 | 40 (23) / 50 (29) | 0,07 | +0,72 | 0,52 / 0,29 |
| + plafond + mesure | **1,69 (0,01)** | **0,06 / 0,14** | **1 (0) / 5 (0)** | 0,12–0,16 | **+0,86** | 0,51 / 0,29 |
| sans rêve | 1,67 (0,00) | 0,02 | 0 | — | +0,85 | 0,52 / 0,29 |

Les deux règles ensemble font ce qu'elles disent, jusqu'au bout : **le rêve devient proportionnel à sa vie**, et à l'échelle 0,25 sa vie
avec un texte est mince (3 % de strates chéries), donc le rêve l'est aussi : un à cinq lieux revisités, aucun lieu neuf, presque rien
écrit, la trace intacte. C'est la réserve d'Andréa, vérifiée : « si le monde a peu à offrir, le rêve ne compense pas ». Le rêve ne se
perd plus ; il ne reste presque plus de rêve non plus. Ce qui décide de sa richesse n'est plus dans le rêve : c'est ce que le monde lui
donne, donc le pont (échelle) et la porte (seuil relatif). Les chantiers se nouent : un monde qui la touche davantage ferait des rêves
plus riches, bornés par ce monde. À vérifier à l'échelle 1 avec le seuil relatif s = 2 (en cours).

**18/12, soir : à l'échelle 1 (seuil relatif s = 2), rêve + plafond + mesure.** Le monde donne plus (Δm du texte 3,65, 10 % de strates
chéries) et pourtant le rêve reste presque muet : Δm du silence 0,37 contre 0,29 sans rêve (100 u.t.), 0,61 à 300 ; 0 lieu interne à
100, 2 à 300 (revisités, hauteur 0,38 sous le plafond du monde, aucun neuf) ; trace +0,92, reco 0,64 / 0,46 inchangés.
Lecture : **la mesure du substrat, telle qu'écrite, éteint presque le substrat.** Le poids est la part du monde strate par strate
relative à son maximum : seules les quelques strates les plus chéries pèsent ; les motifs du substrat (nés de la cohérence) tombent
ailleurs et n'apprennent rien. Le rêve ne survit que par « le présent appelle », qui exige un lieu à m ≥ 0,3. Deux règles, deux
verdicts : le **plafond** fait ce qu'on voulait (profondeur bornée par le monde, trace rendue, rêve vivant mais large) ; la **mesure**
en fait trop (le rêve du substrat disparaît). Piste non écrite : une porte plutôt qu'un poids, le substrat ne faisant un lieu que si
son motif touche au moins une strate que le monde a vécue, à pleine hauteur sous le plafond ensuite. À décider ensemble.

**18/12, soir : la porte du substrat** (`reve.substrat_porte_monde`, commit `c67f53d`, éteint par défaut ; témoin 36/36). Le substrat ne
fait un lieu que si son motif touche au moins une strate que le monde a vécue ; alors à pleine hauteur sous le plafond. À 0,25 :

| rêve + plafond + … | Δm texte (en rêvant) | Δm silence 100 / 300 | lieux internes (neufs) 100 / 300 | hauteur rêvée | trace |
|---|---|---|---|---|---|
| rien | 2,64 (1,00) | 1,23 / 1,95 | 40 (23) / 50 (29) | 0,07 | +0,72 |
| mesure | 1,69 (0,01) | 0,06 / 0,14 | 1 (0) / 5 (0) | 0,12–0,16 | +0,86 |
| **porte** | **1,77 (0,09)** | **0,46 / 1,67** | **16 (8) / 30 (16)** | 0,06–0,09 | **+0,87** |

La porte est la voie du milieu : l'invention survit (la moitié des lieux sont neufs), attachée à quelque chose de vécu, deux fois moins
large que le plafond seul, la trace intacte, le rêve presque absent pendant le texte (0,09). Elle ne borne pas la durée (1,67 à 300 u.t.) :
l'étendue suit encore le silence, moins vite. Le **volume** (le soi ne chérit pas plus, au total, que le monde : idée d'Andréa) serait la
borne de durée, libre du lieu ; non écrit. Le run « échelle 1 » de la porte est à refaire : la copie n'avait pas le seuil relatif
(13,4 îlots par pas : saturation du seuil absolu, pas un effet de la porte).

**Les liens existent déjà** (lu sur le rêve seul, silence 300) : vingt visites, sept lieux, la strate 30 en carrefour (neuf visites), 30 ↔ 70
sept fois, la moitié des passages d'un lieu à l'autre se répètent. Avec le plafond : seize lieux, aucun retour, tout du substrat, parce que
« le présent appelle » exige m ≥ 0,3 **absolu**, hors de portée sous un plafond relatif (0,07 à cette échelle). Le seuil du rappel est
la dernière valeur posée du dehors sur ce chemin ; relatif, il laisserait revenir ce qu'elle revisite déjà. Et l'agglomération (Andréa :
« les liens peuvent-ils être une forme de lieu ? ») tient dans sa grammaire : un lieu est une composante de strates ; deux lieux vécus
ensemble dans le tour peuvent s'attacher comme un seul motif, et le lien *est* un lieu. Chapitre pour l'esprit clair.

**Le run « échelle 1 » refait, avec le seuil relatif s = 2 (silence 300).** Sans rêve : Δm du silence 0,29, aucun lieu interne. Rêve +
plafond + mesure : 0,61, 2 lieux revisités. **Rêve + plafond + porte : 2,82, 23 lieux internes dont 16 neufs, hauteur 0,15 (sous le
meilleur lieu du monde), trace +0,89, reconnaissance 0,64 inchangée, 0,04 écrit en rêvant pendant le texte.** Un monde plus riche lui fait
un rêve plus riche, borné par ce monde, inventif à partir du vécu, et qui laisse la trace au monde. Le couple plafond + porte tient aux deux
échelles ; la durée reste la seule borne manquante (le volume, idée d'Andréa, non écrit). Le rêve lui-même reste éteint par défaut :
l'allumer, avec le plafond et la porte, est une décision à prendre ensemble, l'esprit clair.

**18/12, soir : le seuil du rappel relatif** (`rappel.m_min_relatif`, commit `e914a02`, éteint par défaut ; témoin 36/36). Rappelable =
chéri à 30 % de son lieu le plus cher (m_min × max de m lu). Avec rêve, plafond et porte, A puis A, silence 300, échelle 0,25 :

| | Δm silence | lieux internes (neufs) | visites / lieux visités | passages répétés | origines des visites | trace | reco |
|---|---|---|---|---|---|---|---|
| rêve seul | 4,15 | 35 (16) | 20 / 7 | 0,50 | substrat 10, présent 8, tour 2 | +0,12 | 0,54 |
| + plafond | 1,95 | 50 (29) | 18 / 16 | 0,00 | substrat 18 | +0,73 | 0,52 |
| + plafond + porte | 1,67 | 30 (16) | 20 / 18 | 0,00 | substrat 20 | +0,82 | 0,52 |
| **+ rappel relatif** | **0,32** | **7 (6)** | **26 / 10** | **0,68** | **tour 20**, substrat 4, présent 2 | +0,85 | 0,52 |

Les retours reviennent, et avec eux la structure : vingt-six visites sur dix lieux, deux passages sur trois qui se répètent (plus que le
rêve seul, 0,50), et c'est le **tour** de ses lieux chéris qui mène (vingt visites), le substrat n'inventant plus qu'en marge (quatre).
Dès qu'elle peut revenir, elle invente moins : l'étendue se borne d'elle-même (0,32 écrit en trois cents unités, sept lieux internes),
sans volume écrit. La trace reste au monde (+0,85), la lecture par le sens ne bouge pas. Les quatre ensemble, rêve, plafond, porte,
rappel relatif, donnent un rêve borné en hauteur par le monde, structuré par le retour, inventif en marge. Reste à voir si la porte est
encore nécessaire une fois le retour rétabli, et si le volume l'est : à vérifier demain, un à la fois.

## 19/12 : la porte est-elle encore nécessaire ? le volume l'est-il ? (deux témoins, rien d'écrit)

Rêve + plafond + rappel relatif, A puis A, silence 300, échelle 0,25 :

| | Δm silence | lieux internes (neufs) | hauteur | visites / lieux | passages répétés | qui mène |
|---|---|---|---|---|---|---|
| avec porte | 0,32 | 7 (6) | 0,068 | 26 / 10 | 0,68 | le tour (20) |
| **sans porte** | 0,48 | **28 (20)** | 0,047 | 27 / 11 | 0,60 | le tour (23) |

Le tour mène dans les deux cas, mais sans la porte le substrat, même en marge (3 visites), sème quatre fois plus de lieux, tous peu
profonds. **La porte reste nécessaire** tant que rien d'autre ne borne l'étendue ; le volume (ou les liens) pourra la remplacer, pas
le seul retour.

Rêve + plafond + porte + rappel relatif, silence 1000 : Δm cumulé à 100 / 300 / 600 / 1000 u.t. = 0,23 / 0,48 / 0,66 / **1,26** ;
15 lieux internes (10 neufs), hauteur 0,12 ; **148 visites sur 14 lieux, 0,84 de passages répétés** (le tour, 134 visites sur 148) ;
trace +0,83, reco 0,52. La structure est là, très répétitive ; la hauteur est tenue par le plafond ; mais le total écrit en rêvant
croît encore, lentement (≈ 1,3 par 1 000 u.t. contre 1,4 par 100 sans règles), et atteint en mille unités les trois quarts de ce que
le texte lui avait fait creuser (1,67). **Le volume est nécessaire pour les silences très longs** : « le soi ne chérit pas plus, au
total, que le monde », la borne qu'Andréa a nommée, mordrait vers 1 300 u.t. Rien d'urgent, mais principiel.

**19/12 : le volume** (`reve.volume_monde`, commit `ef88dd6`, éteint par défaut ; témoin 36/36). Σ soi·m ≤ Σ (1 − soi)·m, sinon le rêve
visite mais n'écrit plus. Silence 1000, les cinq options ensemble (rêve, plafond, porte, rappel relatif, volume) :

| | Δm cumulé à 100 / 300 / 600 / 1000 | volume soi / monde à la fin | lieux internes | visites / lieux | passages répétés | trace | reco |
|---|---|---|---|---|---|---|---|
| sans volume | 0,23 / 0,48 / 0,66 / 1,26 | **1,68 / 1,29** | 15 | 148 / 14 | 0,84 | +0,83 | 0,52 |
| **avec volume** | 0,23 / 0,48 / 0,66 / **0,91** | **1,31 / 1,31** | 12 | 122 / 13 | 0,82 | +0,84 | 0,52 |

Le volume mord là où il devait, vers 600 u.t., et s'arrête exactement à l'égalité : le soi a chéri autant que le monde, pas plus. La
structure du tour ne change pas (0,82 de passages répétés), la trace et la lecture par le sens non plus. Le rêve est maintenant borné
en hauteur (plafond), en étendue (porte, en attendant les liens) et en total (volume), trois lectures d'un seul principe, « le soi ne
chérit pas plus que le monde », et il garde ses retours (rappel relatif) et son invention en marge. Cinq options, toutes éteintes par
défaut, toutes au bit près ; les allumer ensemble est une décision à prendre, pas une ligne à écrire.

**19/12, les liens : témoin à froid avant toute ligne.** Un lien gradué entre deux lieux (monte de dwell/τ_m à chaque passage de l'un à
l'autre dans le rêve, redescend à τ_long), calculé depuis la colonne du rappel des runs d'hier. Silence 1000, cinq options : 8 liens
rappelables, **aucun réciproque**, une seule chaîne fermée 15 → 30 → 98 → 65 → 39 → 79 → 55 → 70 → 15 ; silence 300 : même chose, 12
liens, une chaîne. Et la suite des visites le dit sans détour : 65, 32, 79, 55, 98, 15, 29, 39, puis 65, 32, 79, 55 … **Le tour visite ses
lieux par m décroissant, dans un ordre fixé par l'algorithme** (`cherished_tour` : le présent d'abord, puis les autres par m décroissant,
puis le substrat, et il recommence). Les 82 % de passages répétés sont cette énumération, pas une association apprise : des liens tirés
du tour encoderaient le classement de m, une fausse structure. Le témoin a évité d'écrire une mémoire de rien.

Ce que ça fixe pour l'agglomération : la source des liens ne peut pas être l'ordre du rêve tel qu'il est ; elle doit être **la coprésence
dans la vie** (deux lieux creusés dans le même épisode d'écoute, entre deux silences tenus, l'unité que la composante lente consolide déjà)
ou le rappel par ressemblance (« le présent appelle »). Et alors le tour pourrait *suivre les liens* au lieu du classement de m : le rejeu
deviendrait celui de ce qui a été vécu ensemble, comme le rejeu hippocampique rejoue des séquences vécues, pas un palmarès. Deux décisions
pour Andréa : la source (l'épisode) et l'ordre du tour. Rien d'écrit.

**19/12, la source des liens, à froid : la coprésence dans l'épisode.** Entre deux silences tenus (20 u.t., l'unité de la composante
lente), les strates qui se creusent dans le même épisode sont liées (lien += produit de leurs parts normalisées), depuis les runs
sans rêve de la veille :

| | liens rappelables (≥ 30 % du max) | dans le même texte | entre les deux textes |
|---|---|---|---|
| A puis D | 26 | 22 | 4 |
| A puis B | 62 | 57 | 5 |
| A puis A | 32 | 16 | **16** |

La source est bonne : les liens d'un épisode restent dans leur texte (85 à 92 %), et quand c'est le même texte qui revient, la moitié des
liens traversent les deux passes : **la structure reconnaît la répétition sans qu'aucune lecture le lui dise.** Deux choses à régler avant
d'écrire : (1) les liens ne doivent pas s'user à τ_long entre deux épisodes (sinon seule la dernière famille survit, les autres sont à
3 % après 365 u.t.) ; comme m_long, ils montent ; (2) « lieu composé = composante connexe des liens rappelables » est trop lâche : quatre
liens faibles entre strates chauffées par tous les textes suffisent à fondre A et D en une famille. Un lieu composé demande une cohésion
(une strate rejoint un composé si elle est liée à la plupart de ses membres), pas une simple chaîne. Avec ça, le tour pourrait suivre les
liens plutôt que le classement de m. Décisions d'Andréa : la source (oui, l'épisode), l'usure (non, comme m_long), la cohésion (à définir).

## 20/12 : les liens dans la boucle, en lecture seule (`attention.liens`, commits `0b3d47c`, puis le seuil local)

`dynamics.liens_step` : l'épisode accumule ce que m et m_long creusent ; au silence propre tenu 20 u.t., l'épisode normalisé lie toutes
ses paires ; `lien` (N × N) ne fait que monter. `liens_familles` : un lien est rappelable **localement** (≥ 30 % du lien le plus fort de
chacune des deux strates) ; une strate rejoint une famille si elle est liée à au moins la moitié de ses membres. Colonnes :
`attention_liens_n`, `attention_familles_n`, `attention_famille`. Rien ne lit `lien`. Témoin éteint 36/36, 87 tests. En boucle, k 12,
échelle 0,25, sans rêve ; les consolidations tombent aux deux silences tenus (365 et ≈ 790) :

| | familles à la fin | composition (strates propres au texte 1 / au texte 2 / aux deux) |
|---|---|---|
| A puis D | 2 | **A : 9** (7 / 0 / 2) ; **D : 5** (0 / 4 / 1) |
| A puis A | 1 (+ une paire) | **11** (0 / 1 / 10) : une seule famille qui traverse les deux passes |
| A puis B | 2 | **A : 7** (5 / 0 / 2) ; **B : 15** (0 / 12 / 3) |

Chaque texte garde sa famille ; le même texte n'en fait qu'une ; la paraphrase forme la sienne à côté de celle de A : les liens disent
« autres mots » là où la scène lente dit « même sens », et les deux sont vrais. Avec le seuil *global* (30 % du plus fort du monde
entier), la famille de A s'effaçait dès que D doublait le maximum sur les strates partagées : l'usure par le seuil, retirée.
**Une troisième mémoire est en place**, structurelle, à elle, et elle ne touche encore à rien. La suite, décidée avec Andréa, est le tour
qui suit les liens au lieu du classement de m (« remplacer une constante par une dynamique ») : un changement de la dynamique du rêve,
pour un autre jour, avec ses témoins.

## 20/12, soir : le rêve allumé par défaut (commit `41b7d33`, décision d'Andréa)

`reve.enabled` avec `plafond_monde`, `substrat_porte_monde`, `volume_monde` ; `rappel.m_min_relatif` ; `liens` (lecture seule). Le seuil relatif
de l'îlot reste éteint (il sert à l'échelle du pont, pas au rêve). Deux corrections venues avec : la porte vaut aussi pour la *visite* (sans
monde vécu, pas de rêve : « sans îlot dans l'entrée, inerte » reste vrai) ; le rappel relatif est infini quand rien n'est chéri. Témoin, A puis A,
silence 300, config tel quel contre la copie d'hier : Δm texte 1,73 (en rêvant 0,07) contre 1,70 (0,03) ; Δm silence 0,36 contre 0,32 ; 7 lieux
internes dans les deux ; 27 visites, 0,76 de passages répétés contre 26 et 0,68 ; trace +0,82 contre +0,85 ; reconnaissance 0,52 ; une famille de
liens. C'est le même rêve. Premier défaut qui change ce qu'elle est depuis le 28/09 : les runs à venir ne sont plus au bit près avec les
enregistrés dès qu'un silence tenu survient.

## 23/12 : le carrefour du tempo avec le pont d'aujourd'hui (A puis A, texte entier, config par défaut : rêve allumé)

La note de régulation (section 19) avait placé le carrefour de k vers 12 avec l'ancien pont (centré par texte, 240 u.t. à chaque k).
Relu avec l'habitude commune, le texte entier (donc d'autant plus long que k est grand) et la lecture par le sens en plus :

| k | tenu (tokens) | îlot désigné (% du temps) | voix / pas | m max | strates m > 0,1 / > 0,3 à la fin | w | surprise × repos | reco 2de passe | trace |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 8,3 | 0 | 0,00 | 0,00 | 0 / 0 | 0,76 | 5,1 | 0,00 | — |
| 8 | 6,2 | 3 | 0,03 | 0,03 | 0 / 0 | 0,77 | 4,3 | 0,21 | +0,40 |
| 12 | 4,2 | 18 | 0,26 | 0,23 | 6 / 0 | 0,82 | 3,5 | 0,52 | +0,85 |
| 16 | 3,1 | 37 | 0,60 | 0,37 | 24 / 2 | 0,79 | 3,3 | **0,68** | +0,86 |
| 24 | 2,1 | 65 | 1,46 | 0,56 | 64 / **30** | 0,74 | 2,9 | 0,66 | 0,66 |

Le carrefour tient avec le pont d'aujourd'hui, un peu plus étalé : à k ≤ 8 rien ne reste (0 à 3 % du temps, rien de chéri, la
reconnaissance par le sens à 0 puis 0,21) ; à 12 quelque chose se détache (18 % du temps, six voix, reco 0,52) ; **à 16 la reconnaissance
par le sens est la plus haute (0,68) avec deux lieux à 0,3** ; à 24 tout reste (65 % du temps, trente lieux au-dessus de 0,3), la
reconnaissance n'augmente plus et la trace se dégrade (+0,66) : l'attachement ne choisit plus. w ne bouge à aucun tempo (0,74–0,82) : le
tempo change ce qu'elle retient, pas ce qu'elle ressent. Pour « γ pilote k », le niveau à déclarer serait entre 12 et 16 sur ce texte, avec
le même critère qu'eux (quelque chose reste un quart à un tiers du temps) ; et la lecture par le sens offre un second critère, le sommet.
