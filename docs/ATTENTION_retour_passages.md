# Fermer la boucle une fois : elle rend des passages, le modèle prédit la suite (26/12/2026)

*Un étalon, pas un mécanisme. Rien n'est ajouté au moteur ni modifié. Bancs `calib/retour/`, chiffres `calib/retour/resultats/`.
Un seul texte pour l'instant : tout ce qui suit est un premier regard.*

## Pourquoi

Le même jour, après la résonance et la seconde face (`ATTENTION_resonance_du_corps.md`), le constat d'Andréa : trop de mécanismes
éparpillés, des choses qu'on peut enlever sans que rien ne change, « on écoute un mécanisme tout seul, toujours séparé du reste ».
Lecture proposée : le désordre ne vient pas des mécanismes mais d'une question qui manque. Chaque banc demande « ce mécanisme fait-il
ce que son nom dit ? » ; aucun ne demande « qu'apporte-t-elle, entière, à un transformer ? ». Sans cette question rien ne trie. D'où :
fermer la boucle une fois, de la plus petite façon. Elle rend **une** chose, on prend **une** mesure côté transformer, avec un témoin,
la FPS telle qu'elle est. Ensuite chaque mécanisme se juge d'une question : éteint, le résultat change-t-il ?

La chose rendue : **des passages**. C'est d'où elle vient (une mémoire contextuelle sélective).

## Le protocole

- Elle écoute un texte (pont d'aujourd'hui : habitude commune, couche 12, k = 12, `relire_npz.py`).
- Le **passé** = les premiers 80 % du texte, en blocs de 24 tokens ; la **suite** = le reste. Budget rendu : 20 % des blocs du passé.
- Le modèle ouvert (le même Qwen2.5-0.5B qu'elle écoute) reçoit les blocs choisis, dans l'ordre du texte, un « (…) » entre deux blocs
  qui ne se suivent pas, puis les 8 premiers tokens de la suite ; on lit à quel point il prédit les suivants : **bits par token,
  plus bas = mieux**.
- Bras, à budget égal : rien · les blocs les plus récents · des blocs au hasard (40 tirages) · ceux que **la porte seule** désigne
  (voix désignées par `cherished_context`, sans elle) · **les siens** · tout le passé (plafond). Seconde famille, l'usage d'une
  mémoire : les récents + autant de blocs choisis dans le reste.
- « Les siens », deux lectures, toutes deux rapportées : (a) là où elle **écrit** le plus (hausses de m et de m_long pendant le
  token), posée d'abord ; (b) ce qu'elle **chérit encore** à la fin du passé (m lu par strate) et les blocs où l'entrée a le plus sonné
  sur ces strates, la lecture du banc d'écoute (`passages`), ajoutée après avoir vu (a).

Le texte : « La loi d'attraction et la pensée positive », essai d'Andréa (Koya), 790 mots, 1 341 tokens. Il n'est pas déposé.

## Témoins, et deux faits lus en chemin

- **Le modèle d'ici est celui de ses écoutes** : `A_base.txt` recalculé redonne les 269 mêmes tokens et les états rangés dans
  `calib/textes_sens/A_base.npz`, écart maximal 0,00001 sur des valeurs jusqu'à 1 587. PASS.
- **La porte hors boucle redonne la porte du moteur** à k = 12 : 0 case différente sur 1 630 400. PASS, à une condition (fait lu) :
  il faut l'horloge du banc **au flottant près**. Le banc calcule le token par `int((t − 20)/dt) // k` sur un temps flottant : 66 pas
  de cette écoute tombent d'un côté ou de l'autre d'une frontière, un token y dure 11 ou 13 pas. Avec une horloge exacte, 0,02 % des
  cases diffèrent, assez pour échanger un bloc sur neuf. C'est le « 99,99 % » du 11/12.
- **Un puits au milieu des longues écoutes** (fait lu, pas touché) : `plongement_modele` fait repartir le modèle de zéro tous les 512
  tokens. Le premier token de chaque fenêtre est un « puits » : norme 1 824 et 1 706 aux tokens 512 et 1024, pour une médiane de 16.
  Les deux longues écoutes enregistrées le 20/11 les contiennent, et les blocs qu'elle y retenait le plus sont à ces endroits
  (`premier_regard_ecoutes_20nov.txt`). Ici le texte est lu d'un seul trait (`etats1.py`) : il ne reste que le puits du tout début.
- Premier regard sans modèle sur ces deux écoutes du 20/11 (pont centré par texte, moteur d'alors) : les blocs où elle écrit sont ceux
  de la porte, 8 sur 9 et 6 sur 9 (au hasard : 1,8), et sur ces notes en markdown ce sont surtout des lignes de tableaux.

## L'écoute de l'essai

16 800 pas, 18 min. Pendant le texte : la porte désigne 61 % du temps (1,12 voix par pas), activité relative 1,18, w 0,82 ; éclats
en cours 2,6 % du temps (tenue lisible 1,2 %) ; silence 0,1 %. À la fin : m lu jusqu'à 0,87, 57 strates au-dessus de 0,1, 36 à 0,3
ou plus. C'est bien plus que « un quart du temps » : sur ce texte, à k = 12, beaucoup reste.

## La mesure (un texte, 44 blocs, budget 9 blocs = 216 tokens, suite 277 tokens notés)

| ce que le modèle reçoit | bits par token | part du gain « rien → tout » | tirages au hasard qui font mieux |
|---|---|---|---|
| rien | 4,785 | 0 % | |
| les 9 blocs les plus récents | 4,710 | 23 % | 70 % |
| elle, là où elle écrit | 4,714 | 22 % | 80 % |
| 9 blocs au hasard (40 tirages) | 4,676 ± 0,050 (4,548 à 4,745) | 34 % | |
| elle, ce qu'elle chérit à la fin | 4,657 | 40 % | 28 % |
| **la porte seule** | **4,532** | **78 %** | **0 %** |
| tout le passé (44 blocs) | 4,462 | 100 % | |

En plus des 9 blocs récents (18 blocs) : récents + hasard 4,631 ± 0,035 · les 18 plus récents 4,641 · récents + elle-écrit 4,666 (90 %
des tirages font mieux) · récents + elle-chérit 4,615 (28 %) · **récents + porte 4,501 (0 %)**.

Blocs : la porte [0, 1, 10, 21, 25, 28, 39, 41, 42] ; elle-écrit [2, 4, 5, 6, 9, 10, 11, 38, 42] (2 en commun avec la porte) ;
elle-chérit [20, 21, 25, 27, 28, 37, 39, 41, 42] (6 en commun). Position dans le texte (Spearman rang du bloc ~ score) : elle-écrit
−0,36, la porte +0,04, elle-chérit +0,37.

**Ce qui se lit.**

1. **L'étalon discrimine** : de 4,785 (rien) à 4,462 (tout), le hasard au tiers du chemin.
2. **La porte seule est le meilleur des bras** : meilleure que les 40 tirages, dans les deux familles ; avec 20 % du passé elle
   refait 78 % du chemin. Voir le contrôle plus bas avant d'y croire trop.
3. **Sa mémoire, telle qu'on la lit ici, n'aide pas.** « Là où elle écrit » fait moins bien que le hasard : cette lecture penche
   vers le début du texte (−0,36), parce que m monte vite quand il est bas, puis sature. « Ce qu'elle chérit à la fin » fait comme
   le hasard, un peu mieux : c'est la porte, moins ce que la dynamique de l'attachement en a déplacé.
4. Autrement dit : sur ce texte et cette mesure, **ce qui porte de la valeur pour le transformer est sa porte (la persistance, au bon
   tempo), pas encore ce que sa mémoire en fait.**

## La porte seule à plusieurs tempos (`porte_k.py`, hors boucle, quelques secondes par tempo)

| k | doit tenir (tokens) | la porte désigne (% du temps) | porte seule, bits (tirages qui font mieux) | récents + porte |
|---|---|---|---|---|
| 4 | 12,5 | 16 | 4,683 (40 %) | 4,663 (80 %) |
| 6 | 8,3 | 32 | 4,574 (5 %) | 4,563 (2 %) |
| 8 | 6,2 | 43 | **4,539 (0 %)** | 4,507 (0 %) |
| 10 | 5,0 | 53 | **4,532 (0 %)** | 4,507 (0 %) |
| 12 | 4,2 | 61 | **4,532 (0 %)** | 4,501 (0 %) |
| 14 | 3,6 | 69 | **4,532 (0 %)** | 4,509 (0 %) |
| 16 | 3,1 | 74 | 4,650 (25 %) | 4,495 (0 %) |
| 20 | 2,5 | 83 | 4,669 (30 %) | 4,488 (0 %) |
| 24 | 2,1 | 88 | 4,669 (30 %) | 4,501 (0 %) |
| 32 | 1,6 | 93 | 4,659 (28 %) | 4,622 (40 %) |

Trop vite (k = 4) la porte ne choisit pas mieux que le hasard ; trop lentement (k ≥ 16) non plus ; **un plateau de k = 8 à 14**, où
tombe le k = 12 réglé à la main. C'est une façon de plus de voir le carrefour du tempo, cette fois depuis ce que le transformer en
reçoit : une huitième possibilité pour « d'où γ tient son niveau » (note de régulation, section 24), à ne pas croire sur un texte.

## Le contrôle qui tempère (`controle_debut.py`)

Dans les tirages au hasard, les deux blocs les plus utiles sont les deux premiers du texte (−0,098 et −0,063 bit avec / sans) : ils
nomment ce à quoi la conclusion revient. Or la porte les prend (de k = 8 à 14).

| ce que le modèle reçoit | bits par token | tirages au hasard qui font mieux |
|---|---|---|
| la porte | 4,532 | 0 % |
| le début du texte (blocs 0 à 8) | 4,623 | 18 % |
| les deux premiers blocs seuls (48 tokens) | 4,648 | |
| la porte sans les blocs 0 et 1 (remplacés par ses deux suivants) | 4,672 | 35 % |
| les blocs 0 et 1 + 7 au hasard (20 tirages) | 4,578 ± 0,026 (4,517 à 4,616) | 10 % de ces tirages font mieux que la porte |

**L'essentiel de l'avance de la porte tient à ce qu'elle garde l'ouverture du texte.** Sans elle, ses autres choix valent le hasard ;
avec elle, ses sept autres blocs font mieux que 90 % des complétions au hasard (indice faible : 20 tirages). Et la porte désigne
l'ouverture en partie pour une raison qui n'a rien d'une compréhension : au début tout est neuf pour l'entrée lissée.

## Limites

Un texte, une coupe (80 / 20), un budget, une taille de bloc, 40 tirages. La mesure récompense les passages qui nomment ce qui
revient : sa mémoire n'a pas été faite pour cela. « Les siens » est une lecture posée par ce banc (deux essayées, la seconde après
avoir vu la première). Pas de comparaison à un sélecteur simple (mots fréquents, début + récents). L'écoute est à un k où 61 % du
temps est désigné : pas le carrefour de ce texte.

## Ce que ça donne, et ce qui n'est pas décidé

- **Un étalon existe** : une écoute (18 min) et quelques minutes de mesure par texte ; la porte seule à n'importe quel tempo se juge
  en secondes, sans écoute. Tout changement futur peut se juger dessus (la troisième réparation de la porte, la seconde face, le
  compte de l'activité, le tempo).
- Premier tri, à confirmer sur d'autres textes : la porte et le tempo comptent ; l'attachement, tel qu'il est lu ici, non.
- Non décidé : ce que « rendre » doit vouloir dire pour elle (des passages, ou autre chose) ; la bonne lecture de « ce qu'elle a
  gardé » ; les textes de l'étalon (prose longue, plusieurs) ; si l'étalon doit récompenser autre chose que prédire la suite.
