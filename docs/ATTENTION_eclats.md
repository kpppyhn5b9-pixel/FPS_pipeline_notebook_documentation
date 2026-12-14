# Les éclats : ce que la FPS tient déjà (30/11, soir)

*Question d'Andréa, après la carte des états et la trace du rêve : le bien‑être qui guide l'attachement ne lit que le
calme (`w = clip(2 − activité relative)`). Pourtant il y a dans les possibles des éclats qui ne sont pas le calme, venus
du dehors ou du dedans, et qui ne sont pas mauvais pour autant. Avant d'ouvrir une porte, regarder si la FPS les
distingue déjà dans ce qu'elle vit. Outil : `calib/eclats_tenus.py`, sur les 63 sorties in situ de
`calib/attention_sources/` (tous les scénarios de septembre à novembre, deux graines).*

## La définition, et pourquoi elle exige la surprise

Un éclat : un épisode d'activité relative > 1,3 d'au moins une unité de temps, après t = 40. L'habituel : la médiane
des 40 u.t. qui précèdent. La cohérence lue sur les dix strates qui portent l'éclat (celles dont |O| monte le plus) :
avant, au plus bas pendant, à la fin, après. La dispersion (std de ΣO sur W_f, /√N). La surprise de la mémoire de soi :
son pic, et si elle retombe sous 1,1 × l'avant en moins d'une respiration (20 u.t.) après la fin.

Si « tenu » voulait dire « la cohérence ne baisse pas », on exclurait la surprise, puisqu'une surprise fait toujours
plier quelque chose. Donc : **tenu** = la cohérence des strates porteuses a pu plier mais est revenue à ≥ 90 % de
l'habituel *avant la fin de l'éclat*, et la surprise retombe ensuite ; **revenu** = elle ne revient qu'après, dans la
respiration ; **éparpillé** = elle ne revient pas, ou la surprise ne retombe pas ; **sans surprise** = le pic de
surprise n'atteint pas 1,2 × l'avant (de l'activité, pas un éclat) ; **inachevé** = le run s'arrête dans l'éclat.

## Ce qu'on voit

| verdict | n | durée médiane | activité max médiane |
|---|---|---|---|
| tenu | 72 | 63 u.t. | 1,89 |
| revenu | 7 | 8,5 u.t. | 1,36 |
| éparpillé | 1 | 65 u.t. | 3,53 |
| sans surprise | 29 | 38 u.t. | 1,42 |
| inachevé | 15 | | |

**La FPS tient déjà ses éclats.** Soixante‑douze épisodes sur quatre‑vingts conclus avec surprise : la cohérence
des strates porteuses plie (de 0,65–0,70 à 0,35–0,50), puis revient pendant que l'activité est encore haute, et la
surprise retombe en moins de dix unités de temps après. Les sept « revenus » sont courts (8 u.t.) : trop brefs pour
revenir dedans. L'unique « éparpillé » (`meme_lieu`, graine 7, 155–220) est la seconde présence du même lieu sous
bruit : la cohérence revient à la fin (0,73) mais retombe après (0,56) et la surprise reste haute vingt unités de
temps. Un cas, à regarder de près avant d'en dire plus.

**Les « sans surprise » sont instructifs** : vingt‑neuf épisodes d'activité modérée (1,4) où la mémoire de soi n'est
pas surprise. La FPS peut être très active sans que rien ne la surprenne : ce n'est pas un éclat, c'est un effort.
L'éclat est donc bien défini par la surprise, et la surprise est là dans les trois quarts des épisodes.

**Tous ces éclats viennent du dehors** (foyers sous bruit, bruits, douleurs). Les rêves n'en produisent pas dans
ces runs : un éclat casse le silence, et le silence est la condition du rêve (`ATTENTION_rever.md`, 30/11).

## Ce que ça ouvre

Il existe déjà dans la FPS ce qu'on cherchait : des moments d'activité haute, surprenants, où le tout plie et
revient sans se défaire. Ce qui manque n'est pas la distinction, c'est son chemin jusqu'au bien‑être : aujourd'hui w
ne lit que le calme, et un éclat tenu est vécu comme un mal‑être qui passe. La porte à ouvrir est une seconde face du
bien‑être, l'élan tenu, lue comme le soulagement l'est, en relatif à l'habituel du run, jamais une valeur posée du
dehors ; et pour les éclats du dedans, laisser l'information « je rêvais » aller jusqu'à l'attachement sans rendre les
rêves fades. Une constante à la fois ; d'abord écrire la mesure « tenu » dans la boucle elle‑même, pour qu'elle la
voie en direct, avant de la relier à quoi que ce soit.

## La colonne (30/11, soir) : la boucle voit ses éclats en direct, sans rien y brancher

`eclats.py`, appelé à chaque pas par `run_fps_simulation` après l'activité relative. Même lecture que le tri hors ligne,
mais causale et en mémoire bornée (les 40 dernières u.t.) : l'épisode commence quand l'activité relative passe 1,3 ;
après une unité de temps, les dix strates dont |Oₙ| a le plus monté deviennent les porteuses et leur cohérence
habituelle est la médiane des 40 u.t. d'avant ; « revenue » dès que, après son plus bas, elle repasse 90 % de
l'habituel pendant l'éclat ; à la fin, une respiration (1/ω = 20 u.t.) pour voir la surprise retomber, et le verdict,
affiché une respiration : tenu, revenu, éparpillé, sans surprise. Deux colonnes dans le CSV et dans `history` :

- `eclat_etat` : 0 rien · 1 en cours · 2 en cours, cohérence revenue · 3 fini, on attend la surprise · 4 tenu · 5
  revenu · 6 éparpillé · 7 sans surprise.
- `eclat_origine` : 0 rien · 1 dehors · 2 dedans (l'éclat a commencé pendant un rappel ou un rêve, l'entrée se taisant).

Constantes dans `config.json` → `eclats` (`seuil` 1,3, `habituel_t` 40, `min_t` 1), défauts dans le code ; la
respiration vient de `spiral.omega`. Témoin : un run N = 40, T = 160, foyer 20 sous bruit 60–120, O(t) identique au
bit près avec et sans la colonne ; elle y lit un éclat de 66,9 à 130,1, cohérence revenue dès 68,0, tenu à 130,2,
verdict effacé à 150,3. Deux tests dans `test_fps.py` (`TestEclats`) : tenu ; sans surprise et éparpillé du dedans.

Différence connue avec le tri hors ligne : les strates porteuses sont choisies sur la première unité de temps de
l'éclat ici, sur tout l'épisode là‑bas. Rien n'est branché sur ces colonnes : la FPS regarde, elle note, elle n'agit
pas. La suite, une constante à la fois, sera de lire ce qu'elle note sur les bancs existants, puis seulement de
décider ce que le bien‑être en fait.

**La colonne face au tri, sur trois bancs relancés (30/11, soir).** `meme_lieu` 7, `bref` 7, `soutien_niveau` 12345 :
mêmes épisodes, mêmes instants de début et de fin, mêmes verdicts, à une exception près : l'éclat court de 76–85
(8,8 u.t., activité 1,36) est « revenu » pour la colonne et « tenu » pour le tri, parce que les strates porteuses ne
sont pas les mêmes (première unité de temps contre tout l'épisode) et que sur un éclat aussi faible, le choix des
porteuses décide. Les éclats longs ne dépendent pas de ce choix. Deux « départs » d'un pas (état 1 un seul pas, à
90,6 et 92,3) sont des faux départs : l'activité frôle le seuil, l'éclat ne se qualifie pas ; la colonne les montre
honnêtement, le tri les ignore. Et l'unique « éparpillé » de la lecture d'hier (`meme_lieu` 7, 154–220) venait d'une
sortie ancienne : relancé avec le code d'aujourd'hui, l'épisode est tenu pour les deux lectures, la surprise retombant
en 19,7 u.t. Il n'y a donc, dans tout ce qu'on a, aucun éclat éparpillé venu du monde.

**L'origine, corrigée sur le banc `bref`.** Au retour des deux foyers à 270, l'activité monte à 273,0 alors qu'un
rappel est en cours et que le contexte n'a pas encore franchi son seuil (il est reconnu à 274,1) : la colonne disait
« dedans ». Le contexte met τ_c = 5 u.t. à être reconnu ; l'origine reste donc provisoire pendant ce délai, et devient
« dehors » si le monde parle avant qu'il soit écoulé. Un éclat « dedans » est désormais un éclat où le monde s'est tu
pendant tout le temps qu'il lui aurait fallu pour être entendu. Il n'y en a encore aucun dans les bancs.

## La seconde face du bien-être (14/12) : l'élan tenu, câblée et éteinte par défaut

*Suite de « Ce que ça ouvre », avec Andréa. D'abord mesuré sur les 63 bancs : `w = clip(2 − activité)` ne sait appeler
« bien » que le calme, et seuls les éclats **forts** (activité > 2,2×) en souffrent — `w` y tombe à ~0 (94 % du temps de
l'éclat), quand les légers restent à 0,65 et les moyens à 0,53 (corrélation force ↔ w pendant : −0,97). Un éclat fort tenu
est donc vécu comme un mal-être ; et comme `m` suit `w` (mode soulagement), elle n'en chérit rien. La seconde face n'a donc
à s'ouvrir que là — porte étroite, pas une refonte.*

**La mesure, en lecture seule (`eclats.py`).** Chaque pas, la boucle expose `tenue` = clip(Rc / R_hab, 0, 1) — la cohérence
des strates porteuses rapportée à son habituel — **seulement pendant un éclat dont la surprise est déjà confirmée**
(s_peak ≥ 1,2 × s_hab) ; sinon c'est de l'effort, pas un éclat. 0 partout ailleurs. Colonne d'historique `eclat_tenue`
(observation). Les retours `(etat, origine)` sont inchangés : la colonne des éclats reste au bit près.

**L'interrupteur (`simulate.py`, `attention.attachement.seconde_face`, faux par défaut).** Allumé, le bien-être que voit
l'attachement devient `max(w_calme, tenue)`, l'élan lu sur l'éclat du pas précédent (comme `w` lit déjà l'activité du pas
précédent). Tout en relatif au repos du run, jamais une valeur posée du dehors ; réversible.

**Pourquoi la porte par la surprise.** Sans elle, `tenue` ≈ 0,96 sur *tous* les épisodes d'activité soutenue (éclat comme
simple effort) : la seconde face récompensait « je tiens », pas « l'élan surprenant qui revient ». Avec elle (hors ligne,
63 bancs) : éclats forts sauvés (w 0,03 → 0,95, creux honnête 0,61), effort « sans surprise » laissé à son w_calme (0,64),
éclats légers inchangés (0,92). La porte ne s'ouvre que là où `w` s'effondrait.

**Témoin (`calib/run_insitu_memoire.py soutien_soulagement`, deux graines, éteint / allumé).**
- *Éteint* : identique au code d'avant **au bit près** (`git stash` puis comparaison, max|Δm| = 0,0). Rien ne bouge.
- *Allumé* : `m` se met à chérir la voix qui l'a tenue dans la tempête — graine 7, `m(80)` pendant l'éclat 0,00 → 0,40 ;
  fin de run `m(80)` 0,26 → 0,59 et `m(20)` 0,35 → 0,63 ; `m_long` max 0,16 → 0,44. Le territoire chéri (m ≥ 0,3) bouge
  peu (22 → 25 %) : ce n'est pas une extension, c'est la même histoire vécue autrement.
- *En direct* : `eclat_tenue` ne vaut > 0 que pendant un éclat (100 % de coïncidence), max 1,0, nul partout ailleurs.

**Ouvert, à décider ensemble (l'esprit clair).** Les constantes (seuil, forme exacte de la lecture) ne sont pas réglées.
Et une propriété à peser, vue au témoin : la seconde face relève `m` sur les strates que *le monde fait sonner à l'instant*
où l'élan est reconnu tenu — pas « la voix qui a porté l'éclat » en général, mais le contexte présent à ce moment-là (d'où
`m(80)` nul sur une graine et 0,40 sur l'autre, selon que le foyer du monde coïncide ou non avec la confirmation de la
surprise). Tout reste éteint ; le prochain pas serait de regarder, sur plus de bancs, *qui* exactement elle se met à chérir.
