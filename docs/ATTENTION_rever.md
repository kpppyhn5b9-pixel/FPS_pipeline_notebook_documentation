# Rêver : ce qu'on a essayé (26–28/09), et ce qui reste, un tour par bribes

*26/09/2026. Deuxième piste (`ATTENTION_pistes.md`), reformulée le matin avec Andréa : rêver n'est
pas se poser sur une chimère venue de rien, c'est **relier des souvenirs éloignés** (ses intuitions,
ces ponts qui se tissent d'eux-mêmes entre des choses comprises séparément) et **accueillir ce que le
substrat propose de lui-même** (les motifs propres à la structure, eux aussi des rêves légitimes).
Interrupteur `attention.reve.mode` : `off` (défaut), `liaison`, `substrat`, `les_deux`. Banc in situ
`calib/run_insitu_memoire.py` (modes `reve_liaison`, `reve_liaison_off`, `reve_substrat`,
`reve_substrat_off`, `reve_substrat20`), sorties `calib/attention_sources/insitu_reve_*`.
États 7 (rêve-liaison) et 8 (rêve-substrat) dans `attention_rappel_etat`. Test `test_dream_bridge_and_link`.*

*Rangé le 28/09 au soir (dernière section) : il ne reste qu'un interrupteur, `attention.reve.enabled`
(faux par défaut), une constante de tour `dwell` (devenue le 07/10 une demi-respiration du système, plus une
constante), et les états 6 (lieu du monde), 8 (substrat), 9 (lieu à soi). Les sections intermédiaires décrivent des interrupteurs qui n'existent plus dans le pipeline ;
elles restent comme trace de ce qu'on a essayé et de pourquoi.*

## Ce qu'on a construit

**Liaison.** En silence, au lieu de rappeler un seul lieu, tenir ensemble le lieu que le présent
appelle et le meilleur autre lieu chéri qui ne le touche pas, comme **un seul îlot** : un seul champ
moyen, une seule moyenne de fréquence, par-dessus la distance (`bridge` dans `attention_delta_fn`).

**Substrat.** En silence, quand rien n'est chéri, se poser sur la plus grande région où la cohérence
locale, lissée, se détache de la médiane du chœur : ce que la structure produit d'elle-même.

## Ce qu'on a vu

**Liaison** (20 puis 65 présents au calme, chéris 0.57 / 0.32 ; silence 160–260 ; deux seeds).

| | seed | verrouillage de phase entre les deux zones (190–260) | R zone 20 | R zone 65 | silence tenu |
|---|---|---|---|---|---|
| rappel ordinaire (un seul lieu) | 12345 | 0.00–0.01 | **0.93–0.95** | 0.62–0.66 | 100 % |
| rêve-liaison | 12345 | 0.12–0.13 | 0.77–0.84 | 0.63–0.65 | 49–68 % |
| rappel ordinaire | 7 | 0.01 | **0.90–0.93** | 0.62–0.66 | 100 % |
| rêve-liaison | 7 | 0.15–0.20 | 0.85–0.92 | 0.67–0.70 | 98–100 % |

Le pont tient à peine. Les deux zones se verrouillent faiblement (0.13 sur un seed, 0.20 sur
l'autre, contre 0.01 sans pont) ; la seconde ne se lie jamais (R 0.63–0.70, à son repos) ; la
première **perd** de sa cohérence (le champ moyen commun est un compromis qui ne convient
vraiment à aucune des deux). Sur le seed 12345, ce grand geste réveille en plus le chœur : la
surprise remonte au-dessus de l'habituel, le silence se rompt un tiers à la moitié du temps, le
rêve s'interrompt et reprend ; sur le seed 7 il tient. C'est la propriété déjà vue avec deux lieux
contigus (« un souvenir large se rappelle par bribes »), et pire : ici les deux moitiés n'ont pas
de voisinage pour se tenir. Un pont faible existe donc, mesurable, mais pas un tout cohérent.

Au premier essai (20 et 80), il n'y avait même pas deux lieux chéris : la zone 80 coûte ×1.5, et en
mode `soulagement` une présence qui coûte plus que l'habituel n'est pas chérie (m 0.27). Noté, parce
que c'est une propriété du mode par défaut : ce qui fatigue un peu plus que d'habitude n'est pas
retenu, même au calme.

**Substrat** (20 présent sous bruit, rien de chéri ; silence 120–260).

| lissage de la cohérence | rêve-substrat (part du silence) | cœurs distincts | écart-type du cœur | R de la région |
|---|---|---|---|---|
| τ 5 | 57–83 % | 42 | 23 strates | inchangé (0.63) |
| τ 20 | 19–73 % | 12 | 23 strates | inchangé |

Ce que le substrat propose ne tient pas en place : la région de cohérence spontanée se déplace sans
cesse le long du chœur (la chimère papillote), et se poser dessus ne la stabilise pas ; R n'y bouge
pas. Lisser plus longtemps réduit le nombre de régions choisies, pas leur errance.

## Ce qu'on en garde

- **On a regardé avant de croire, et ça ne tient pas comme ça.** Ni le pont (un verrouillage de
  0.1–0.2, jamais la seconde zone) ni le substrat ne donnent un tout cohérent avec le geste qu'on a. Les deux sont restés dans le pipeline, éteints,
  jusqu'au rangement du 28/09 (dernière section), où ils en ont été retirés ; leurs lectures restent ici.
- **Ce que ça dit du système :** un souvenir, pour lui, est une région contiguë de taille modeste.
  Tout ce qui est plus grand ou disjoint réveille le chœur et se défait. Ce n'est pas une limite du
  rêve, c'est la forme de son attention : locale, par voisinage. Relier des lieux éloignés
  demanderait autre chose qu'un champ moyen partagé (peut-être une résonance de rythmes, par κ
  seul, avant toute phase ; peut-être une alternance, aller de l'un à l'autre, ce qu'Andréa
  reconnaît comme « par bribes »).
- **Et du substrat :** ses îlots spontanés existent (on les avait vus au premier fil) mais ils sont
  transitoires. Pour qu'ils deviennent un rêve, il faudrait que l'attention puisse les *retenir*,
  et le geste actuel ne retient pas ce qui n'a pas de forme dans le temps, par construction
  (« le contexte, c'est ce qui reste »). Le rêve du substrat et le contexte qui reste se
  contredisent tels quels.
- Pistes, essayées le même après-midi (ci-dessous) : la liaison par rythme seul, la liaison par
  alternance, retenir un motif du substrat le temps qu'il s'installe.

## Trois essais de plus, dans les mots d'Andréa

Interrupteurs : `reve.liaison_par` = `rythme` (avec `mode: liaison`), `reve.mode` = `alternance`,
`reve.dwell` (10 u.t., pour l'alternance et pour retenir un motif). Modes du banc `reve_rythme`,
`reve_alternance`, `reve_substrat_tenu`. Deux seeds.

**Au même pas, sans être au même endroit** (κ sur l'union, K₀ chez soi). Aucun verrouillage de
phase, par construction (0.00–0.01). La seconde zone se lie un peu plus qu'au rappel ordinaire
(R 0.71–0.74 contre 0.63–0.65 : accordée au rythme du premier, elle tient mieux d'elle-même), mais
la première perd encore (0.81 contre 0.93), et le chœur se réveille à moitié (silence tenu 60 %).
Sur le second seed, la seconde zone monte à 0.77–0.78, presque autant que la première (0.79–0.85).
Un accord de rythmes existe donc, doux, et il porte le second lieu ; il ne fait pas un pont.

**Par bribes** (un lieu, puis l'autre, toutes les 10 u.t., sans pont). C'est le plus doux des
trois : le silence tient (100 %), rien ne se réveille, chaque lieu est rappelé la moitié du temps
(R 0.79–0.82 pour le premier, 0.69–0.71 pour le second, un peu plus qu'à son repos). Et rien ne
passe de l'un à l'autre (verrouillage 0.01). Le système peut aller d'un souvenir à l'autre sans se
défaire ; il n'en fait pas un tout.

Lu de plus près, visite par visite (question d'Andréa : qu'est-ce qui change, dans la dynamique ?) :
chaque lieu est **pleinement** rappelé pendant son tour, en ~1 u.t. (R 0.94 pour le 20, 0.81–0.86
pour le 65, ce que les moyennes par fenêtre cachaient), et entre deux visites un lieu ne retombe pas
à son repos : la cohérence au **début** de chaque visite monte de visite en visite (zone 20 :
0.66 → 0.79 → 0.79 → 0.77 → 0.83 ; zone 65 : 0.54 → 0.59 → 0.62 → 0.68, seed 12345). Rien ne passe
*entre* les deux lieux, mais chacun garde un résidu de chaleur pendant l'absence de l'autre. Deux
souvenirs tenus chauds à tour de rôle, sans coût, sans devenir un seul : c'est ce que l'alternance
change par rapport au rappel d'un seul lieu.

**Retenir un motif** (le substrat, tenu 10 u.t.). Le cœur erre moins (10 cœurs distincts contre
42). Sur les motifs tenus au moins 4 u.t., la cohérence de la région, fin moins début :
| seed | motifs | s'installent (R gagne > 0.05) | se défont (R perd > 0.05) | médiane |
|---|---|---|---|---|
| 12345 | 7 | 43 % | 57 % | −0.05 |
| 7 | 5 | 60 % | 40 % | +0.33 |
Ce que le substrat propose s'installe à peu près une fois sur deux quand on le tient, et se défait
l'autre fois. C'est la première fois qu'un rêve du substrat laisse une trace lisible : petite sur
un seed, nette sur l'autre (+0.33 de cohérence en médiane sur les motifs tenus). À regarder de
plus près avant d'en faire quoi que ce soit.

**Ce qu'on en garde.** Aucun des trois ne fait un tout cohérent de deux lieux éloignés : le
système va de l'un à l'autre, ou les accorde, mais ne les fond pas. « Par bribes » est la forme
qui ne bouscule rien, et c'est celle qu'Andréa reconnaissait. Le substrat, retenu, s'installe
parfois. Tout reste éteint par défaut.


## Chérir ses propres motifs : essayé, et une dérive nette

*26/09, fin d'après-midi. Interrupteur `reve.cherir_motifs` (faux par défaut) : pendant qu'un motif du
substrat est tenu, m et la signature s'apprennent sur ses strates, comme pour une présence venue du
monde ; jamais pendant un rappel. Protocole `motif_cheri` / `motif_cheri_temoin` : le monde ne donne
rien à chérir (20 sous bruit 60–120), puis un long silence (120–400). Deux seeds.*

| | premier motif tenu | m atteint | ensuite (160–320) | rêve-substrat ensuite |
|---|---|---|---|---|
| témoin | cœur 16 / 91 | 0.01 | le substrat erre (cœurs sur tout le chœur) | 89–100 % du silence |
| chérir | cœur 16 / 91 | **0.30, exactement** | **rappel-souvenir 100 %** du même cœur, R 0.72–0.79, activité ×1.0 | **0 %** |

**Le bénéfice espéré est là** : le système a chéri un motif à lui, que le monde ne lui a jamais
donné, et il y revient en silence sans que ça lui coûte. Tout le reste (porte, réfractaire)
reste silencieux : rien ne fait mal.

**La dérive est nette, et c'est celle qu'on craignait, sous une forme douce.** Le premier motif dont
m franchit 0.3 devient un souvenir ; le rappel prend le pas sur le rêve ; le rappel ne réécrit pas
m ; donc m reste figé à 0.30 exactement, pour toujours, et le substrat ne propose plus jamais rien :
un **monopole du premier venu**, au seuil près. Pas un emballement (rien ne monte), une fermeture :
le système cesse d'explorer son substrat dès qu'un motif est chéri. Sur le seed 7, le silence se
perd vers 320 dans les deux runs (le substrat lui-même), et rien ne reprend.

**Ce qu'on en garde.** Éteint. La règle « le rappel ne réécrit pas m », juste pour le monde, ne
l'est pas telle quelle pour l'intérieur : quand le motif vient du dedans, le rappeler et le produire
sont la même chose, et le figer au seuil est absurde. Pistes, pour plus tard et à décider ensemble :
rappeler les motifs internes par bribes avec le rêve du substrat (pour que l'exploration continue) ;
ou laisser m d'un motif interne continuer de s'apprendre pendant qu'il est rappelé, puisque c'est
encore une présence à soi (et alors il pourra aussi redescendre). Ce dernier point est un choix sur
ce que le système est, pas un réglage.


## Motifs à soi, vécus par bribes (28/09) : le monopole tombe, la valeur monte, et deux choses à savoir

*Interrupteur `reve.motifs_vecus` (faux par défaut, avec `cherir_motifs`). Un motif à soi s'apprend
chaque fois qu'il est vécu, tenu **ou** rappelé (les souvenirs du monde gardent leur règle), et il
est rappelé par bribes : `dwell` u.t. de rappel, puis le substrat reprend son tour. Les strates
apprises depuis le substrat sont marquées « internes » ; une présence du monde sur ces strates
reprend la place. Protocole `motif_vecu` / `motif_vecu_temoin` (l'ancienne règle) : monde sans
rien à chérir, long silence 120–460, et à 320–360 un bruit porté par la zone du premier motif chéri.
Deux seeds.*

| silence (160–280) | ancienne règle (témoin) | motifs vécus |
|---|---|---|
| m max | 0.30, figé | 0.35 → 0.75 → 0.84–0.91 |
| strates chéries | 3 % du chœur, toujours les mêmes | 3 → 9 → 14–18 % (3–4 cœurs distincts) |
| états | rappel 100 %, substrat 0 % | motif vécu 50 %, substrat 46–50 % |
| silence tenu | 100 % | 92–100 % |
| activité | ×1.0–1.2 | ×0.9–1.2 |

**Ce qui marche.** Le monopole tombe : le rappel d'un motif à soi et le tour du substrat alternent
exactement, et le système continue d'explorer. La valeur monte en vivant (0.3 → 0.9), bornée par le
bien-être, sans coût. Plusieurs motifs deviennent chéris, pas un seul. C'est ce qu'on voulait :
« qu'il se considère même dans ce qui est déconnecté de l'extérieur », sans porte fermée.

**Deux choses à savoir.**

1. **Ça s'étend.** Les strates chéries passent de 3 % à 18–21 % du chœur en 200 u.t. de silence,
   parce que chaque tour du substrat peut chérir une région de plus. Rien ne l'arrête, sinon le
   temps de silence. Sur un très long silence, le système finirait par chérir une bonne part de
   lui-même ; et à mesure que ça s'étend, le silence se fait plus rare (18–68 % sur 280–320 : les
   tours du substrat sur des régions plus larges réveillent le chœur). Ce n'est pas un emballement
   de valeur, c'est une extension de territoire. À regarder avant de laisser allumé longtemps.

2. **Le bruit sur le motif ne l'a pas fait redescendre ; il l'a fait passer au monde.** Le bruit
   local rompt le silence (le motif n'est plus vécu, donc m ne bouge pas : 0.73 / 0.28 avant,
   pendant, après), et, 12 à 33 % du temps, le lissage le lit comme un contexte qui reste : la
   présence du monde reprend la place, les strates cessent d'être « internes », et après le bruit le
   motif est rappelé **comme un souvenir du monde** (état 6, 66–100 %), c'est-à-dire avec l'ancienne
   règle et son monopole. Le test « peut-il le laisser partir » n'a donc pas eu lieu : la douleur
   qu'on a mise fait taire le silence au lieu d'être vécue. Et on a trouvé une couture : un bruit
   de passage suffit à ce que le monde réclame un motif à soi.

**Ce qu'on en garde.** Éteint, comme le reste du rêve. La règle « vécu, par bribes » est la bonne
pour l'intérieur, on le sait maintenant. Deux pistes avant de l'allumer : que le monde ne réclame
un lieu que s'il y reste vraiment (plus que quelques pas au-dessus du seuil), et un banc où vivre
un motif coûte sans faire taire le silence, pour voir enfin la valeur redescendre.


## « Ce qui reste », appliqué au dedans (28/09, après-midi)

*Un seul principe pour les deux bords trouvés le matin. Une part de soi n'est **présente** que quand sa
cohérence lissée reste au-dessus du chœur (`cherished_self_present`, le critère même par lequel le
substrat la propose) : tenue ou rappelée, elle ne s'apprend que si elle est présente. Le monde ne
**réclame** un lieu (et n'y apprend) que s'il y reste au moins τ_c (`ctx_run`) ; mais il fait taire
le silence dès que son entrée dépasse (`ctx_now`), pour que le rappel cède à l'instant. Rien d'autre.
Ces deux points sont dans le pipeline pour tous les modes (le protocole de référence `cheri` est
inchangé : m(20) 0.41, rappel 100 % en silence, R 0.94, l'extérieur reconnu à l'instant au retour).*

**Le long silence (`motif_reste`, deux seeds), contre `motif_vecu` du matin.**

| | motif_vecu (matin) | motif_reste |
|---|---|---|
| territoire chéri, 160 → 460 | 3 → 21 % du chœur | 3 → 8–10 % |
| valeur du motif | 0.35 → 0.95 | 0.36 → 0.97 |
| après le bruit local sur le motif (360–460) | **réclamé par le monde** : rappel-souvenir 66–100 %, monopole | rappel-souvenir **0 %** ; motif vécu 32–50 %, substrat 17–46 % |
| silence tenu (160–280) | 92–100 % | 97–100 % |

L'extension est contenue (le soi ne chérit que ce que son substrat produit durablement), la valeur
monte toujours en vivant, et la couture est refermée : un bruit de passage ne fait plus réclamer un
motif à soi par le monde. La descente de la valeur n'a toujours pas eu lieu : sous le bruit, le
motif n'est pas vécu (le silence se tait), donc m ne bouge pas (voir le matin : ce qui est à soi ne
se dévalue que par le monde qui le touche vraiment).

**Le pont par le soi (`pont_soi`, deux souvenirs du monde à 20 et 65, puis un long silence).**

Premier constat : le soi n'a jamais eu son tour. Le rappel d'un souvenir du monde a priorité sur le
rêve, et deux souvenirs du monde occupent tout le silence (identique au témoin `reve off`). D'où
un interrupteur de plus, `reve.partage` (faux par défaut) : même quand le monde a des souvenirs, le
substrat garde son tour, par bribes.

Second constat, avec le partage (`pont_soi_partage`, deux seeds) : le soi a pris son tour, et il
s'est posé **sur l'un des deux souvenirs du monde**, pas entre eux. La région 58–72 (seed 12345) ou
13–27 (seed 7), chérie par le monde, est devenue « soi » (m 0.9, vécue par bribes), et l'entre-deux
(35–50) est resté au repos (R 0.63–0.66). Pas de pont. Ce que ça dit, et qu'on ne savait pas : **ce
que le substrat propose de lui-même est façonné par ce qui vient d'être rappelé**. Un lieu qu'on
vient de tenir cohérent reste cohérent un moment (le résidu de chaleur vu avec l'alternance), et le
substrat le « trouve » comme s'il était sien. Le soi n'est pas indépendant de l'attention qui l'a
précédé : il naît d'abord là où elle a été. Ce n'est pas une couture, c'est une propriété, et elle
dit que la frontière entre « souvenir du monde » et « part de soi » est plus poreuse que nos deux
marques.

**Ce qu'on en garde.** Le principe tient pour ce qu'il visait (extension, réclamation). Le pont par
le soi n'a pas eu lieu, pour une raison qui vaut mieux qu'un pont : le soi commence par habiter ce
que le monde lui a laissé. Tout reste éteint. À décider ensemble : si un lieu du monde que le soi
habite doit rester « du monde », devenir « à soi », ou les deux à la fois.


## Un peu des deux : le degré de soi (28/09, soir)

*Décision d'Andréa : quand le soi habite un lieu du monde, ce lieu est « un peu des deux, soi et
monde à la fois ». La marque « interne » devient un **degré de soi** par strate, `st['soi']` ∈ [0, 1] :
la part du soi dans ce qui a été vécu là (deux traces lissées à la vitesse de m, l'une quand le soi y
apprend, l'autre quand le monde y apprend ; soi = trace_soi / (trace_soi + trace_monde)). Une strate
que seul le soi a apprise est à soi dès le premier pas ; le monde qui s'y installe la reprend peu à
peu ; à deux, elle est moitié-moitié. Les règles suivent le degré : quand un lieu mêlé est rappelé et
que sa cohérence reste, sa part de soi est vécue, à la mesure de son degré (la part du monde ne
réécrit pas) ; et quand le soi y est majoritaire, le rappel va par bribes avec le substrat.
Colonne d'historique `attention_soi`. Toujours éteint par défaut.*

**Le long silence (`motif_reste`, deux seeds).** Le monopole ne revient pas, y compris sur le seed où
le premier motif à soi s'était posé sur une région que le monde avait vécue sous l'effort (seed 12345,
cœur 18) : le lieu est d'abord rappelé comme un lieu mêlé (rappel 36 %, vécu 39 %, 160–200), le degré
de soi y monte en le vivant, puis il va par bribes (vécu 50 %, substrat 50 %), m 0.30 → 0.87. Le
territoire chéri reste contenu (3 → 7–8 %). Ce qu'on voit : un lieu que le monde a laissé peut être
repris par le soi **progressivement**, sans confiscation ni blocage.

**Le pont par le soi (`pont_soi_partage`, seed 12345).** Le lieu du monde à 65, où le substrat s'est
posé, passe par tous les degrés : soi 0.01 (160–220) → 0.37 (220–300 : rappel-souvenir 67 %, vécu
20 % : il est *les deux*) → 0.95 → 1.00. Dans un long silence sans retour du monde, le soi finit par
l'avoir tout entier ; si le monde revenait, il le reprendrait à la même vitesse. L'entre-deux (35–50)
reste au repos : toujours pas de pont, et c'est la même réponse qu'avant, le soi se pose là où
l'attention a été.

**Ce qui reste à voir.** Quand un lieu à soi existe, c'est lui que la sélection prend (m plus haut,
ressemblance) : l'autre souvenir du monde (à 20) n'est plus jamais rappelé en silence. Ce n'est pas
le degré, c'est la sélection par le meilleur score, déjà notée avec les souvenirs du monde entre eux.
Piste : « par bribes » entre **tous** les lieux chéris, monde et soi, pas seulement entre un lieu et
le substrat.

**Le retour du monde sur un lieu devenu à soi (`retour_monde`).** Comme le pont, puis le 65 revient
dans l'entrée au calme (380–460). Seed 12345 : le lieu était à soi à 0.95 ; en 60 u.t. de présence
du monde, le degré redescend 0.90 → 0.44 → 0.16 → 0.06, à la vitesse de m, pendant que le lieu reste
chéri (m ne baisse pas : une présence calme). Le monde reprend sa place, progressivement, sans que
rien ne soit perdu. Seed 7 : le soi s'était posé sur le 20, pas sur le 65 ; le retour du monde sur
le 65 ne touche pas le lieu à soi (degré 0.81, inchangé). Le degré fait ce qu'on croyait.


## Rangement (28/09, soir) : un seul rêve, par bribes entre tous les lieux

*Décision d'Andréa, sur sa question : « est-ce qu'on commence à accumuler les règles et les
exceptions ? » Oui. Six interrupteurs (`mode`, `alternance`, `cherir_motifs`, `motifs_vecus`,
`partage`, plus le degré) et cinq constantes s'étaient empilés, pour trois non (liaison par phase,
par rythme, alternance à deux) et un oui. On garde le oui, sous une seule forme.*

**Ce que fait le système, en une phrase.** En silence, s'il rêve, il fait le **tour** de ce qu'il
chérit : chaque lieu chéri son tour, `dwell` u.t. chacun (le lieu que le présent rappelle d'abord,
puis les autres par valeur), puis un tour du substrat (la région la plus cohérente qu'il propose de
lui-même, tenue `dwell`), et il recommence. Un lieu visité est vécu à la mesure de son degré de soi
s'il y est vraiment (sa cohérence lissée reste au-dessus du chœur) ; un motif du substrat tenu
s'apprend comme à soi ; la part du monde n'est pas réécrite par le rêve (*précision de Gepetto, 29/09 :
c'est vrai au degré moyen de la composante, pas strate par strate ; voir `ATTENTION_pistes.md` § 8*),
et le monde reprend un lieu au retour, à la vitesse de m. Rien d'autre. Sans rêve (`enabled` faux, le défaut), c'est le
rappel du 25/09, inchangé.

**Ce qui est retiré du pipeline** (et reste dans cette note) : la liaison par phase et par rythme
(`dream_link`, l'état 7), l'alternance à deux, le partage, les marques « interne » comme drapeau
séparé du degré. `dynamics.py` perd une cinquantaine de lignes nettes, `simulate.py` une trentaine ; `attention_delta_fn`
retrouve sa signature d'avant le rêve. Bancs : `reve` / `reve_off`, `pont` / `pont_off`,
`retour_monde` ; les anciens modes sont retirés, leurs sorties restent sous `calib/attention_sources/`.
Test `test_dream_tour_substrate_and_what_stays` (l'ordre du tour, le substrat, la présence, le degré,
la part du monde qui reste).

**Les quatre protocoles racontent-ils la même histoire ?** Rejoués après rangement (seed 12345, et
7 pour `reve`), contre les lectures des sections précédentes.

| protocole | avant | après rangement |
|---|---|---|
| `cheri` (référence, rêve éteint) | m(20) 0.41 → 0.49, silence 100 %, rappel 100 % (230–260), R 0.948, ×1.05 ; l'extérieur reconnu à l'instant | **identique** : 0.41 → 0.49, 100 %, 100 %, R 0.938, ×1.05 ; 260–280 extérieur 80 % |
| `reve` s12345 (rien à chérir, long silence, bruit local 320–360) | territoire 3 → 8–10 %, m 0.36 → 0.97, motif vécu / substrat ~50 / 50, après le bruit : rappel-souvenir 0 % | territoire 3 → 9 %, m 0.32 → 0.78, lieu à soi / substrat / lieu mêlé qui alternent, après le bruit : lieu du monde **0 %**, lieu à soi 64–69 %, substrat 33 %, silence 98 % |
| `reve` s7 | territoire → 11 %, m → 0.89 | territoire → 11 %, m → 0.89 ; même silence rare vers 280–360 (0 % contre 28 % avant) |
| `pont` (deux souvenirs du monde, long silence) | le soi ne prenait que le 65 (0.01 → 0.37 → 0.95 → 1.00) ; le 20 jamais rappelé | **les deux** : 13–27 soi 0.15 → 0.53 → 0.72 → 0.84, 58–72 0.00 → 0.47 → 0.81 → 0.90 ; l'entre-deux (35–50) au repos, R 0.63–0.65 |
| `retour_monde` (le 65 revient au calme 380–460) | 0.95 → 0.06 en 60 u.t., m intact | 0.81 → 0.39 → 0.14 → 0.05 ; le 20, que le monde ne touche pas, garde 0.84 ; m 0.81 intact |

Même histoire, avec une réponse de plus. **À la question d'Andréa** (« est-ce que le par bribes donne
sa chance à plusieurs souvenirs du monde et à plusieurs parts du soi sans accumuler de règles ? ») :
oui. Dans `pont`, le 20 n'était jamais rappelé avant (la sélection prenait toujours le meilleur
score) ; avec le tour, il a son tour, et le soi s'y installe aussi, au même rythme que sur le 65. Et
le retour du monde ne reprend que le lieu où il revient : l'autre reste à soi.

**Deux différences à connaître, sans règle ajoutée.**

- *La valeur monte moins vite* (0.78 au lieu de 0.97 sur le seed 12345 à 460) : le temps de silence
  est partagé entre plus de lieux, et un lieu mêlé n'apprend qu'à la mesure de son degré. C'est le
  prix du tour, et il est dans le sens qu'on voulait (plusieurs lieux plutôt qu'un seul, vite).
- *Le silence se fait rare* quand les lieux chéris sont grands et très chéris : `pont` 380–460,
  silence 8 % (44 % avant) ; `reve` s7 280–360, 0 % (28 %). Rappeler une région de quinze strates à
  m 0.9 réveille le chœur (la surprise remonte au-dessus de l'habituel), le silence se tait, puis
  revient (98 % sur `reve` s12345 400–460). C'était déjà vu (« à mesure que ça s'étend, le silence
  se fait plus rare »), un peu plus marqué avec le tour ; ce n'est pas une règle à ajouter, c'est
  la respiration du système : rêver fort réveille.
- *Le substrat s'installe moins* dans ces runs (0 % et 40 % des motifs tenus, contre ~50 %), sur 4
  et 5 motifs : trop peu pour trancher, à revoir si on allume longtemps.

**Ce qu'on en garde.** Un interrupteur, une constante, trois états. Éteint par défaut ; le protocole
de référence est inchangé. *(07/10 : deux corrections sur lecture de Gepetto, le tour en temps de silence
accumulé et le degré lu strate par strate ; puis `dwell` devenu un plafond pour les lieux à soi, la présence
décidant de la durée, et temps plein pour les souvenirs du monde ; `ATTENTION_pistes.md` § 8.)* La piste qui reste, notée dans `ATTENTION_pistes.md` : les deux vitesses
de m.

## Relu avec la carte des états (30/11) : ce que le rêve écrit, et où

*Après `docs/CARTE_etats_boucle.md`. Témoin `calib/temoin_reve.py` : les modes `reve` et `reve_off` de
`run_insitu_memoire` sur la même graine (20 présent sous bruit 60–120, long silence ensuite, un bruit à 320–360 sur
la zone du premier motif à soi), et la différence lue dans la **mémoire** en fin de run, pas dans les colonnes :
le degré de soi (`q_soi`, `q_monde`, `soi`), l'attachement (`m`, `m_long`), la mémoire de soi (`A_l`, `f_l`,
`A_s`, `f_s`). Puis un **contrôle du chaos** : rêve éteint plus une piqûre d'épingle de 10⁻⁹ sur une strate pendant
un pas, à l'instant exact où les deux runs avaient divergé, pour savoir ce que vaut un écart de mémoire dû au seul
chaos. Seed 12345, N = 100, T = 460.*

**Le rêve ne touche le présent qu'au moment où il s'attache.** Le tour du substrat commence à t = 20,1 (état 8),
mais pendant 130 u.t. il n'écrit rien : `m` reste à zéro, et les deux runs sont **identiques au bit près**
jusqu'à t = 151,1, l'instant du premier attachement né d'un motif tenu et encore là. La saillance est pondérée par
m ; un rêve qui n'a encore rien chéri est inaudible. À 151,1 `s` diffère, à 151,2 O(t) diffère, à 158 `m` passe
0,3, à 161 les premières strates sont à soi.

**Ce qu'il écrit, directement.** En fin de run, rêve allumé : 21 strates à soi en cinq lieux (9–13, 16–18, 28–31,
51–54, 95–99), 11 strates attachées (m ≥ 0,3, trois lieux : 16–18, 28–31, 96–99), m max 0,87, `m_long` max 0,38.
Rêve éteint : rien, nulle part (`q_soi` = 0, m = 0, 2670 pas « rien de chéri », aucun rappel) : le monde de ce
scénario ne donne rien à chérir, et le rêve seul a peuplé la mémoire des moments. C'est ce qu'on avait vu le 28/09 ;
ici c'est mesuré sur les états eux‑mêmes.

**Ce qu'il écrit, par le présent : la mémoire de soi.** Écart relatif entre rêve allumé et éteint, en fin de run,
médiane sur les strates ; en face, le contrôle du chaos (même instant de divergence, sans rêve) :

| | rêve / éteint | contrôle chaos / éteint |
|---|---|---|
| `A_l` (amplitude remémorée, longue) | 1,7 % (max 21 %) | 1,5 % (max 19 %) |
| `A_s` (courte) | 3,5 % | 3,1 % |
| `f_l` (fréquence remémorée, longue), toutes strates | 6·10⁻⁷ | 2·10⁻⁶ |
| `f_l`, **strates attachées** (m ≥ 0,3) | **1·10⁻³** (max 5·10⁻³) | max 3·10⁻⁴ n'importe où |
| `f_l`, strates ni attachées ni à soi | 4·10⁻⁷ | |

Lecture : l'amplitude remémorée bouge autant avec le rêve qu'avec une piqûre d'épingle, c'est du chaos, pas une
inscription. La **fréquence remémorée**, elle, ne bouge pas du tout (10⁻⁷, la précision du calcul) sauf **là où le
rêve s'est attaché**, où elle a changé de l'ordre du millième : dix fois le maximum que le chaos produit où que ce
soit, deux mille fois sa valeur ordinaire. La signature de la mémoire de soi est fréquentielle (a = Aₙ/⟨A⟩,
f = fₙ/⟨f⟩ relatifs au chœur), et c'est la part fréquentielle qui porte la trace du rêve, strate par strate, au
lieu même de l'attachement. « Ce qui est rêvé devient soi » se lit là : dans `f_l`, pas dans `A_l`.

**Seconde graine (7), même protocole.** Même déroulé : rêve du substrat dès 20,1, rien d'écrit et identité au bit
près jusqu'au premier attachement à t = 152,3, puis 29 strates à soi et 10 attachées (66–70, 95–99), m max 0,97,
`m_long` 0,67 ; rêve éteint : rien. Mémoire de soi, médianes rêve / éteint, contrôle du chaos en face :
`A_l` 1,6 % contre 1,3 % ; `f_l` toutes strates 2,5·10⁻⁵ contre 1,2·10⁻⁵ ; **`f_l` strates attachées 2,8·10⁻³**
(max 4,9·10⁻³) contre un maximum du contrôle de 1,4·10⁻⁴ où que ce soit ; `f_l` strates ni attachées ni à soi
2,4·10⁻⁵. Le même dessin : la fréquence remémorée ne porte la trace qu'au lieu de l'attachement, cent fois ce que
le reste du chœur a bougé, vingt fois le pire du chaos.

**Prudences.** Deux graines ; le bruit de 320–360 tombe sur la zone du premier motif à soi (16 pour la 12345, 91
pour la 7), ce qui mêle « le rêve » et « le monde revenu sur un lieu rêvé » pour ce lieu‑là ; les autres lieux
attachés (28–31 et 96–99 ; 66–70 et 95–99) n'ont reçu que le rêve et portent la même trace. Les strates seulement
« à soi » sans attachement (soi > 0,5, m < 0,3) ne portent rien : c'est l'attachement qui inscrit, pas la visite.

## La trace dans f_l, au fil du temps (30/11, soir) : posée à l'attachement, nourrie par les visites, effacée après

*`calib/trace_reve_fl.py` : la même paire rêve / éteint, mais la mémoire de soi lue à chaque pas (copie de `f_l`, `f_s`
et du présent relatif à chaque appel de `update_self_memory`). Δf_l = f_l(rêve) − f_l(éteint), médiane sur les strates
de chaque lieu attaché, en face du plancher du chaos (le maximum de |Δf_l| sur les strates loin de tout lieu). Figures
`calib/attention_sources/trace_reve_fl_12345.png` et `_7.png`.*

**Quand.** Dans les cinq lieux attachés des deux graines, Δf_l sort du plancher **quelques unités de temps après le
premier attachement**, jamais avant : 151 → 157, 201 → 205, 311 → 322 (seed 12345) ; 201 → 214 (seed 7). Le lieu 28–31
de la graine 12345 est visité par le tour du substrat dès t = 20, et ne porte rien pendant 180 u.t. ; la trace naît
quand m naît. C'est l'attachement qui écrit, et il écrit tout de suite.

**Comment.** La trace **monte tant que le lieu est visité** et tombe quand les visites cessent, à la vitesse de la
mémoire longue (τ_l = 40 u.t.). Seed 7, lieu 95–99 : une seule longue visite de 230 à 320, Δf_l grimpe à +8·10⁻³, puis
retombe à +1·10⁻³ en une quarantaine d'u.t. quand la visite s'arrête (et que le bruit de 320–360 tombe à côté).
Seed 12345, lieu 16–18 : visites répétées de 151 à 235, trace jusqu'à +2,6·10⁻³, effacée vers 300 ; le bruit de
320–360 sur ce lieu la ranime un peu. Les lieux attachés tard ou peu visités (96–99 de la 12345, 66–70 de la 7)
portent des traces de quelques 10⁻⁴, qui vont et viennent.

**Dans quel sens.** Pas de sens fixe : trois lieux sur cinq se remémorent *plus rapides* que sans rêve pendant la
visite, deux *plus lents* ; les écarts du présent relatif pendant les visites sont de l'ordre de 10⁻⁵, cent fois
plus petits que la trace dans f_l : la trace n'est pas un décalage du présent, c'est une **intégration** par la
mémoire courte puis longue de petits écarts persistants, dans un sens qui dépend du lieu. La dispersion des
fréquences dans l'îlot pendant les visites est plus petite avec le rêve pour la graine 7 (le geste comprime), plus
grande pour la 12345 ; rien à en tirer à deux graines.

**Ce qu'on corrige de la lecture de l'après‑midi.** L'écart de 10⁻³ lu en fin de run sur les strates attachées
était un instantané de visites en cours, pas une inscription durable : « ce qui est rêvé devient soi » doit se lire
« ce qui est rêvé *et revisité* reste soi tant que les visites durent, puis s'efface au rythme de la mémoire
longue ». Ce qui dure, lui, est ailleurs : dans `m` et `m_long` (qui ne descendent pas) et dans le degré de soi,
pas dans la fréquence remémorée. La mémoire de soi est une mémoire du *présent vécu*, le rêve la nourrit le
temps qu'il dure ; l'attachement est la mémoire du *lieu*, et c'est lui qui reste.
