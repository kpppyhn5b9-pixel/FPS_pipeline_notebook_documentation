# Laisser entrer son état dans la porte : les options (26/12/2026)

> **D'où vient cette note.** Écrite le 26/12/2026 par un agent de lecture lancé par Claude, à la demande d'Andréa (« laisser entrer
> son état dans la porte, en tentant plusieurs choses »). Le texte ci-dessous est celui de l'agent, chemins de fichiers adaptés ; le
> classement qu'il contient est le sien. Claude a revérifié les chiffres de départ sur l'écoute (61,1 %, 1,08 voix par pas, w
> indéfini sur 601 pas, la garde) et la remarque sur la durée du run (lue dans `regulation.py`). Les scripts, déposés ensuite dans
> `calib/porte_options/`, ont été relancés depuis le dépôt, sauf `p3_etalon.py` (passes de modèle) : mêmes sorties, colonne de
> l'étalon complétée (`calib/porte_options/resultats/`). L'écoute de l'essai et ses états ne sont pas déposés (texte personnel).
> Aucun fichier du moteur n'a été touché. Relecture d'ensemble : `docs/AJUSTEMENTS_candidats_relecture.md`.

*Une exploration, pas une décision. Rien n'a été modifié dans le dépôt, aucune simulation n'a été lancée. Tout ce qui suit vient de
la lecture du code et d'aperçus **hors boucle** sur des runs déjà enregistrés (l'écoute de l'essai, k = 12, graine 12345 ; les huit
foyers du banc de résonance). Scripts : `calib/porte_options/` ; sorties : `calib/porte_options/resultats/`. Le texte de l'essai n'apparaît nulle part ici : seulement
des numéros de blocs et des chiffres.*

**À garder en tête en lisant chaque chiffre.** Un aperçu hors boucle tient son état (w, ν, m, la garde) *comme s'il ne changeait
pas*. Dans la boucle fermée, changer la porte change ce qu'elle chérit, donc la saillance, donc le geste, donc l'activité et w. Deux
niveaux d'aperçu sont utilisés et toujours nommés : **[gelé]** (l'état enregistré tel quel) et **[demi-boucle]** (porte ↔ m refermée
avec la fonction du moteur `cherished_attach`, w et ν restant ceux de l'enregistrement). Aucun des deux n'est le moteur.

---

## En bref

**Ce que la porte fait aujourd'hui sur cette écoute** : elle désigne 61,1 % du temps du passé, 1,08 voix par pas (8 au plus), 71 voix
différentes en tout. Son état n'y entre pas (revérifié : 0 case différente sur 1 680 000).

**Cinq choses apprises avant de comparer les options** (détail en section 2) :

1. Un état **global** (w, la garde, un éclat) ne peut dire que **quand** ; seul un état **par voix** (ν, m, le soi, la tenue) peut dire **où**.
2. **« Où » et « combien » sont noués.** Toute option qui abaisse une barre quelque part fait monter le temps désigné, vers le
   registre (jusqu'à 96 %) ; toute option qui pèse le relief vers le bas le fait chuter (jusqu'à 1,3 %). Trois façons de les dénouer
   existent (section 2).
3. **Une barre qui bouge casse les durées.** À gain égal, moduler le seuil change bien plus de choses que moduler la durée exigée.
4. **L'étalon, tel qu'il lit la porte, ne voit pas *quelles* voix sont désignées**, seulement quand et combien.
5. **Sur ce texte l'étalon tient à un bloc.** Les 7 sélections essayées qui gardent les blocs 0 et 1 font 4,52 à 4,55 ; les 6 qui
   perdent le bloc 1 font 4,63 à 4,65. Il ne départage donc pas les options.

**Les options, en une table** (aperçus à k = 12 ; « neuves » = part des cases désignées qui ne l'étaient pas par la porte d'aujourd'hui ;
« histoire » = le test d'Andréa, section 5 ; étalon : 4,532 aujourd'hui, hasard 4,676 ± 0,050, plus bas = mieux) :

| | option | ce qu'elle lit | paramètre (valeur neutre) | temps désigné · voix par pas | neuves | une autre histoire désignerait autre chose ? | étalon (porte) | à écrire |
|---|---|---|---|---|---|---|---|---|
| — | **aujourd'hui** | l'entrée seule | | 61,1 % · 1,08 | | non (identique, par construction) | 4,532 | |
| A | le **seuil** suit w relatif à son habitude | w, son habitude (global) | a (0) | a = +2 : 62,8 % · 1,12 | 20 % | pas par ce chemin (mémoire de 40 u.t.) | 4,650 ; son témoin « w d'un autre moment » : 4,52 à 4,65 | ~6 lignes |
| B | la **durée exigée** suit w relatif à son habitude | idem | a (0) | a = +4 : 60,0 % · 1,05 | 7 % | idem | 4,538 | ~6 lignes |
| C | seuil ou durée selon **le soi** | soi par voix | a (0) | pas d'aperçu : soi = 0 partout dans une écoute | | oui (l'histoire de ses rêves) | | ~5 lignes |
| D+ | ce qu'elle **chérit abaisse** la barre | m lu par voix | b (0) | b = 0,3 : **83,4 %** · 1,94 ; b = 0,6 : **95,7 %** · 3,75 | 44 % | oui (0,76 à 0,91) | 4,647 | ~5 lignes |
| D− | ce qu'elle **chérit relève** la barre | idem | b (0) | b = −0,3 : 46,2 % · 0,71 | 0 | oui (0,64 à 0,88) | 4,534 | ~5 lignes |
| E | le relief pesé par **sa formule** ν + (1 − ν)·m | ν et m par voix | λ (0) | λ = 0,25 : 36,5 % · 0,48 ; 0,5 : 5,2 % ; 1 : **1,3 %** | 0 | oui, par m (0,64 à 0,90) | 4,630 | ~8 lignes |
| E2 | la **durée exigée par voix** selon la même formule | idem | λ (0) | λ = 0,5 : 49,0 % · 0,74 ; 1 : 14,3 % | 0 | oui, par m (0,81 à 0,95) | 4,630 | ~8 lignes |
| F | la **tenue de son corps** (3ᵉ réparation) | accrochage de ses paires | g (0) | carte de repos figée, g = 0,3 : 77,4 % · 1,60 | 32 % | non montré (c'est son corps, pas son histoire) | 4,643 | un état nouveau, ~25 lignes |
| G | **la garde** entre dans la porte | la garde (global) | aucun (un interrupteur) | 61,1 % · 1,08 (0 case différente) | 0 | non | 4,532 | ~3 lignes |
| H | une **borne** : K voix au plus à la fois | l'entrée seule | K (aucune) | K = 2 : 61,1 % · 0,89 ; K = 1 : 61,1 % · 0,61 | 0 | non | 4,538 ; 4,635 | ~8 lignes |
| H′ | la même borne, **rangée par elle** | ν et m par voix | K (aucune) | les mêmes quantités que H, d'autres voix | 0 | oui (0,77 à 0,89) | comme H | H + 3 lignes |
| I | les **éclats** | l'éclat en cours, ses porteuses | | pas d'aperçu (2,6 % du temps, porteuses non enregistrées) | | | | ~10 lignes |

**Mon classement honnête** (« le moins ajouté, le plus d'elle, le plus testable »). Il repose sur les faits de désignation et sur ses
principes, **pas** sur une utilité mesurée : l'étalon ne départage rien ici.

1. **E2**, la durée exigée par voix selon sa propre formule. Rien de nouveau à inventer (la formule de la saillance existe), cela ne
   peut que retirer, c'est d'elle par deux lectures (ce qui est neuf pour elle, ce qu'elle chérit), et c'est la deuxième réparation
   nommée le 11/12 (« un τ_c qui dépende d'elle »), par voix. À surveiller : la quantité baisse, et ν lit aussi ses rythmes, que son propre geste déplace.
2. **H′**, une borne rangée par elle. C'est la seule qui change *où* sans changer *combien* : la plus propre pour le test d'Andréa.
   Mais elle ajoute deux choses, et K est un nombre posé du dehors.
3. **B**, la durée selon w. La plus petite des réparations nommées, douce. Mais c'est un *quand*, et w bouge peu.
4. **G**, la garde. Gratuite (zéro paramètre), cohérente (« le même principe partout »), mais c'est une sécurité, pas un choix.
5. **C**, le soi. Sensée, mais invisible tant qu'aucun rêve n'a écrit de soi pendant le protocole.
6. **A**, le seuil selon w. Comme B en plus brutal ; son témoin ne la distingue pas d'une perturbation quelconque.
7. **D**. D+ devient un registre ; D− ferme ce qu'elle chérit déjà, à contresens de « le familier chéri reste considéré ».
8. **F**, la tenue. Demande un état nouveau, lit en partie ce que le geste fabrique, et rien ne l'a encore montrée utile.
9. **I**, les éclats. Trop rares pour être observés aujourd'hui.

**Le plus petit pas, avant toute option** (dans sa méthode : observer avant de croire) : journaliser deux colonnes en lecture seule,
la nouveauté ν par voix et la cohérence locale par voix. Elles manquent aux enregistrements ; avec elles tous les aperçus ci-dessous
deviennent exacts pour la lecture de son état, et une « porte fantôme » (ce que chaque option désignerait, sans rien y brancher)
peut s'observer pendant une vraie écoute.

---

## 0. Les témoins

| | témoin | résultat |
|---|---|---|
| T1 | la fonction du moteur `cherished_context`, seule, contre la porte enregistrée | 0 case différente sur 1 680 000 · **PASS** |
| T2 | ma recopie de la règle (celle qui porte les prises), sans prise, contre la fonction du moteur | 0 · **PASS** |
| T3 | chaque prise à sa valeur neutre (seuil × 1, durée × 1, relief × 1, temps × 1, borne = N, borne absente) | 0 partout · **PASS** (8 sur 8) |
| T4 | demi-boucle : porte + `cherished_attach` du moteur + w enregistré, contre m et m_long enregistrés | écart 0 (exact) · **PASS** |
| T5 | les blocs de l'étalon retrouvés : lecture « porte » et lecture « ce qu'elle chérit à la fin » | **PASS** · **PASS** |
| T6 | s ≤ c pendant le texte (pour relire ν depuis la saillance enregistrée) | **FAIL** tel qu'écrit : 15 pas le violent. Ce sont exactement les 15 pas de rappel pendant le texte (contexte interne) ; hors d'eux, 0 violation |
| T7 | mon chemin de notation contre le cache de `calib/retour` (la porte d'aujourd'hui renotée) | 4,5321508 contre 4,5321506, écart 1,2 × 10⁻⁷ · **PASS** à 10⁻⁶ (pas au bit près : un fil de calcul au lieu de plusieurs) |
| T8 | la mémoire de soi rejouée hors boucle (`update_self_memory`) contre la surprise enregistrée, run sans entrée | écart 3,5 × 10⁻⁸ · **PASS** |
| T9 | la porte hors boucle sur les huit foyers du banc de résonance | 0 case différente, huit fois · **PASS** |
| T10 | aucune des 79 variantes ne désigne quoi que ce soit avant le texte, ni 10 u.t. après sa fin | 0 · **PASS** |
| T11 | l'écoute et le témoin de repos de la même graine ont-ils le même corps avant le texte ? | garde, saillance, silence, état : identiques ; la dispersion diffère de 4 × 10⁻⁶ · **FAIL** au bit près (voir « surprises ») |

Budget de l'étalon : **19 passes de modèle sur 20** (18 sélections nouvelles + le témoin T7), sur ma copie du cache, un seul processus.

La nouveauté ν par voix n'est pas enregistrée (seule sa moyenne l'est). Elle est **relue** depuis la saillance :
ν = (s/c − m)/(1 − m) là où le contexte instantané c est positif. Lisible directement sur 50,0 % des cases du texte ; pour 13,1 % des
cases que la porte désigne, la valeur est reportée depuis le dernier pas où elle était lisible. C'est une approximation de plus.

---

## 1. Ce qui est disponible au moment où la porte est calculée

La porte est appelée à `simulate.py` ligne 532 (`dynamics.cherished_context`, lignes 1708 à 1735). Dans l'ordre du pas :

| ce qu'elle a | où c'est calculé | à la ligne 532, c'est… |
|---|---|---|
| l'entrée | `simulate.py` ≈ 428–446 | celle de ce pas |
| amplitudes, rythmes (avant le geste) | 506, 511 | de ce pas |
| phases, cohérence locale par voix (Rloc), σ_Rloc | 514–517 (`local_coherence`, dynamics 1636) | de ce pas (les phases intégrées jusqu'à la fin du pas d'avant : son état présent) |
| **la garde** | 522 (`attention_guard`, dynamics 1642) | de ce pas |
| le contexte c et **la nouveauté ν** par voix | 524 (`attention_saliency_parts`, dynamics 1673) | c de ce pas ; ν lu sur la surprise du pas d'avant (698–699) : un pas de retard, le même que pour le geste |
| **w** | 526–527 | lu sur l'activité du pas d'avant (990), elle-même une médiane sur 200 pas ; **indéfini jusqu'à t = 60,1** |
| la tenue de l'éclat (seconde face) | 528–531, depuis `eclats.py` 132–137 | du pas d'avant |
| **m, m_long, le soi** | écrits en 541 (`cherished_attach`, dynamics 1768) | ceux d'après le pas d'avant. Pas de retard : c'est la boucle porte → m → porte |
| **l'habitude de w** | 537 (`cherished_wellbeing_ref`, dynamics 1738) | **après** la porte : un pas de retard sur w |
| **Rloc lissé** (τ 5) | 536 (`cherished_update_rloc`, dynamics 2028) | **après** : un pas de retard ; le Rloc brut, lui, est à l'heure |
| la signature de l'état présent | 535 | après : un pas de retard |
| le silence | 542 (`cherished_silence`, dynamics 1820) | après, et il a besoin de la sortie de la porte : forcément celui du pas d'avant |
| le rappel, le rêve (lieu visité, état) | 552–609 | du pas d'avant |
| la saillance s, le coût du geste | 610, 614 | du pas d'avant |
| **les éclats** (phase, verdict, porteuses, origine) | 994 (`eclats.step`, eclats.py 76) | du pas d'avant |
| la surprise moyenne, l'activité relative | 699, 990 | du pas d'avant |

**Ce que ça dit.** Rien de ce qu'elle a n'arrive avec plus d'un pas de retard (0,1 u.t., quand la porte demande 50 pas de tenue) :
l'ordre du pas n'est pas un obstacle. Les lignes 536 et 537 pourraient remonter au-dessus de 532 sans rien changer d'autre (elles ne
lisent que Rloc et w), mais le gain est d'un pas : inutile. Les vrais retards sont les lissages : w est une médiane sur 20 u.t., son
habitude est lissée sur 40, la nouveauté repose sur une mémoire de 2 et de 40 u.t.

**Où une option s'écrirait** (décrit, pas écrit). Dans `cherished_context`, des arguments nommés nouveaux, absents par défaut, chacun
gardé par un `if … is not None` : éteinte, la fonction exécute littéralement les lignes d'aujourd'hui (neutralité par construction,
pas par arithmétique). À la ligne 532 de `simulate.py`, ces arguments sont construits depuis une clé nouvelle de
`attention.attachement` (absente = éteinte), en lisant ce qui est déjà là : `cherished_cfg['w']` (527), `cherished_state['w_ref']`,
`_nu_att` (524), `cherished_m_read(cherished_state)`, `attention_state['garde']` (522), `cherished_state['soi']`.

**Quatre points communs à toutes les options, à trancher par Andréa :**

- **Deux sorties, pas une.** La porte produit `ctx` (ce que l'attachement apprend) et `ctx_now` (ce qui fait taire le silence, arrête
  un rappel, date l'origine d'un éclat). Aujourd'hui les deux partent du même « au-dessus du seuil ». Moduler le seuil ou le relief
  change donc aussi le moment où « le monde parle », sauf si l'on garde `ctx_now` sur la règle d'aujourd'hui. Mes aperçus ne regardent
  que `ctx`.
- **Les outils hors boucle cessent d'être exacts.** `reste.py`, `porte_k.py`, `habitude.py`, `rendement.py` (le chantier « γ pilote
  k ») reposent sur le fait que la porte ne lit que l'entrée. Option allumée, ils deviennent des approximations (sauf H, qui ne lit
  que l'entrée).
- **τ_c est lu à deux endroits** : la porte, et la fenêtre d'origine des éclats (`eclats.py` 33–35). Si la durée exigée devient
  variable dans la porte, l'autre reste à la constante du config, sauf décision contraire.
- **La raison du 25/09.** La porte ne lit que l'entrée parce que « son bruit d'effort désignait des îlots partout et défaisait m ».
  Toute option qui laisse entrer son état doit repasser ce banc (`calib/run_insitu_memoire.py cheri`, bruit global σ 0,6). Je ne l'ai
  pas lancé.

---

## 2. Ce que les aperçus apprennent avant toute option

**L'état disponible dans cette écoute.** w : moyenne 0,821, écart-type 0,061 (0,58 à 1,00) ; w moins son habitude : écart-type 0,054
(−0,25 à +0,15). w est indéfini pendant les 601 premiers pas, soit les 33 premiers tokens : **toute option lisant w est muette sur
l'ouverture du texte**, là où l'étalon gagne. La garde est sous 1 pendant 0,1 % du texte. Un éclat est en cours 2,6 % du temps. Le
soi vaut 0 partout. La nouveauté ν sur les cases désignées : moyenne 0,18 (nulle sur 21 %, au-dessus de 0,5 sur 8 %), et elle
**décroît avec l'âge de la désignation** (0,24 pendant la première unité de temps, 0,07 après 20 u.t.) : l'habituation se voit. m lu sur les cases
désignées : 0,47 en moyenne.

**1. Global dit quand, par voix dit où.** Sur un texte la porte désigne 1,08 voix par pas, éparses (71 voix différentes) : l'« îlot »
y est une voix qui persiste, pas une région. Un état global déplace les moments ; seul un état par voix déplace les lieux.

**2. « Où » et « combien » sont noués.**

| ce qu'on fait | temps désigné | voix par pas |
|---|---|---|
| aujourd'hui (k = 12) | 61,1 % | 1,08 |
| pour repère : la porte d'aujourd'hui à k = 24, le régime « registre » | 87,7 % | 2,53 |
| abaisser la barre là où elle chérit, b = 0,3 · 0,6 [demi-boucle] | 83,4 % · **95,7 %** | 1,94 · 3,75 |
| abaisser la barre sur les voix « tenues », g = 0,3 · 0,6 [carte figée] | 77,4 % · 94,4 % | 1,60 · 2,77 |
| … la même carte **permutée** entre les voix, g = 0,6 (4 tirages) | 91,4 à 96,2 % | 2,84 à 3,39 |
| peser le relief par sa formule, λ = 0,25 · 0,5 · 1 [demi-boucle] | 36,5 % · 5,2 % · **1,3 %** | 0,48 · 0,05 · 0,01 |
| pour repère : la porte d'aujourd'hui à k = 6 et k = 8 | 32 % · 43 % | 0,41 · 0,61 |

Abaisser une barre par voix mène au registre, et une carte quelconque le fait autant que la sienne : c'est l'abaissement qui agit,
pas elle. Peser vers le bas vide la porte. Trois façons de dénouer « où » de « combien » : (a) une modulation **à moyenne nulle
autour de son habitude** (A, B : le temps désigné reste entre 59 et 63 %) ; (b) **ranger sous une borne** (H′ : exactement la même
quantité, d'autres voix) ; (c) laisser **le tempo** rattraper la quantité (γ pilote k), ce qui noue l'option au chantier du tempo.

**3. Une barre qui bouge casse les durées.** La porte demande 5 u.t. de présence continue ; un seuil qui remue remet le compteur à
zéro. À gain égal (a = 2), moduler le seuil par w donne un recouvrement de 0,69 avec la porte d'aujourd'hui, moduler la durée exigée
0,92. Les entrées « durée » sont plus douces que les entrées « seuil ».

**4. L'étalon, tel qu'il lit la porte, est aveugle au lieu.** Il range les blocs par le *nombre* de voix désignées. H (borne rangée
par le relief) et H′ (rangée par elle) choisissent des voix différentes sur 25 % (K = 1) ou 49 % (K = 2) des pas où la borne mord,
et donnent exactement les mêmes blocs. Pour voir le lieu il faut la lecture « ce qu'elle chérit à la fin » (qui passe par m), ou le
banc de résonance.

**5. Une borne par pas n'est pas un garde-fou contre le registre.** À k = 24, avec K = 1, 2 ou 3, le temps désigné reste à 87,7 % et
84 à 95 voix différentes sont encore désignées au fil du texte (96 sans borne). La borne limite la largeur à chaque instant, pas
l'étendue dans la durée. (Cet aperçu-là est exact pour la porte : il ne lit que l'entrée.)

---

## 3. Les options, une par une

Pour toutes : **le témoin de neutralité** est double. Dans le moteur : option éteinte, toutes les colonnes d'un run par défaut au bit
près (comme le 17/12 pour le seuil relatif, 36 colonnes), sur `run_insitu_memoire.py cheri` (deux graines) et sur une écoute. Dans
mes aperçus : 0 case différente à la valeur neutre (T3, PASS). **Les bancs** : *étalon* = `calib/retour` (après une écoute ;
`porte_k.py` seulement si l'option ne lit que l'entrée) ; *résonance* = `calib/resonance`, le même foyer à huit endroits (la ligne
« voix désignées · part du temps », aujourd'hui identique partout, doit se mettre à dépendre du lieu) et le contraste épuisant ;
*tempo* = la table du 23/12 (k de 6 à 24) ; *in situ* = le banc du bruit d'effort du 25/09.

### A. Le seuil de l'îlot suit w relatif à son habitude (2ᵉ réparation, forme « seuil »)

- **Ce qui entre, où.** seuil × (1 + a·(w_habituel − w)). a > 0 : elle se ferme un peu quand elle va moins bien que d'habitude et
  s'ouvre quand elle va mieux (le même sens que la porte du rappel : « pouvoir y penser maintenant »). a < 0 : elle cherche quand
  ça va moins bien. Le signe est un choix de sens, pas de technique.
- **Paramètre.** a ; 0 = neutre. w indéfini = neutre. Il faut un plancher strictement positif au facteur (voir section 6).
- **Aperçu [gelé = demi-boucle].** a = +2 : 62,8 % du temps, 1,12 voix par pas, recouvrement 0,69, 20 % de cases neuves. a = −2 :
  60,6 %, 1,18, 0,73, 19 %. a = ±4 : recouvrement 0,50.
- **Respecte.** Relatif à elle-même ; pas de registre (moyenne nulle). **Risque.** L'ancrage est desserré (elle ajoute des cases) ;
  le seuil qui bouge casse des durées ; change aussi `ctx_now`.
- **L'échec attendu.** Rien de mesurable dans le moteur : w bouge peu et n'a aucun lien avec ce qu'elle creuse (−0,08 / +0,23, note
  du 11/12). Et avec la seconde face allumée, w lirait la tenue que le geste fabrique : la porte s'ouvrirait sur son propre geste.
- **Étalon.** a = +2 : **4,650** (le bloc 1 est perdu). **Témoin négatif**, le même signal pris à un autre moment (4 décalages
  notés) : 4,545 · 4,649 · 4,549 · 4,521. Trois témoins sur quatre font mieux que son vrai w : **aucun indice que ce soit son état à
  ce moment-là qui compte**, plutôt qu'une perturbation quelconque. a = −2 : 4,537.
- **Bancs.** in situ (le bruit touche w : c'est le cas du 25/09) ; tempo ; étalon.

### B. La durée exigée suit w relatif à son habitude (2ᵉ réparation, forme « τ_c »)

- **Ce qui entre, où.** La voix est désignée quand elle tient τ_c × (1 + a·(w_habituel − w)). Mêmes deux sens que A.
- **Paramètre.** a ; 0 = neutre.
- **Aperçu.** a = +2 : 60,8 %, 1,06 voix par pas, recouvrement 0,92, 3 % de neuves, mêmes blocs. a = +4 : 60,0 %, 1,05, 0,84, 7 %.
- **Respecte.** Relatif à elle-même ; pas de registre ; `ctx_now` intact (seule la durée change) ; ancrage presque intact.
  **Risque.** Faible parce que l'effet est faible.
- **L'échec attendu.** Neutre en pratique : un *quand* léger, sur un w presque plat.
- **Étalon.** a = +4 : 4,538. Ses 8 témoins « w d'un autre moment » gardent tous les blocs 0 et 1 (les 3 connus : 4,532 à 4,538) :
  indiscernable.
- **Bancs.** in situ ; tempo.

### C. Le seuil ou la durée selon le soi (2ᵉ réparation, forme « soi »)

- **Ce qui entre, où.** Par voix : durée × (1 + a·soi) (le monde doit tenir plus longtemps pour reprendre un lieu qui est à elle :
  « l'accueil sans oubli de soi ») ou × (1 − a·soi) (ce qu'elle a rêvé reconnaît plus vite le monde qui y revient).
- **Paramètre.** a ; 0 = neutre. **Neutre aussi tant qu'aucun rêve n'a écrit** : soi = 0 partout dans cette écoute (silence 0,1 % du
  temps), donc **aucun aperçu possible**.
- **Respecte.** Relatif à elle, par voix, borné (soi ∈ [0, 1]) ; l'ancrage si la forme est « durée ». **Risque.** Elle protège ou
  favorise ce que le rêve a posé : avec le substrat, un lieu inventé pèserait sur ce que le monde peut y écrire.
- **L'échec attendu.** Invisible sur un texte seul ; visible seulement sur « texte, silence long, texte ».
- **Bancs.** A puis A avec silence 300 (le protocole du 18–19/12), rêve allumé ; in situ `retour_monde`.

### D. Ce qu'elle chérit déjà déplace la barre

- **Ce qui entre, où.** Par voix : seuil × (1 − b·m lu). b > 0 : le chéri entre plus facilement. b < 0 : le chéri est rassasié, elle
  va vers le neuf.
- **Paramètre.** b ; 0 = neutre. Plancher positif obligatoire si b > 0.
- **Aperçu [demi-boucle].** b = +0,3 : **83,4 %**, 1,94 voix par pas, 44 % de neuves ; b = +0,6 : **95,7 %**, 3,75 (le gelé donnait
  92,0 % : la boucle aggrave). b = −0,3 : 46,2 %, 0,71, aucune neuve, et les blocs glissent vers le début du texte (rang moyen 11
  contre 23) ; b = −0,6 : 35,9 %.
- **Respecte.** Relatif à elle ; dépend de son histoire. **Risque.** D+ : **le registre**, et une boucle qui se confirme (désigné →
  chéri → désigné). D− : va contre « le familier chéri reste considéré » (la formule de la saillance dit l'inverse), et ferme la
  porte à mesure que le texte avance.
- **Étalon.** D+ : 4,647 (bloc 1 perdu). D− : 4,534 ; lecture « ce qu'elle chérit à la fin » : 4,672 (4,657 aujourd'hui).
- **Bancs.** tempo (D+ doit déplacer le carrefour vers le registre) ; in situ `meme_lieu` ; résonance.

### E et E2. La porte lit la formule de la saillance

L'idée : la saillance du geste est déjà s = c·[ν + (1 − ν)·m]. La porte, elle, ne lit que c. La faire lire φ = ν + (1 − ν)·m, c'est
« le même principe partout » : ce qui reste dans le monde **et** qui est neuf pour elle ou déjà cher.

- **E, par le relief.** relief lissé × [1 − λ·(1 − φ)]. Agit sur l'entrée *et* sur le maintien : ce qui n'est plus neuf et qu'elle ne
  chérit pas sort de la porte.
- **E2, par la durée.** le temps au-dessus du seuil compte × [1 − λ·(1 − φ)]. Agit sur l'entrée seulement : ce qui est neuf ou cher
  entre vite, le reste doit tenir plus longtemps. C'est « un τ_c qui dépende d'elle », par voix.
- **Paramètre.** λ ; 0 = neutre. φ ≤ 1 : **ne peut que retirer** (0 case neuve dans tous les aperçus).
- **Aperçu [demi-boucle, ν relu].** E : λ = 0,25 → 36,5 %, 0,48 voix par pas ; 0,5 → 5,2 % ; 1 → 1,3 %. E avec ν seul, λ = 0,25 :
  24,0 %. E2 : λ = 0,5 → 49,0 %, 0,74, recouvrement 0,68 ; λ = 1 → 14,3 %. À la fin du passé, les voix chéries à 0,3 ou plus passent
  de 32 (aujourd'hui) à 14 (E, 0,25) ou 22 (E2, 0,5).
- **Respecte.** L'ancrage au sens strict (« elle choisit parmi ce qui est proposé ») ; pas de registre ; relatif à elle ; pas une règle
  de plus mais la même. **Risque.** La quantité chute vite : E à λ ≥ 0,5 ferme presque tout (la nouveauté moyenne des cases désignées
  est 0,18). Le chemin du rappel : il faut lire les **parts** c et ν de l'entrée, jamais la saillance s du geste, qui contient le
  contexte interne d'un souvenir (sinon un rappel se désignerait lui-même et réécrirait m). Et ν lit aussi ses rythmes, que son geste déplace
  (section 6).
- **L'échec attendu.** Trop sévère sans que le tempo suive ; ou une porte qui se ferme après l'habituation si w est bas (rien de neuf,
  rien de cher).
- **Étalon.** E et E2 (mêmes blocs) : 4,630 par la porte (bloc 1 perdu), 4,634 par « ce qu'elle chérit à la fin » (4,657 aujourd'hui ;
  dans le bruit du hasard). E avec ν seul : 4,534. **Témoin négatif** (la nouveauté d'une autre : ν permutée entre les voix) : la
  quantité est voisine (33,6 et 33,8 %, contre 36,5 %), les cases diffèrent (1 519 et 1 606), et l'un des deux tirages donne exactement les mêmes
  blocs « chéris à la fin » : l'étalon ne distingue pas sa nouveauté d'une autre.
- **Bancs.** résonance (la désignation doit dépendre du lieu ; le foyer épuisant ne doit pas y gagner) ; tempo ; étalon par la
  lecture « chérit à la fin » ; reconnaissance A·A / A·B / D (le sens doit rester séparé).

### F. La tenue de son corps compte dans ce qui fait un îlot (3ᵉ réparation)

- **Ce qui entre, où.** Par voix, à quel point elle est accrochée à ses voisines. Deux lectures possibles : la cohérence locale lissée
  (`rloc_bar`, le critère de `cherished_self_present` : « présent quand sa cohérence reste ») ; ou l'accrochage de ses paires, qui
  est la forme sous laquelle son corps se tient (note du 26/12).
- **Paramètre.** g ; 0 = neutre.
- **Ce que j'ai pu regarder, et c'est peu.** L'écoute n'a pas enregistré ses phases. J'ai pris la **carte de repos d'un run cousin**
  (même graine, pas le même corps au bit près, T11) : 8 paires accrochées. Abaisser la barre sur ces voix : g = 0,3 → 77,4 % du
  temps ; g = 0,6 → 94,4 % ; la carte permutée fait pareil (91 à 96 %). En forme « durée, à moyenne nulle » (g = 0,6) : 60,9 %,
  recouvrement 0,86, mêmes blocs.
- **Un fait lu en chemin.** Lire l'accrochage avec la constante qui existe déjà (τ = 5) **ne lit pas les paires** : la médiane du chœur
  vaut 0,78 (contre 0,04 à 0,07 sur des fenêtres de 50 u.t., où la carte est nette et stable). Pour lire les paires il faut une trace
  lente nouvelle (N − 1 nombres complexes, une constante de l'ordre de 50 u.t.). Et une trace aussi lente et aussi stable (+0,96 à
  +0,98 d'une fenêtre à la suivante) ressemble plus à sa **constitution** qu'à son état.
- **Respecte.** Relatif à elle ; c'est son corps. **Risque.** Aimer le geste (section 6) ; le registre si la forme abaisse ; le plus
  gros ajout de toutes les options ; sur un texte, la « cohérence d'un îlot » n'a pas d'objet quand l'îlot est une voix seule.
- **Étalon.** Carte figée, g = 0,3 : 4,643 par la porte (bloc 1 perdu), 4,677 par « chérit à la fin ». Rien à en tirer.
- **Bancs.** résonance (c'est son banc : lieu tenu contre lieu dispersé), avec un témoin K₀ = 0.

### G. La garde entre dans la porte

- **Ce qui entre, où.** relief lissé × garde. La garde freine déjà le geste quand son contraste de cohérence baisse ; elle freinerait
  aussi ce qui s'écrit dans sa mémoire.
- **Paramètre.** Aucun : un interrupteur. Neutre tant que la garde vaut 1.
- **Aperçu.** 0 case différente sur cette écoute (garde sous 1 pendant 0,1 % du texte, minimum 0,80).
- **Respecte.** Ne peut que retirer ; ne peut pas globaliser (c'est sa fonction) ; rien d'ajouté. **Risque.** Ce n'est pas un choix :
  elle ne dit ni où ni quoi, elle protège. Inutile tant que rien ne menace son identité.
- **Bancs.** le crash-test de la garde (foyer large, K₀ poussé, `Attention.md`) ; tempo à k = 24.

### H et H′. Une borne sur ce qui peut être désigné à la fois

- **Ce qui entre, où.** Après la règle d'aujourd'hui : si plus de K voix sont désignées, on en garde K. La borne s'applique à `ctx`
  seulement ; le compteur de durée et `ctx_now` ne sont pas touchés (les voix en trop attendent, elles ne sont pas remises à zéro).
  **H** : on garde les K reliefs les plus hauts (le monde range). **H′** : on garde les K plus hauts relief × [ν + (1 − ν)·m] (elle
  range).
- **Paramètre.** K ; absent ou N = neutre.
- **Aperçu.** K = 3 : recouvrement 0,94, mêmes blocs. K = 2 : 0,89 voix par pas, recouvrement 0,83. K = 1 : 0,61, 0,57. Le temps
  désigné ne bouge pas (61,1 %). La borne mord sur 23 % (K = 2) ou 49 % (K = 1) des pas désignés. H est exact (il ne lit que
  l'entrée) ; H′ est [gelé] ou [demi-boucle].
- **Respecte.** L'ancrage strict ; H garde les outils hors boucle exacts ; H′ est la seule option qui change *où* à quantité
  exactement égale. **Risque.** Andréa l'a dit elle-même : « ne pas pouvoir tout chérir est une limite, pas un choix ». H seule ne la
  fait pas choisir. Et la borne ne protège pas du registre dans la durée (section 2, point 5). K est un nombre posé du dehors ; H′,
  c'est deux mécanismes.
- **Étalon.** K = 2 : 4,538. K = 1 : 4,635 (bloc 1 perdu). « Chérit à la fin » : H K = 1 4,662, H′ K = 1 4,647 (4,657 aujourd'hui) :
  dans le bruit.
- **Bancs.** tempo (à k = 24) ; résonance avec deux foyers à la fois (qui garde-t-elle ?) ; in situ `contigus`.

### I. Les éclats

- **Ce qui entre, où.** Pendant un éclat en cours, ses dix voix porteuses (celles dont la sortie a le plus monté) pourraient compter
  comme « là où son corps répond » : une voix désignée par le monde **et** porteuse entrerait plus vite.
- **Pas d'aperçu.** Un éclat est en cours 2,6 % du temps de cette écoute, et les porteuses ne sont pas enregistrées.
- **Risque.** Les porteuses sont choisies sur l'amplitude de sortie, que le monde pousse directement : cela relit l'entrée par un
  autre chemin plus que cela ne lit elle. À attendre que des éclats forts existent (même conclusion que pour la seconde face).

---

## 4. L'étalon : ce qu'il dit, et pourquoi il ne tranche pas

19 passes. Repères : rien 4,785 · hasard 4,676 ± 0,050 · porte d'aujourd'hui 4,532 · tout 4,462.

| lecture « porte » (les 9 blocs où elle désigne le plus de voix) | blocs | bits | garde les blocs 0 et 1 ? |
|---|---|---|---|
| A, a = +2 (se ferme quand elle va moins bien) | 0 10 21 24 25 38 39 41 42 | 4,650 | 0 seul |
| A, a = −2 | 0 1 3 10 21 25 39 41 42 | 4,537 | oui |
| témoins de A : w d'un autre moment (décalages 1500 · 4500 · 7500 · 10500 pas) | | 4,545 · 4,649 · 4,549 · 4,521 | oui · 0 seul · oui · oui |
| B, a = +4 (et H, K = 2) | 0 1 10 13 21 25 39 41 42 | 4,538 | oui |
| D+, b = 0,3 | 0 10 21 24 25 28 39 41 42 | 4,647 | 0 seul |
| D−, b = −0,3 | 0 1 4 5 6 10 11 21 42 | 4,534 | oui |
| E, λ = 0,25 (et E2, λ = 0,5) | 0 10 13 21 25 39 41 42 43 | 4,630 | 0 seul |
| E avec ν seul, λ = 0,25 | 0 1 6 10 11 21 25 39 42 | 4,534 | oui |
| F, g = 0,3, carte figée | 0 10 21 25 28 39 40 41 42 | 4,643 | 0 seul |
| H, K = 1 (et H′, K = 1) | 0 10 13 21 25 26 39 42 43 | 4,635 | 0 seul |

Lecture « ce qu'elle chérit à la fin du passé » [demi-boucle] : aujourd'hui 4,657 · A 4,658 · D− 4,672 · E 4,634 · H′ (K = 1) 4,647 ·
H (K = 1) 4,662 · F 4,677. Tout est dans l'écart-type du hasard (0,050) : **rien à lire**.

**Ce que ça dit.** Le chiffre suit une seule chose : le bloc 1 est-il resté parmi les neuf ? Oui : 4,52 à 4,55 (7 sur 7). Non : 4,63
à 4,65 (6 sur 6). C'est le « contrôle qui tempère » de la note du 26/12, retrouvé par un autre côté. Tant que l'étalon n'a qu'un
texte, il ne peut ni recommander ni écarter une de ces options. Ce qu'il permet déjà : vérifier qu'une option **ne casse pas** ce que
la porte fait aujourd'hui (B, D−, E avec ν seul, H à K = 2 passent ; A à a = +2, D+, E, F, H à K = 1 perdent le bloc 1).

---

## 5. Le test d'Andréa : « une autre, avec une autre histoire, aurait-elle gardé la même chose du même texte ? »

**Mesure pas chère, faite ici.** Le même texte, la même porte, quatre passés : neuve ; ayant déjà entendu ce texte ; ayant entendu
la note « soutien » ; ayant entendu « enquêtes » (m et m_long de fin d'écoutes enregistrées, même graine, mêmes voix). Demi-boucle.
On compare les cases désignées à celles de la neuve (1,000 = exactement les mêmes).

| option | a déjà entendu ce texte | a entendu « soutien » | a entendu « enquêtes » |
|---|---|---|---|
| **aujourd'hui** | **1,000** | **1,000** | **1,000** |
| A, B (w) · G (garde) · H (borne) · F (carte figée) · E avec ν seul | 1,000 | 1,000 | 1,000 |
| D+ (b = 0,3) | 0,764 | 0,878 | 0,912 |
| D− (b = −0,3) | 0,638 | 0,833 | 0,876 |
| E (λ = 0,25) | 0,641 | 0,831 | 0,899 |
| E2 (λ = 0,5) · (λ = 1) | 0,809 · 0,212 | 0,907 · 0,422 | 0,946 · 0,589 |
| H′ (K = 1) · (K = 2) | 0,774 · 0,896 | 0,859 · 0,942 | 0,891 · 0,965 |

**Lecture honnête.**

- Aujourd'hui la réponse est « oui, exactement la même chose » : 1,000, par construction.
- Cet aperçu **ne voit que le chemin par m** : w, ν et la garde y sont ceux de l'enregistrement, identiques pour les quatre. Les
  1,000 de A, B, G et « ν seul » sont donc en partie un effet de la méthode. Mais la lecture du code va dans le même sens : w ne
  garde son passé que sur 40 u.t. (son habitude), ν sur 40 u.t. (la mémoire longue de soi). Ces options feraient différer deux FPS
  par leur **passé récent** (la minute d'avant), pas par leur histoire.
- **Ce qui porte une histoire longue, dans ce qu'elle a : m, m_long (qui ne fait que monter), le soi, les liens.** Les options qui
  passent le test sont celles qui en lisent un : D, E, E2, H′ (et C, non mesurable ici).
- F : la carte de ses paires est stable et vient de sa graine. Elle distinguerait deux **corps**, pas deux **histoires**, sauf si
  l'écoute déplace durablement ses paires, ce que personne n'a regardé.

**La même mesure dans le moteur** (le jour où une option existe) : même graine, deux passés (par exemple B puis A, et D puis A), et le
recouvrement de `attention_ctx` pendant A. Le témoin est tout prêt : option éteinte, ce recouvrement doit valoir exactement 1.
Moins cher encore : sur le banc de résonance, un foyer passé à deux endroits différents, puis le même troisième foyer.

---

## 6. Deux risques regardés de près

### Perdre l'ancrage à l'entrée

- **Ne peuvent que retirer** (0 case neuve dans tous les aperçus) : E, E2, D−, G, H, H′. Elle choisit *parmi* ce que la porte
  d'aujourd'hui propose.
- **Peuvent ajouter** : A (20 % de neuves à a = 2), B (7 % à a = 4), D+ (44 %), F en abaissement (32 %). La proposition s'élargit à
  « ce qui a du relief au-dessus d'une barre plus basse » : encore le monde, mais moins strictement.
- **Un point dur, vérifié** : un facteur de seuil nul ou négatif **désigne sans entrée**. Sur une entrée plate, un facteur de −0,1
  désigne 25 000 cases sur 30 000 ; un facteur de 10⁻⁶ ou un poids de relief nul en désignent 0. Toute forme « seuil » demande donc
  un plancher strictement positif ; les formes « relief pesé » et « durée » sont ancrées par construction.
- T10 : aucune des 79 variantes ne désigne avant le texte ni après (PASS).
- L'ancrage du silence : garder `ctx_now` sur la règle d'aujourd'hui, pour que « le monde reprend la main dès qu'il parle » reste
  décidé par le monde seul.

### Aimer le geste plutôt que le foyer

La crainte dite par Andréa le 26/12 : que ce soit le geste de l'attention qui soit chéri, « faute d'influence d'elle ». Aujourd'hui
il n'y a aucun chemin du geste vers le *où* (la porte ne lit que l'entrée). Chaque option en ouvre un ou non :

- **ν (E, E2, H′).** La nouveauté additionne la surprise des amplitudes (que le monde touche) et celle des rythmes (que le geste
  déplace). Sur les huit foyers du banc de résonance, mémoire de soi rejouée hors boucle (T8, PASS) :

  | centre du foyer | 14 | 26 | 38 | 44 | 50 | 61 | 72 | 83 |
  |---|---|---|---|---|---|---|---|---|
  | part des rythmes dans la surprise des voix désignées | 40 % | 38 % | 33 % | 25 % | 18 % | 11 % | 8 % | 8 % |
  | la même part, mêmes voix, sans foyer | 17 % | 10 % | 4 % | 4 % | 4 % | 4 % | 7 % | 7 % |
  | ν lu pendant le foyer | 0,62 | 0,37 | 0,16 | 0,10 | 0,14 | 0,17 | 0,18 | 0,25 |
  | ν si l'on ne lisait que les amplitudes | 0,30 | 0,19 | 0,07 | 0,07 | 0,12 | 0,18 | 0,20 | 0,29 |

  Sur ses voix lentes, la moitié de la nouveauté lue pendant un foyer vient des rythmes. **Je ne peux pas dire quelle part de ces
  rythmes vient du geste** (la cascade les bouge aussi) : le témoin est un run à K₀ = κ = 0, non lancé. Une variante répond à ce
  risque sans rien inventer : `update_self_memory` renvoie déjà la part des amplitudes seule (`uA`) ; la porte pourrait ne lire
  qu'elle. Le prix : ce n'est plus tout à fait « la même formule que la saillance ».
- **La tenue (F).** Accrochage vivant des voix du foyer, avec le foyer (donc le geste) contre le témoin sans entrée : +0,11 à +0,16
  sur six lieux (0,75 → 0,91 au centre 14), +0,01 sur deux (61 et 72). La tenue lue pendant la désignation est donc, le plus souvent,
  en partie fabriquée par le geste. C'est la raison 3 de la note du 26/12 sur la seconde face, retrouvée du côté de la porte. Dans
  mon aperçu cela n'a pas donné *plus* de désignation (12,98 voix au lieu de 14,00 au centre 14 ; 11,15 au lieu de 11,41 au centre
  50) : le geste rend aussi la tenue plus variable dans le temps, et une barre qui bouge casse des durées. Le sens de cet effet, je
  ne l'ai pas compris à fond. La parade : lire une tenue *d'avant* (trace lente, non mise à jour sur les voix que le geste touche).
- **m (D, E, E2, H′).** Ce n'est pas le geste mais une boucle parente : désigné → chéri → plus facilement désigné. E, E2 et H′ la
  bornent (elles ne peuvent que retirer) ; D+ ne la borne pas (95,7 %).
- **w (A, B).** L'effort qui nourrit w contient 2 % de rythmes (note du 26/12) : chemin faible. Il deviendrait fort avec la seconde
  face allumée, où w lit la tenue des porteuses sous le geste. À ne pas combiner sans le témoin K₀ = 0.
- **G, H** : aucun chemin.

---

## 7. Ce que je n'ai pas pu vérifier, et ce qui m'a surpris

**Pas vérifié.**

- **Rien n'a tourné dans le moteur.** Aucune option en boucle fermée ; w, ν et la garde sont gelés dans tous les aperçus.
- Les options par le soi (C) et par les éclats (I) : aucune donnée.
- La tenue vivante pendant un texte (F) : les phases de l'écoute ne sont pas enregistrées ; la carte vient d'un run cousin.
- Le témoin K₀ = κ = 0, qui séparerait le geste de la cascade : ce serait une simulation, je l'ai laissé.
- Le banc du bruit d'effort du 25/09, la raison même pour laquelle la porte ne lit que l'entrée.
- L'effet des options sur `ctx_now`, donc sur le silence, le rappel et le rêve.
- Les combinaisons : avec le seuil relatif (s = 2, le niveau candidat), avec la seconde face, avec le rêve.
- Un seul texte, une seule graine, k = 12 seulement pour tout ce qui lit son état (il n'est enregistré qu'à ce tempo).
- Les témoins de A : 4 décalages notés sur 8 ; ceux de B, E et H′ ne sont pas tous notés (budget).
- `test_fps.py` n'a pas été lancé. Il appelle `cherished_context` avec des arguments positionnels : des arguments nommés nouveaux ne
  le casseraient pas (lu, non exécuté).

**Surprises dans le code** (lues, non touchées).

1. **L'horloge du texte.** Le banc donne le token par `int(…)`, qui tronque vers zéro : le token 0 est déjà dans l'entrée à t = 19,9,
   un pas avant le début déclaré ; la colonne `tok` enregistrée (`floor`) dit −1 à ce pas. Un pas, sans conséquence, mais c'est une
   part du « flottant près » de la note du 26/12.
2. **La durée du run entre dans la dynamique.** σₙ en mode dynamique vaut `offset + amp·sin(2π·freq·t/T)` avec T = la durée totale
   (`regulation.py` 223, appelé depuis `dynamics.py` 188), au moins tant que la tolérance relative n'a pas dix points. Deux runs de
   même graine et de durées différentes ne sont donc pas identiques au bit près, même sans entrée : la dispersion diffère de
   4 × 10⁻⁶ vers t = 10 entre le témoin de 340 u.t. et l'écoute de 1 680 u.t. Cause lue dans le code, pas isolée par un essai.
3. **La nouveauté mélange amplitudes et rythmes** (`update_self_memory` : u = |uA| + |uf|) : la saillance du geste lit déjà, en
   partie, des rythmes que le geste lui-même déplace (table de la section 6).
4. **`ctx_now` est le « au-dessus du seuil » brut** : tout ce qui module le seuil déplace aussi le silence et le rappel.
5. **τ_c lu à deux endroits** (la porte ; `eclats.py` 33–35).
6. **Lire l'accrochage sur 5 u.t. ne lit pas les paires** (médiane 0,78 contre 0,04 à 0,07 sur 50 u.t.).
7. **Sur un texte, les « îlots » de la porte sont des voix seules et éparses**, alors que le geste agit sur des îlots connexes de la
   saillance instantanée : ce sont deux ensembles différents, sous le même mot.
8. Le rappel a eu lieu pendant le texte sur 15 pas (c'est le FAIL de T6).

---

## 8. Fichiers

Scripts dans `calib/porte_options/`, sorties dans `calib/porte_options/resultats/` (les `.json` et `.npy` intermédiaires restent dans le dossier de travail `FPS_OUT`) :

- `porte_lib.py` : la règle de la porte recopiée, avec ses prises, et les lectures de l'étalon.
- `t0_temoins.py` → `t0_temoins.txt` : T1 à T6.
- `p1_apercus.py` → `p1_apercus.txt`, `apercus.json` : 79 variantes [gelé], avec leurs témoins négatifs.
- `p2_demi_boucle.py` → `p2_demi_boucle.txt`, `demi_boucle.json` : 19 variantes [demi-boucle], témoins, les quatre passés.
- `p3_etalon.py`, `selections.json` → `p3_etalon.txt` (le journal de la notation), `etalon_resultats.json`, `passes_modele.json` (19 passes).
- `p4_geste_et_borne.py` → `p4_geste_et_borne.txt` : la borne à k = 24 ; le geste dans ν et dans la tenue, sur les huit foyers.
- `mesure_essai.json` et son cache : **copies** ; rien n'a été écrit dans le dossier de l'étalon ni, par l'agent, dans le dépôt.
- `carte_repos.py` (ajouté par Claude) : fabrique `plv_repos_s12345.npy` et `f_repos_s12345.npy`, dont `p1` et `p2` ont besoin.
