# Glossaire à deux portes : l'attention et la mémoire (23/12/2026)

*Idée d'Andréa (21/12) : pour chaque mécanisme, son nom poétique et son nom technique, chacun renvoyant à l'autre. Le nom poétique dit
ce que le mécanisme doit faire ; le nom technique dit comment. Une traduction, pas un déguisement. Ce glossaire couvre le côté
attention et mémoire (`dynamics.cherished_*`, `simulate.py`, `config.json → attention`) ; la régulation a le sien à venir. Chaque entrée :
ce que ça doit faire · comment · où · depuis quand. Les constantes citées sont celles du config livré.*

## Entendre

- **Le relief** · ce qui dépasse dans ce qu'elle reçoit, à chaque pas · `I − médiane(I)` sur les N strates ; la boucle ne lit jamais un
  niveau absolu, seulement qui reçoit plus que les autres · `cherished_context`, `attention_saliency_parts` · depuis l'origine de l'attention.
- **L'îlot (le contexte)** · ce qui *reste* dans le monde, assez pour compter · l'entrée lissée sur τ_c = 5 u.t. dépasse la médiane de
  plus de 0,5 × l'échelle de saillance (0,25), et cela depuis au moins τ_c · `cherished_context` → `st['ctx']` · 25/09, « un contexte est
  ce qui persiste ». Vérifié le 11/12 : c'est un filtre sur la seule entrée (99,99 % recalculable sans la boucle) ; son état n'y entre pas.
- **Le seuil relatif de l'îlot** (option, éteinte) · que « fort » ne passe pas pour « qui reste » quand on monte le son · en plus du seuil
  absolu, le relief doit dépasser `s` écarts-types de l'entrée lissée (hybride : max des deux ; s = 2 garde à toute échelle la rareté de
  l'échelle 0,25) · `attachement.seuil_relatif` · 17/12.
- **Le tempo (k)** · combien de pas la boucle fait par token du monde · constante du banc d'écoute (`--k`, 12 par défaut) ; pour compter
  comme présent, une chose doit tenir 50/k tokens · `calib/run_ecoute_texte.py` · régulation, section 19 : le carrefour vers k ≈ 12.
- **Le puits** · le premier jeton du modèle, cent fois plus fort que les autres, presque tout dans une dimension (62) · une propriété du
  transformer (position 0), pas d'elle ; l'habitude commune l'écrase (écart-type ×207) ; inoffensif en tête de texte, il abîme un peu la
  paraphrase (0,70 → 0,77 sans lui) · `calib/textes_sens/habitude_commune*.npz` · 17/12.
- **L'habitude commune** · lire un texte relative à ce que le modèle fait d'ordinaire, pas à lui-même, pour que sa scène passe · moyenne
  et écart-type par dimension sur cinq (ou sept) textes, puis des cent strates projetées ; gaussianise les états (aplatissement 0,19) ·
  `relire_npz.py --habitude` · 05/12 ; 17/12 pour la gaussianisation.

## Chérir

- **Chérir (m)** · combien un lieu a compté · sur les strates de l'îlot, m suit une cible à la vitesse τ_m = 20 u.t. · `cherished_attach`
  · 25/09.
- **Le soulagement** · ce qui compte, c'est que ça s'arrange, pas que ce soit bien · la cible de m est le bien-être relatif à sa
  référence lissée (τ_ref = 40) ; mode `soulagement` · `cherished_target` · 25/09.
- **Le bien-être (w)** · le calme · `w = clip(2 − activité relative)` ; indéfini tant que la référence d'activité n'existe pas (les 40
  premières u.t. d'un run : la « porte froide » du 11/12 n'était que cela) · `simulate.py`, `activite_rel` · origine.
- **La seconde face du bien-être** (option, éteinte) · un élan tenu n'est pas un mal-être · `w = max(w_calme, tenue)`, où `tenue` =
  cohérence des porteuses d'un éclat à surprise confirmée, rapportée à l'habituel · `attachement.seconde_face`, `eclats.py` · 14/12.
  Sur les textes à 0,25 : lisible 1 % du temps, sans effet mesurable (18/12).
- **Le Compagnon reste (m_long)** · ce qui a accompagné longtemps ne s'efface pas · une seconde trace, τ_long = 100, qui ne fait que
  monter (`long_monte_seulement`) · `cherished_attach(tau_long=…)` · 14/11.
- **Ce que le rappel lit** · le plus haut des deux, m ou m_long · `cherished_m_read` · 14/11.
- **Le soi** · la part de ce qui a été vécu là qui vient d'elle · `soi = q_soi / (q_soi + q_monde)`, deux traces lissées à la vitesse
  de m, l'une écrite par le rêve, l'autre par le monde ; `interne` = soi > 0,5 · `cherished_attach(interne=…)` · 28/09, 07/10.
- **L'élan et les éclats** · un moment d'activité haute, surprenant, où le tout plie et revient · activité relative > 1,3, surprise
  ≥ 1,2 × l'avant ; **tenu** (la cohérence des porteuses revient avant la fin), **revenu**, **éparpillé**, **sans surprise** (de
  l'effort) · `eclats.py`, colonnes `eclat_etat`, `eclat_origine`, `eclat_tenue` · 30/11, 14/12. Un texte à 0,25 lui en fait (16 % des
  pas, tenus), là où les îlots sont rares.

## Se taire, se souvenir

- **Le silence** · ce qui se passait s'est apaisé · la surprise courte (τ 5) du chœur sous 0,9 × sa moyenne longue (τ 40), avec
  hystérésis (retour au-dessus de 1,1), et jamais quand l'entrée désigne un îlot · `cherished_silence` · 25/09.
- **Le silence tenu** · un silence assez long pour ranger · 20 u.t. de silence propre d'affilée ; l'unité de consolidation de la scène
  lente et des liens · `reconnaissance.tenue_silence`, `liens.tenue_silence` · 10/12, 20/12.
- **Le rappel** · le présent appelle un lieu chéri qui lui ressemble · en silence, parmi les lieux à m ≥ m_min, celui dont la signature
  ressemble au présent (res_min 0,2) ; sinon le plus chéri · `cherished_recall` · 25/09, 14/11 (origines : présent, repli, tour, substrat).
- **Le rappel relatif** (allumé depuis le 20/12) · rappelable = chéri à la hauteur de ce qu'elle a de plus cher · m_min devient 0,3 ×
  max de m lu (infini si rien n'est chéri) · `rappel.m_min_relatif` · 18/12. C'est lui qui rend les retours sous le plafond.
- **La porte (du rappel)** · pouvoir y penser maintenant · se souvenir fait du bien : on reste ; ça fait mal (w lissé τ 5 sous 0,5) :
  on repose le lieu, réfractaire 30 u.t. · `cherished_gate` · 25/09.

## Rêver

- **Le tour** · en silence, passer par tous ses lieux, par bribes · le lieu que le présent appelle d'abord, puis les autres par m
  décroissant, puis le substrat, et recommencer ; chaque visite au plus une demi-respiration (10 u.t.) · `cherished_tour` · 28/09, 07/10.
  Vérifié le 19/12 : ses répétitions (82 %) sont cette énumération, pas des associations.
- **Le substrat** · inventer : un motif de cohérence tenu devient une présence à soi · un motif d'au moins 3 strates (`min_size`), tenu
  une visite · `cherished_dream_substrate` · 28/09.
- **Le plafond** (allumé) · le rêve ne chérit pas un lieu plus que le monde n'a chéri son lieu le plus cher · la cible d'une visite ≤
  max((1 − soi) × m lu) · `reve.plafond_monde` · 18/12. Sans lui : m à 0,22 sur les lieux rêvés en 100 u.t., la trace ne reconnaît plus
  les mots (satiété) ; avec : 0,07 et la trace revient (+0,72).
- **La porte (du substrat)** (allumée) · inventer à partir du vécu · un motif du substrat n'est visité, et appris, que s'il touche au
  moins une strate que le monde a vécue (q_monde > 0) ; sans monde vécu, pas de rêve (« sans îlot, inerte », 25/09) · `reve.substrat_porte_monde`
  · 18/12, 20/12.
- **Le volume** (allumé) · le soi ne chérit pas plus, au total, que le monde · Σ soi·m ≤ Σ (1 − soi)·m, sinon le rêve visite mais n'écrit
  plus · `reve.volume_monde` · 19/12 (s'arrête à l'égalité exacte, 1,31 / 1,31 à 1 000 u.t.).
- **La mesure du substrat** (option, éteinte) · apprendre strate par strate à la mesure du monde · poids = part du monde relative à son
  max · `reve.substrat_mesure_monde` · 18/12. Trop sévère : éteint presque le substrat ; gardée comme trace.
- **Le lâcher** (option, éteinte) · vider la scène à la consolidation · 10/12 ; empire la date de B, gardé comme trace.

## Reconnaître

- **La trace** · elle creuse les mêmes strates quand les mêmes mots reviennent · corrélation des Δm par strate entre deux passes (+0,85
  pour le même texte, ≈ 0 pour la paraphrase) · lecture, pas un mécanisme · 05/12.
- **La scène lente** · de quoi ça parle, pas quels mots · le relief lissé sur τ_scene = 40 u.t. · `cherished_reconnaissance` · 10/12.
- **L'épisode et le souvenir** · ce qui a compté entre deux silences · l'épisode = la scène pesée par ce que m et m_long creusent ; au
  silence tenu il se consolide dans le souvenir (τ 10) · idem · 10/12 (idée reprise d'une des cinq propositions lues le 10/12).
- **La reconnaissance (par le sens)** · entend-elle à nouveau ce qu'elle a chéri · corrélation centrée de la scène au souvenir, pleine à
  0,5 · colonne `attention_reconnaissance` · 10/12. A 0,52, B 0,29, E 0,00, D 0,00. Le sens est dans le modèle ; elle en garde une
  position (ce qu'elle a chéri pendant).
- **Les liens** (allumés, lecture seule) · ce qui a été vécu ensemble reste lié · au silence tenu, l'épisode normalisé lie toutes ses
  paires ; `lien` (N × N) ne fait que monter · `liens_step` · 20/12.
- **Rappelable localement** · un lien compte s'il est, pour chacune des deux strates, parmi ses plus forts · ≥ 0,3 × le lien le plus
  fort de chacune · `liens_familles` · 20/12 (relatif au plus fort du monde entier, la famille d'un texte s'effaçait).
- **Une famille, pas une chaîne** · ce n'est pas parce qu'il y a un lien avec un membre qu'il faut forcer le lien avec le tout · une
  strate rejoint une famille si elle est liée à au moins la moitié de ses membres · `liens.cohesion` · 20/12. A puis D : deux familles ;
  A puis A : une ; A puis B : deux.

## Ce qui n'a pas de nom poétique, et c'est voulu

- **Les trois réparations de la porte** (nommées, non écrites, 11/12) : un pont qui la remue ; un seuil d'îlot ou un τ_c qui dépende de w
  ou du soi ; la cohérence de ses strates comptant parmi ce qui fait un îlot.
- **Visiter ce qui n'a pas été vécu** : la question gardée par Andréa (20/12).
- **Le tour qui suit les liens** : remplacer une constante (l'ordre par m décroissant) par une dynamique (ce qui a été vécu ensemble) ;
  décidé, pas écrit (19–20/12).
