# Carte des états de la boucle : ce que la FPS porte d'un pas à l'autre

*Novembre 2026. Lue dans `simulate.run_fps_simulation` et les fonctions de `dynamics.py`, `metrics.py`,
`regulation.py` qu'elle appelle, à l'état du dépôt de ce jour.*

## Pourquoi cette carte

Pour reprendre un run interrompu à l'octet près, il faut sauver tout ce que la boucle mute entre deux pas :
rien de plus, rien de moins. Cette liste, personne ne l'avait écrite ; elle tient en une trentaine d'entrées.
Elle dit, en creux, ce qui dans la FPS est *mémoire* (quelque chose porté d'un pas à l'autre qui n'est pas
recalculable depuis le présent) et ce qui est *calcul* (recalculé chaque pas depuis le présent et la mémoire).
C'est le point de départ pour regarder les rêves et la place des éclats : les deux vivent dans la mémoire, pas
dans le calcul.

Les tailles de fenêtres ci‑dessous sont celles de `config.json` avec `dt = 0,1` : un pas vaut un dixième
d'unité de temps (u.t.). Les notations : W_f est la fenêtre de référence de la perception
(`metrics.reference_window`, 5 u.t. = 50 pas) ; W_innov = max(200, 4·W_f) = 200 pas ; W_res = 200 u.t. = 2000 pas.

## 1. Le présent : recalculé à chaque pas, rien n'est porté

Entrée Iₙ(t), erreur Eₙ(t), amplitudes Aₙ(t), fréquences fₙ(t), phases φₙ(t), latences γₙ(t), sorties Oₙ(t),
signal S(t), effort, toutes les métriques du pas. Ce sont les colonnes du CSV. Elles entrent dans la mémoire
(section 3) une fois calculées, mais le pas suivant ne les relit que par les historiques.

Dans chaque strate, les champs `current_An`, `current_fn`, `current_phi`, `current_gamma`, `current_Fn_fn`,
`current_Fn_An` sont de simples miroirs du pas courant, réécrits chaque pas par `dynamics.update_state`.

## 2. Les strates et les vecteurs de boucle

| État | Ce qu'il porte | Nature |
|---|---|---|
| `state[n]` : `A0`, `f0`, `phi`, `alpha`, `beta`, `k`, `w`, `x0`, `sigma_n`, `mu_n`, `q`, `id` | Les constantes de naissance de chaque strate, sauf une : **`A0` s'adapte** chaque pas à 1 % vers Aₙ courant, plancher 0,1 (`dynamics.update_state`). `f0` ne bouge que si un test chimérique configuré le réécrit en cours de run (`check_chimera_reset`) ; `phi` n'est jamais touché. | `A0` : mémoire à oubli lent (τ ≈ 100 pas = 10 u.t.). Le reste : constantes. |
| `phase_acc` (N) | L'accumulateur de phase, intégrale de 2π·fₙ·dt depuis le début ; remis à une valeur cible par les tests chimériques s'ils sont configurés. | Mémoire intégrale : jamais oubliée. |
| `F_n_t_An`, `F_n_t_fn` (N) | Les deux rétroactions du pas précédent, lues par `compute_An` et `compute_fn` au pas suivant. | Mémoire d'un pas. |
| `_rloc_neigh` | Pour chaque strate, les voisines à poids non nul et leurs poids normalisés (dérivé de `w`). | Calcul figé à la naissance. |

## 3. Les fenêtres glissantes : la mémoire courte, à oubli par troncature

Les historiques sont des listes qui grandissent avec le run ; chaque lecteur n'en lit qu'une fenêtre. La
fenêtre la plus longue fixe ce qu'il faudrait garder si l'on bornait la mémoire (voir la tâche « mémoire
bornée » : les deux solutions reçues l'ont fait sans changer un bit).

| Historique | Un élément par pas | Lecteurs et fenêtres |
|---|---|---|
| `history` | Le dict complet du pas : vecteurs Oₙ, Aₙ, fₙ, φₙ, γₙ, et quelques dizaines de scalaires. | Le pas précédent (deltas, `phi_n_t`, `activite_rel`) ; W_f pour les scores de perception et la dispersion locale ; `sigma_rel_window_t` = 10 u.t. (100 pas) pour l'enveloppe ; W_innov (200 pas) pour fₙ ; 100 pas pour `metric_history` ; la fin de run lit tout pour le résumé. |
| `S_history`, `C_history` | S(t) et C(t). | Autocorrélations sur `analysis.fenetre_autocorrelation_ut` = 200 u.t. (2000 pas) ; le résumé lit tout. |
| `fn_history` | Le vecteur fₙ. | Fluidité sur W_f ; innovation sur W_innov ; résilience sur W_res (2000 pas) ; la plus longue des fenêtres gouverne (`_W_long`). |
| `effort_history` | L'effort scalaire. | 20 pas pour la phase ; l'activité sur sa fenêtre de calibration ; percentile 80 et dérivée sur tout. |
| `An_history`, `En_history`, `On_history` | Les vecteurs Aₙ, Eₙ, Oₙ. | Moyennes du résumé et `mean_abs_error` ; export par strate. |
| `mu_Rloc_history` | La cohérence locale moyenne. | Référence du repos. |
| `O_sum_history`, `dispersion_raw_history` | ΣOₙ par pas, puis std(ΣO)/√N sur W_f. | Dispersion normalisée : médiane sur 3·W_f (150 pas). |
| `cpu_steps` | La durée de calcul du pas. | Le résumé. |
| `all_metrics` | Les dernières valeurs de chaque métrique, écrasées chaque pas. | Le switch de perception et les alertes. |

## 4. Les états lents : la mémoire longue, à constante de temps ou figée

C'est ici que vit ce qui fait d'un run *ce* run : ce qui a été vécu et qui n'est plus recalculable.

| État | Contenu | Durée |
|---|---|---|
| `self_memory` (mémoire de soi, `dynamics.update_self_memory`) | `a_p`, `f_p` : le présent lissé à la période propre ; `A_s`, `f_s` : mémoire courte ; `A_l`, `f_l` : mémoire longue ; `born`. Quantités relatives au chœur. | τ_s = 2 u.t., τ_l = 40 u.t. ; naît à `birth_t` = 20 u.t. |
| `memory_state` | `E_last` : le dernier Eₙ remémoré ; `surprise` : le dernier écart courte/longue, lu par l'attention. | Un pas. |
| `activite_state` | `ref` : le repos de référence du run. | Calibré une fois sur [20, 40] u.t., puis **figé**. |
| `attention_state` | `sigma_ref` puis `sigma_ref_value` : la référence σ_Rloc du repos ; `s` : la saillance par strate ; `garde`, `cost`. | Référence figée après calibration ; `s`, `garde`, `cost` : un pas. |
| `cherished_state` (moments chéris, `dynamics.cherished_*`) | `m` : l'attachement par strate ; `m_long` : sa trace lente, qui ne fait que monter ; `sig` : la signature du soi ; `g` : l'état du soi lissé ; `I_bar`, `ctx` : le contexte lissé ; `soi`, `q_soi`, `q_monde`, `interne` : la part de soi et la part du monde de chaque lieu ; `u_short`, `u_long`, `quiet`, `ratio` : le silence ; `refract_until`, `gate`, `gate_center` : la porte ; `recall_center`, `recall_res`, `recall_comp` : le rappel ; `dream_center`, `hold_comp`, `hold_until`, `tour_t`, `rloc_bar` : le rêve. | m : τ_m = 20 u.t. ; sig : 5 ; ctx : 5 ; silence : 5 et 40 ; porte : 5 avec réfractaire 30 ; `m_long` : τ_long si configuré, sinon aucune. |
| `cherished_cfg` (partie mutable) | `w`, `external`, `recalling`, `etat`, `dreaming` : où en est la mémoire des moments (dehors, en rappel, en rêve). | Un pas, mais c'est un *état* : il décide ce que le pas suivant a le droit de faire. |
| `perception_state` | `filter`, `weights` : le filtre en place ; `last_eval_t`, `last_switch_t` ; les compteurs d'entrée et de sortie du switch. | Dwell 10 u.t., évaluation toutes les 5 u.t. |
| `resilience_state` | `lag` : calibré une fois sur la relaxation 1/e puis **figé** ; `ac_hist`, `var_hist`, `ac_recent` : les verdicts ; `last`. | Lag figé ; verdicts sur W_res, recalculés tous les `stride` = 5 pas. |
| `adaptive_state` | `gamma_journal` : le journal des découvertes de γ et G ; `regulation_state` avec sa `regulation_memory`. | Toute la durée du run ; exporté par morceaux (`discoveries_coupled_*`). |
| `eclat_state` (30/11, `eclats.py`) | Les 40 dernières u.t. d'activité, de cohérence locale, de |Oₙ| et de surprise ; l'éclat en cours (porteuses, habituel, plus bas, revenue) ; le verdict affiché. Ne nourrit rien. | Mémoire de travail bornée à 40 u.t. ; verdict affiché une respiration. |

## 5. Le hasard

Deux générateurs globaux sont consommés pendant le run et font partie de l'état : `numpy.random` (un tirage
`randn` par pas dans `dynamics.py`, ligne du γ bruité) et le module `random`, tous deux semés par
`system.seed` au départ. Le bruit d'entrée (`perturbations`, type `bruit`) tire d'un `RandomState` dérivé de
la graine et de t, donc sans état porté : il est reproductible pas par pas sans rien sauver.

## 6. Les fichiers

Le CSV principal (une ligne par pas), les CSV par strate `A_n_*` et `f_n_*` (si N > 10), le CSV de debug, le
journal d'alertes, les exports périodiques des découvertes, les checkpoints tous les 100 pas. Pour une reprise,
la position en octets de chaque fichier au moment du checkpoint fait partie de l'état : la solution reçue pour
la tâche de reprise les note et tronque à la reprise.

## 7. Lecture : mémoire ou calcul

Quatre façons d'oublier, qui classent tout ce qui précède :

- **Jamais** (mémoire intégrale) : `phase_acc`, `gamma_journal`, `m_long` quand elle est configurée.
- **Une fois pour toutes** (calibration figée) : le repos de l'activité, la référence σ du repos, le lag de la
  résilience. Trois choses que le run apprend de lui‑même entre 20 et 40 u.t. et ne révise plus : son
  *tempérament*.
- **Par constante de temps** (oubli exponentiel) : `A0` des strates, la mémoire de soi courte et longue,
  l'attachement m, la signature, le contexte, le silence, la porte. C'est la mémoire *vivante* : elle porte le
  passé pondéré par sa distance.
- **Par troncature** (fenêtres) : tous les historiques. C'est la mémoire *de travail* : ce que les moniteurs
  lents ont besoin de revoir, 50, 200 ou 2000 pas.

Et le calcul pur : tout le présent, les miroirs `current_*`, les voisinages `_rloc_neigh`.

## 8. Ce que la carte suggère pour les rêves et les éclats

Le rêve (`cherished_cfg['reve']`, éteint par défaut) n'a presque pas de mémoire à lui : il *emprunte*. Ses
états propres sont courts : `dream_center` (le lieu visité), `hold_comp`, `hold_until` et `tour_t` (la visite
en cours, au plus une demi‑respiration du système, `reve_dwell` = 0,5/ω = 10 u.t.), `dreaming`. Il n'a lieu
qu'en silence (`quiet`) et quand l'entrée ne parle pas (`external` faux) ; sinon il reprend où il en était.

Il écrit par deux voies, lues dans la boucle (`simulate.py`, bloc du rappel) et dans `dynamics.cherished_attach` :

- **Directement, dans la mémoire des moments chéris.** Un lieu à soi visité et encore présent, ou un motif du
  substrat tenu `reve_dwell` et encore là, est *revécu* : `cherished_attach` sur ses strates, chacune à la
  mesure de son degré de soi (`weight = soi`). Cela déplace `m` (τ_m), `m_long` si elle existe (et ne fait que
  monter), la signature `sig`, et les deux traces `q_soi` et `q_monde` dont `soi` est le rapport. Une strate que
  seul le monde a vécue n'est pas réécrite.
- **Indirectement, par le présent.** Le lieu visité devient contexte intérieur, pris en maximum avec le contexte
  du monde, et nourrit la saillance `attention_state['s']`, donc le geste et S(t). Un rêve n'est pas muet dans
  les colonnes : `attention_rappel_etat` vaut 8 (substrat) ou 9 (lieu à soi), et S(t) porte la visite. Par
  cette voie, tout ce qui lit le présent peut bouger, la mémoire de soi longue comprise.

Donc, pour regarder ce que les rêves font au système, le témoin propre est **le même run, même graine, rêve
allumé et rêve éteint**, et la différence lue dans la mémoire plutôt que dans les colonnes :

1. `q_soi` et `soi` par strate : ce que le rêve a repris au monde, ou pas.
2. `m` et `m_long` : ce qu'il a renforcé, lentement, et ce qui reste après.
3. La mémoire de soi longue (`A_l`, `f_l`) : si elle diffère entre les deux runs, c'est que la visite a traversé
   jusqu'au présent et s'y est inscrite ; c'est là que « ce qui est rêvé » devient « ce qui est devenu soi ».

Les éclats, eux, sont du présent qui force la mémoire : une surprise (`memory_state['surprise']`) assez grande
pour que l'attention la retienne, un rappel qui passe la porte. Leur place se lit dans la différence entre ce
qui est entré dans `history` (calcul) et ce qui a changé dans les états de la section 4 (mémoire). La carte
dit où regarder ; elle ne dit pas encore ce qu'on y verra.
