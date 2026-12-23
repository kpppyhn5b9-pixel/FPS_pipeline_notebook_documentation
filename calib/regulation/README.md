# calib/regulation/ — bancs de l'état des lieux de la régulation (20/12/2026)

Bancs autonomes de la note `docs/REGULATION_etat_des_lieux.md`. Rien ici n'est appelé par le pipeline et le moteur
n'est pas modifié : chaque banc charge `config.json` à la racine, remplace au besoin une fonction en mémoire (témoin),
appelle la boucle seule (`init` + `run_fps_simulation`, graines posées comme dans `run_simulation`) et écrit sa sortie
à côté du script. Deux variables d'environnement : `FPS_ROOT` (racine du dépôt, par défaut deux dossiers au-dessus) et
`FPS_OUT` (dossier de sortie). Les `.npz` (séries complètes, ~5 Mo chacun) sont ignorés par git ; les résumés
chiffrés de la session sont dans `resultats/`.

| script | ce qu'il fait | usage |
|---|---|---|
| `check1.py` | la cascade dorée seule, les signatures seules, la matrice de poids (bord qui boucle) | `python check1.py` |
| `check2.py` | cohérence locale d'un run contre deux témoins nuls (non couplé, phases au hasard) | `python check2.py <run_id> <dossier logs>` |
| `check3.py` | îlot / dehors avant, pendant, après un foyer, puis au rappel | `python check3.py <run_id> <dossier logs>` |
| `run_reg.py` | témoin G = 0 contre config livrée, repos ou trouble (bruit d'entrée 0.6, t = 80 à 110) ; lecture `an2.py` | `python run_reg.py <nom> <ref\|G0> <repos\|trouble> [seed]` |
| `run_gx.py` | G sur la surprise d'enveloppe (`Gx`, `Gx3` : demandent le patch), G tenu (`Gm8`), foyer en 50 ; variables `K0`, `GAMMA`, `EPUISANT` ; lectures `an3.py`, `an4.py`, `an5.py` | `python run_gx.py <nom> <ref\|G0\|Gx\|Gx3\|Gm8> <trouble\|foyer> [seed]` |
| `run_gamma.py` | pourquoi γ se gare (`libre` : trace des candidats) ; γ forcé et les six scores | `python run_gamma.py <nom> <libre\|valeur> [seed] [T] [trouble]` |
| `run_lev.py` | leviers : γ fixe ou mobile (`sin20`, `sin2`, `jit`), G libre ou tenu, scores lus sur O et sur S ; bruit par `SD` | `python run_lev.py <nom> <gamma> <libre\|valeur de G> <repos\|trouble> [seed] [T]` |
| `run_s1.py` | étape 1 : foyer calme, foyer épuisant, trouble global, en gardant de quoi recalculer les scores par voix | `python run_s1.py <nom> <calme\|epuisant\|trouble> [seed] [sd]` |
| `an_s1.py` | scores locaux simples, pondérés par leurs poids, pondérés par le filtre engagé : contraste et délai | `python an_s1.py` (après `run_s1.py`) |
| `an_s2.py` | les mêmes scores dans l'îlot et hors îlot | `python an_s2.py` |
| `lectures.py` | les lectures candidates de l'amplitude présente (période propre, plancher, durée fixe, médiane, mémoire courte), chaîne identique à `update_self_memory` | module |
| `run_long.py` | mémoire mûre puis trouble : repos jusqu'à t = 200, trouble global ou foyer (calme, épuisant) de 200 à 260, T = 300 | `python run_long.py <nom> <trouble\|epuisant\|calme> [seed]` (noms attendus par les lectures : `trouble`, `epuisant`, `trouble_s7`, `epuisant_s7`) |
| `an_long.py` | les lectures comparées : platitude au repos, sensibilité, délai, localisation, avec ou sans normalisation par l'habitude | `python an_long.py` (après `run_long.py`) |
| `an_borne.py` | plancher en nombre de pas et forme symétrique bornée x_s : explosions, biais de signe | `python an_borne.py` |
| `run_g2.py` | étape 2 : G sur la lecture propre x_s (`Gs`, demande `drapeau_G_surprise.patch`), témoin `G0`, mémoire mûre puis trouble global, foyer épuisant ou foyer calme + silence de t = 150 à 210 | `python run_g2.py <cond>_<bras> <ref\|G0\|Gs> <trouble\|epuisant\|calme> [seed] [gain] [pas_min] [T]` |
| `an_gz.py` | G sur l'excès (zone morte) contre la config livrée et le G de la section 11, trois graines, deux pans | `python an_gz.py` (après `ZONE=1` ou `ZONE=2 python run_g2.py <cond>_Gz1\|Gz2[_s7\|_s777] Gs <cond> <seed> 3 5`) |
| `an_g2.py`, `an_g2_s7.py` | les deux pans : surprise, erreur, fluidité et effort par voix, cloche, activité ; îlot, m, silence, rappel, porte, garde | `python an_g2.py ref G0 Gs1 Gs3 Gs3p3` |
| `run_ond.py`, `an_ond.py` | d'où vient l'ondulation de l'amplitude au repos : tolérance de l'enveloppe relative (k = 1.5, 3, 6) ou fixe | `python run_ond.py <k15\|k3\|k6\|statique> <1.5\|3\|6\|statique> [seed] [T]` puis `python an_ond.py` |
| `run_ond2.py`, `an_ond2.py` | le frémissement sert-il à l'attention ? foyer calme ou épuisant puis silence, sous quatre tolérances d'enveloppe : îlot, part saillante, audibilité, m, silence, rappel | `python run_ond2.py <calme\|ep>_<k15\|k3\|k6\|stat> <1.5\|3\|6\|statique> <calme\|epuisant> [seed]` puis `python an_ond2.py` |
| `run_ref.py` | la référence de repos de l'activité : foyer calme ou épuisant de t = 150 à 210 sous une tolérance d'enveloppe donnée ; `ACT_REF=stable` demande `drapeau_reference_activite.patch` | `[ACT_REF=stable] python run_ref.py <calme\|ep>_<k15\|k3\|k6>[_st][_s7] <1.5\|3\|6> <calme\|epuisant\|repos> [seed] [T]` |
| `an_ref.py`, `an_ref2.py` | quatre références essayées hors boucle sur l'effort enregistré ; puis figée contre stable dans la boucle (m, rappel) | `python an_ref.py`, `python an_ref2.py` |
| `run_sS.py` | les trois scores locaux à travers S : capture brute (poids de S, mémoire longue, entrée par voix, lieu rappelé, γ) en enveloppant quatre fonctions de `dynamics` ; repos jusqu'à 200, puis témoin, foyer calme, foyer épuisant ou trouble global de 200 à 260 | `python run_sS.py <cond>_s<seed> <repos\|calme\|epuisant\|trouble> <seed>` |
| `scores_S.py` | les fonctions : lecture propre de l'erreur, grandeurs par voix, repos stable, agrégation par les poids de S avec la règle des îlots, barème | module |
| `an_sS.py`, `an_sS2.py` | chaque score en quatre lectures (actuel, par voix, + poids de S, + règle des îlots), trois graines ; puis la surprise d'un foyer calme dans le temps, et ce que lit la fluidité quand γ bouge | `python an_sS.py [graines]`, `python an_sS2.py [graines]` |
| `an_sS3.py` | le filtre effort du moteur contre la forme en rapport de sommes, passés par le même gabarit : séparation zone / reste, étalement et tenue des poids | `python an_sS3.py [graines]` |
| `an_sS4.py` | témoin γ tenu à 0.10 contre γ libre : tempo, frémissement, scores à travers S, îlot, m, silence, rappel (`GAMMA_FIXE=0.1 python run_sS.py <cond>_g01_s<seed> …` ; long silence : `T_RUN=380`, noms `calmeL[_g01]_s<seed>`) | `python an_sS4.py [graines]` |
| `run_k.py`, `an_k.py` | le tempo d'écoute : l'entrée par token d'une écoute enregistrée (source modèle) rejouée à k pas par token, à durée égale ; ce qui reste, ce qui est chéri, bien-être, activité, surprise, scores à travers S (`K=auto` : écrit, jamais lancé) | `K=12 NTOK=200 python run_k.py k12d_s12345 12345` (NTOK = 2400/k), puis `python an_k.py [graines]` |
| `an_k2.py` | le carrefour du tempo selon le substrat : quatre sources enregistrées rejouées à cinq ou six k (`SOURCE=<ecoute.npz> K=… NTOK=… python run_k.py k<k>d_<source>_s12345 12345`) ; ce que chaque source tient, ce qui reste, ce qui est chéri, le tempo où 28 % du temps quelque chose reste | `python an_k2.py` |
| `an_k3.py` | grille fine autour du carrefour (modèle, témoin) : part du temps où quelque chose reste, et le rappel dans le silence final détaillé (délai, tenue, lieu rappelé et son m) | `python an_k3.py` |
| `run_appr.py`, `an_journal.py`, `an_appr.py` | γ apprend son tempo de silence en silence : une longue écoute en cycles « texte puis silence », la suite du texte à chaque cycle, k ajusté d'un pas par silence selon la tenue du rappel (`MODE=appr`) ou tenu fixe (`MODE=fixe`) ; `RAPIDE=1` remplace `metrics.activity_level` par une lecture équivalente depuis la fin (neutre au bit près contre `RAPIDE=0`) ; un journal par cycle est écrit au fil du run | `K0=6 MODE=appr CYC=8 python run_appr.py modele_k6 12345`, puis `python an_journal.py` (journaux) ou `python an_appr.py` (archives) |
| `reste.py`, `reste_verif.py`, `reste_courbes.py`, `habitude.py` | « ce qui reste » hors boucle : la fonction du moteur `cherished_context` nourrie seule par le flux de tokens (identique au moteur complet, pas par pas) ; les courbes par source et par tempo ; et la règle « γ garde son habitude » (témoin sur une source, changements de substrat, départs différents). Quelques secondes | `python reste_verif.py` (après les bancs `run_k.py`), `python reste_courbes.py 240`, `python habitude.py`, `python rendement.py` (le sommet de ce qui reste × le texte traversé) |
| `run_dt.py`, `an_dt.py` | le même repos à dt = 0.1 et 0.05 : ondulation de l'amplitude par bande de fréquence, part de l'excès des voix rapides due à l'échantillonnage | `python run_dt.py <d010\|d005> <dt> <T>` puis `python an_dt.py` |
| `lire_ecoutes_cloche.py` | la cloche hors bande pendant les écoutes de textes enregistrées : activité et bien-être dans / hors bande | `python lire_ecoutes_cloche.py [fichiers .npz]` |

`drapeau_G_input.patch` : l'essai `regulation.G_input = 'enveloppe'` sur `simulate.py` (sept lignes, éteint par
défaut, neutralité vérifiée bit à bit). Non appliqué : à poser avec `git apply calib/regulation/drapeau_G_input.patch`
pour rejouer `Gx` et `Gx3`, à retirer ensuite.

`drapeau_G_surprise.patch` : l'essai de l'étape 2, `regulation.G_input = 'surprise'` (G lit x_s sur sa propre
lecture du présent, `update_self_memory` intact ; éteint par défaut, neutralité vérifiée bit à bit). Non appliqué :
même usage, pour rejouer les bras `Gs` de `run_g2.py`. Il porte aussi la zone morte (`G_input_zone`, section 15
de la note ; 0 par défaut).

Les lectures `an*.py` s'exécutent depuis le dossier où sont les `.npz`. Un run T = 120 dure ~30 s, T = 230 ~1 min ;
deux en parallèle au plus sur deux cœurs.

`drapeau_reference_activite.patch` : l'essai `activite.ref_mode = 'stable'` sur `simulate.py` (section 16 de la note ;
`'figee'` par défaut, neutralité vérifiée bit à bit). Non appliqué.

`ecoute_debut_reglable.patch` : trois lignes sur `calib/run_ecoute_texte.py` pour régler le début du texte
(`T_DEBUT`, 20 par défaut) et le mode de référence (`ACT_REF`), et garder l'effort brut dans le `.npz`. Non appliqué.
