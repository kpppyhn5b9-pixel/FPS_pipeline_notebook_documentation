# calib/resonance/ — son corps met-il de lui dans le « où » ? (26/12/2026)

Bancs autonomes de la note `docs/ATTENTION_resonance_du_corps.md`. Rien ici n'est appelé par le pipeline et le moteur n'est pas
modifié : chaque run charge `config.json` à la racine, enveloppe quatre fonctions de `dynamics` en mémoire pour LIRE ce qu'elles
voient passer, appelle la boucle seule (`init` + `run_fps_simulation`) et écrit un `.npz` brut ; toute l'analyse se fait hors
ligne. Deux variables d'environnement : `FPS_ROOT` (racine du dépôt, par défaut deux dossiers au-dessus) et `FPS_OUT` (dossier de
sortie). Les `.npz` (~6 Mo chacun) ne sont pas déposés ; les résumés chiffrés de la session sont dans `resultats/`.

| script | ce qu'il fait | usage |
|---|---|---|
| `run_res.py` | repos jusqu'à t = 200, puis de 200 à 260 rien (`temoin`), un foyer calme (gain 0,5, largeur 6) centré où on veut, ou le même rendu épuisant (`epuisant`), puis silence ; `SECONDE_FACE=1` allume l'option `attachement.seconde_face` pour ce run ; garde par pas et par voix la phase intégrée, la surprise, l'entrée, le lieu rappelé, et les colonnes du pipeline | `[SECONDE_FACE=1] python run_res.py <nom> <temoin\|foyer\|epuisant> [centre] [seed]` (T = 340 par défaut, `T_RUN`) |
| `carte_res.py` | la carte de sa tenue au repos, lue sur un témoin : cohérence de groupe d'un lieu large et accrochage entre voisines (PLV), sur trois fenêtres ; choisit le lieu le plus tenu et, à 15–25 voix de lui, le plus dispersé | `python carte_res.py <largeur> <res_tem_s*.npz> [...]` |
| `an_res.py` | le même foyer sur le lieu tenu et sur le lieu dispersé, chacun comparé au même lieu dans le témoin : neutralité avant le foyer (au bit près), ce que le geste fait au lieu, ce que ça fait au corps entier, ce qu'elle en retient, l'après | `python an_res.py <dossier> <largeur> <graine:centre_tenu:centre_disperse> [...]` |
| `balayage_res.py` | le même foyer à plusieurs endroits d'une même graine : ce qu'elle retient suit-il le rythme du lieu ou son accrochage ? l'effort du moteur recomposé en quatre parts (amplitudes / rythmes, lieu / reste), et une lecture « par période propre » | `python balayage_res.py <dossier> <graine> <largeur> <fichier:centre> [...]` |
| `table6_res.py` | les six runs tenu / dispersé rangés par le rythme du lieu : rythme, accrochage au repos, activité, bien-être, m, et leurs corrélations de rang | `python table6_res.py <dossier> <largeur> <graine:centre_tenu:centre_disperse> [...]` |
| `face2_res.py` | le même balayage, seconde face éteinte contre allumée : ce que les éclats disent du foyer (part du temps en éclat, plus long, tenue lue, verdict), w, ce qu'elle retient ; témoin sans entrée | `python face2_res.py <dossier> <graine> <largeur> <centre:fichier_eteint:fichier_allume[:eteint_avec_colonnes]> [...]` |
| `compte_res.py` | hors moteur, sur les runs déjà enregistrés : d'autres façons d'additionner les voix dans l'activité (par tour, chaque voix pesée par son propre repos, moyenne géométrique, médiane, la surprise) ; tenue au repos, penchant selon le rythme du lieu, calme contre épuisant ; et, au repos, si l'effort d'une voix suit son rythme | `python compte_res.py <dossier> [début fin de la fenêtre de repos des voix]` |
| `geste_res.py` | le témoin « geste éteint » (27/12) : les mêmes foyers avec et sans le geste d'attention (`GESTE=0 python run_res.py …` met K₀ = κ = 0 dans la config en mémoire) ; accrochage du lieu, cloche, garde, coût, ce qu'elle chérit, surprise du lieu ; foyer épuisant et seconde face ; la tenue des éclats que donne le seul hasard | `python geste_res.py <dossier> [graine]` |
| `lectures_res.py` | le banc des lectures (27/12) : treize lectures qu'elle pourrait tenir de son propre corps (du chœur entier, ou du lieu que sa porte désigne), calculées hors moteur sur les runs enregistrés ; pour chacune : le repos, ce qu'elle voit de l'entrée seule, ce qu'elle voit du geste, la dose, calme contre épuisant ; et si la tenue du lieu dépend de ce qu'elle chérit | `python lectures_res.py <dossier>` |

Session du 26/12 : témoins `tem_s<graine>` (trois graines), foyers `l6_tenu_s<graine>` / `l6_disp_s<graine>` (centres 61 / 83, 14 / 32, 80 / 58), balayage
`bal_c<centre>_s12345` (centres 14, 26, 38, 44, 50, 72). Un run de 340 u.t. dure environ deux minutes. Seconde face : `2f_tem_s12345`, `2f_c<centre>_s12345` (les huit centres), runs éteints rejoués avec
les colonnes des éclats `col_c14|50|83_s12345`, contraste épuisant `ep_c50_s<graine>` et `2f_ep_c50_s<graine>` (trois graines).
