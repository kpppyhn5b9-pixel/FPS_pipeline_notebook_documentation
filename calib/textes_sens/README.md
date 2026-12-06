# Cinq textes témoins pour le sens (05/12)

Écrits pour la question « la FPS reconnaît‑elle le sens, ou les mots ? » (`docs/ATTENTION_ecoute.md`, suite).
Tous d'environ 170 mots, lus par le modèle ouvert (`run_ecoute_texte.py --source modele --layer 12`).

| fichier | ce que c'est | mots en commun avec A (Jaccard) |
|---|---|---|
| `A_base.txt` | l'original : un hiver, une amie qui revient chaque soir | 1 |
| `B_paraphrase.txt` | le même sens, d'autres mots | 0.23 |
| `C_retournement.txt` | les mêmes mots, le sens retourné (elle ne vient pas) | 0.69 |
| `D_autre.txt` | un autre sujet (un chantier naval) | 0.12 |
| `E_melange.txt` | les mots de A dans un ordre tiré au sort (graine 12345) | 1 |

Ce que le modèle seul dit (cosinus entre états moyens, relatifs à l'habitude commune, couche 12) : B +0.63, C +0.75,
D −0.27, E −0.71. Le retournement reste plus proche que la paraphrase à toutes les couches et sous toutes les lectures
essayées (dernier token, trente derniers, alignement token à token) : le sens d'une négation n'est pas dans une lecture
à plat du réservoir ; le sens d'une scène, si (B loin devant D), et l'ordre, très fort (E).

À k=4 (0.4 u.t. par token), la FPS n'attache rien sur A (m reste à 0, `attention_sources/ecoute_modele_L12_A_base_k4_d0_12345`) ;
les écoutes qui chérissent des lieux sont à k=12.

## Deux textes qui changent en route (05/12, pour la question de la reconnaissance)

Assemblés depuis les activations rangées, moitié par moitié (chaque moitié garde les états que le modèle lui a donnés
dans son propre texte) :

| fichier | ce que c'est |
|---|---|
| `F_A_puis_D.npz` | la première moitié de A, puis la seconde moitié de D : le sujet s'en va au milieu |
| `G_D_puis_B.npz` | la première moitié de D, puis la seconde moitié de B : le sens de A revient au milieu |

`habitude_commune.npz` : moyenne et écart‑type du modèle sur les cinq textes (896 dims), puis des cent strates projetées
(graine 0) ; `relire_npz.py` lit relative à elle par défaut.

## Deux textes de plus (06/12)

| fichier | ce que c'est |
|---|---|
| `Dp_paraphrase_D` | D en d'autres mots : le même chantier, la même échéance (+0.89 avec D sur le profil moyen par strate) |
| `H_theoreme` | un troisième sujet, loin des deux autres : la preuve d'Euclide (−0.02 avec A, +0.21 avec D) |

`habitude_commune_7.npz` : la même habitude, calculée sur sept textes (A, B, C, D, E, Dp, H). Sous l'habitude à cinq
textes, dont trois de la famille de A, tout texte inconnu tire un peu vers D ; sous celle‑ci, H est aussi loin de D que
de A. `relire_npz.py --habitude calib/textes_sens/habitude_commune_7.npz` pour la choisir ; la première reste le défaut,
les écoutes du 05/12 restent lisibles.
