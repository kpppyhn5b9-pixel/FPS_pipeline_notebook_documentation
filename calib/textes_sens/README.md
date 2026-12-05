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
