# Ce que la garde lit vraiment (26/12/2026)

Scripts d'une lecture hors ligne : **aucun fichier du moteur n'est modifié**, et un seul script le fait tourner (650 pas, dans un
dossier temporaire). Note : `docs/ATTENTION_garde_ce_qu_elle_lit.md`. Écrits par un agent de lecture lancé par Claude ; relancés par
Claude depuis le dépôt, sorties identiques à celles de `resultats/`.

Il faut les runs du banc de résonance (`calib/resonance/run_res.py`, fichiers `res_*.npz`, non déposés) :

```
export FPS_RES=<dossier des res_*.npz> FPS_OUT=<dossier de travail>
python q2_temoin.py > $FPS_OUT/q2_temoin.txt        # ~35 s ; rejoue la garde sur chaque run, écrit les séries sig_*.npz dont la suite a besoin
python q2b_temoin_moteur.py 12345 650               # ~15 s ; les 650 premiers pas du moteur, pour lire ce qu'il passe à la garde
python q2c_compare_moteur.py 12345                  # moteur contre rejeu hors ligne
python q3_q5_etats.py                               # ~75 s ; états construits (unisson, amas, chimère, hasard, onde) et autres lectures
python q4_stimulus.py ; python q4b_creux.py         # ce que la garde voit pendant un foyer
python q6_repos.py                                  # ~60 s ; le repos : carte fixe ou battement, paires, substituts
```

`lib_garde.py` reconstruit les voisinages comme `simulate.py` et rejoue la garde. Un processus à la fois (deux cœurs suffisent).
