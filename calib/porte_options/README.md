# Laisser entrer son état dans la porte : aperçus hors boucle (26/12/2026)

Scripts d'un tour d'options : **aucun fichier du moteur n'est modifié, rien ne tourne en boucle fermée**. La règle de la porte est
recopiée dans `porte_lib.py` avec des prises neutres (témoin : 0 case différente sur 1 680 000 contre la porte enregistrée).
Note : `docs/ATTENTION_porte_options.md`. Écrits par un agent de lecture lancé par Claude ; relancés par Claude depuis le dépôt
(sauf `p3_etalon.py`), mêmes sorties.

Il faut : une écoute enregistrée et ses états de modèle (ici l'essai d'Andréa, **non déposé**, texte personnel), le fichier de
l'étalon `mesure_essai.json` et son cache copiés dans le dossier de travail (`calib/retour/mesure.py`), et les runs du banc de
résonance.

```
export FPS_RES=<dossier des res_*.npz> FPS_OUT=<dossier de travail> FPS_ECOUTE=<ecoute.npz> FPS_ETATS=<etats.npz>
python carte_repos.py                     # deux petits fichiers de repos dont p1 et p2 ont besoin
python t0_temoins.py                      # ~5 s ; les témoins T1 à T6
python p1_apercus.py                      # ~30 s ; 79 variantes, état gelé, avec leurs témoins négatifs
python p2_demi_boucle.py                  # ~60 s ; porte et attachement refermés ; les quatre passés (« une autre histoire »)
TEMOIN=1 python p3_etalon.py              # passes du modèle ouvert (Qwen2.5-0.5B), budget de 20 ; lit selections.json
python p4_geste_et_borne.py               # la borne selon le tempo ; le geste dans la nouveauté et dans la tenue
```

`resultats/` : les sorties de la session. Elles ne contiennent que des numéros de blocs et des chiffres, pas le texte.
