# calib/retour/ — fermer la boucle une fois : elle rend des passages, le modèle prédit la suite (26/12/2026)

Bancs de la note `docs/ATTENTION_retour_passages.md`. Le moteur n'est pas modifié. Il faut le modèle ouvert de ses écoutes
(Qwen/Qwen2.5-0.5B, `pip install torch transformers`, accès à huggingface.co et à ses hôtes de stockage `cas-bridge.xethub.hf.co`,
`cas-server.xethub.hf.co`, `transfer.xethub.hf.co`, `us.aws.cdn.hf.co`, `us.gcp.cdn.hf.co`). Les textes écoutés et leurs états ne
sont pas déposés ; `resultats/` garde les chiffres et les numéros de blocs, pas le texte.

| script | ce qu'il fait | usage |
|---|---|---|
| `premier_regard.py` | sans modèle : sur une écoute enregistrée, les blocs où elle écrit le plus dans sa mémoire contre ceux que la porte seule désigne | `python premier_regard.py <nom de l'écoute dans calib/attention_sources>` |
| `etats.py` | les états du modèle pour un texte, par le chemin du banc (fenêtres de 512 tokens) ; témoin : `A_base.txt` recalculé contre `calib/textes_sens/A_base.npz` | `python etats.py <texte.txt> <sortie.npz>` |
| `etats1.py` | les mêmes états, le texte lu d'un seul trait (pas de « puits » aux tokens 512 et 1024) ; garde aussi les identifiants des tokens | `python etats1.py <texte.txt> <sortie.npz>` |
| (écoute) | l'écoute elle-même se fait avec le banc existant, pont d'aujourd'hui (habitude commune) | `python calib/relire_npz.py --textes <sortie.npz> --k 12 --apres 50 --out <ecoute.npz>` (~18 min pour 1 341 tokens) |
| `mesure.py` | la mesure : passé = premiers 80 % en blocs de 24 tokens, budget 20 % ; bras rien · récents · hasard (R tirages) · porte seule · elle (ce qu'elle écrit) · elle (ce qu'elle chérit à la fin) · tout ; et la même chose en plus des récents ; bits par token sur la suite | `python mesure.py <ecoute.npz \| aucune> <etats.npz> <sortie.json> [R] [W] [budget] [graine] [fils]` |
| `porte_k.py` | la porte seule à plusieurs tempos, jugée par la même mesure (porte hors boucle, horloge du banc au flottant près ; témoin : 0 case différente de la porte du moteur à k de l'écoute) | `python porte_k.py <ecoute.npz> <etats.npz> <sortie.json de mesure.py> <k> [k ...]` |
| `controle_debut.py` | la porte gagne-t-elle parce qu'elle prend le début du texte ? bras « début », porte privée des deux premiers blocs, deux premiers blocs + hasard | `python controle_debut.py <etats.npz> <sortie.json de mesure.py>` |
