# La garde : ce qu'elle lit vraiment (lecture du code et mesures hors ligne, 26/12/2026)

> **D'où vient cette note.** Écrite le 26/12/2026 par un agent de lecture lancé par Claude, à la demande d'Andréa (« vérifier ce que
> la garde lit vraiment »). Le texte ci-dessous est celui de l'agent, chemins de fichiers adaptés. Claude a recalculé de son côté,
> avec un code indépendant, la référence de repos, les voisinages et la garde sur quatorze états construits : mêmes chiffres. Les
> sept scripts, déposés ensuite dans `calib/garde/`, ont été relancés depuis le dépôt : sorties identiques (`calib/garde/resultats/`).
> Aucun fichier du moteur n'a été touché. Relecture d'ensemble : `docs/AJUSTEMENTS_candidats_relecture.md`.

Rien n'a été modifié dans le dépôt. Tout est lu dans le code, rejoué hors ligne sur les `theta` enregistrés
(les runs du banc de résonance, dossier `FPS_RES`), ou mesuré sur des états construits passés dans les fonctions du moteur
(`dynamics.local_coherence`, `dynamics.attention_guard`, voisinages reconstruits comme `simulate.py` l.217-225).
Une seule exécution du moteur : les 650 premiers pas du témoin de graine 12345 (15 s), pour lire en mémoire ce qu'il passe à
la garde (témoin renforcé, section 2). Scripts : `calib/garde/` ; sorties : `calib/garde/resultats/`. Empreintes des fichiers lus (sha256, 16 premiers caractères) :
`simulate.py` 8538a331e5e31c72 · `dynamics.py` 3c01df3815fecd6d · `init.py` 4309ddc91059c25f · `utils.py` ab639d9448cfb171 ·
`config.json` 12f182c62c9f90c4 (inchangées entre le début et la fin du travail). D'autres fichiers du dépôt ont été modifiés
pendant la session par un autre travail (`.git/`, `calib/resonance/`) ; aucun par celui-ci.

## Réponse courte

**L'affirmation du rapport tient en partie.** Le mécanisme qu'elle décrit est exact dans ce code ; sa conséquence dépend de
la taille des amas ; et le constat mesuré est plus large qu'elle.

1. **Mécanisme : oui.** Le voisinage de couplage est de deux voix (n−1 et n+1, poids 0,5 / 0,5, la voix elle-même n'y est pas),
   donc Rloc_n = |cos((θ_{n+1} − θ_{n−1})/2)| (écart numérique 2·10⁻¹⁶). Dans un chœur fait d'amas cohérents, seules les deux voix
   qui bordent chaque frontière lisent autre chose que 1.
2. **Unisson contre peu de grands amas : la garde ne les distingue pas.** Référence de repos 0,3104.
   Unisson : σ_Rloc = 0, garde 0. Deux amas de 50 : σ = 0,061 (0,20 × repos), garde moyenne 0,005 (nulle dans 94 % des tirages).
   Quatre amas de 25 : σ = 0,114 (0,37 ×), garde moyenne 0,03 (nulle dans 83 %). Deux amas alternés (voix paires / impaires) :
   σ = 0 exactement, garde 0, alors que leur cohérence globale va de 0,08 à 1,00.
3. **Amas petits : elle les distingue de l'unisson, en les lisant comme le repos.** Dix amas de 10 : σ = 0,191 (0,61 ×), garde
   moyenne 0,42 (très dispersée : nulle dans 18 % des tirages, pleine dans 7 %). Vingt amas de 5 : 0,83 ×, garde 0,89.
   Amas de 3 voix ou moins : ≥ 0,97 ×, garde ≈ 1. La bascule se fait entre des amas d'environ 6 voix (garde 0,82) et 17 voix
   (garde 0,13).
4. **Plus large que l'affirmation :** la garde lit la même chose pour son repos réel (0,99 × ; garde 1), pour des phases
   tirées au hasard (0,99 × ; garde 1), pour le repos dont on a détruit toutes les relations entre voix (0,99 ×), et presque la
   même pour une chimère classique moitié cohérente moitié incohérente (0,91 × ; garde 0,99). Sa référence de repos (0,3104 ;
   0,3098 ; 0,3106 selon la graine) est le niveau de hasard de la mesure (0,3078 à 0,3084 en théorie ; 0,306 en moyenne sur 100 000 tirages).
5. **Dans les 33 runs enregistrés la garde n'a jamais freiné** (1,000 à tous les pas). Le point le plus bas : 0,813 × repos
   (seuil du frein : 0,80). Le stimulus déplace σ_Rloc de +0,002 en moyenne (de −0,004 à +0,011), dans le bruit entre
   fenêtres du témoin (± 0,006 à 0,008).
6. **Ce qu'il faudrait pour qu'elle freine** (états construits) : qu'environ deux tiers des voix aient leurs deux voisines
   alignées. Un bloc cohérent de 60 voix sur 100 : garde 0,96 ; 66 voix : 0,90 ; 80 voix : 0,50 ; 90 voix : 0,10. Un îlot de 12 à
   20 voix (ce que le geste désigne ici) laisse σ à 0,998 × repos.

Témoins : **PASS** (détail en 2), avec une réserve sur leur force, levée pour la graine 12345 seulement.

---

## 1. Définitions exactes

| objet | où | ce que fait le code |
|---|---|---|
| poids de couplage | `utils.py` l.778-840, boucle l.817-819 ; `config.json` `coupling` = spiral, c = 0,1, `closed` false, `mirror` false ; posés dans `init.py` l.248 et l.255 | pour i = 0 … N−2 : `W[i, i+1] = +c`, `W[i, i-1] = −c`. La ligne N−1 n'est pas remplie. Pour i = 0, `W[0, -1]` écrit dans la colonne 99 (indice négatif de Python). |
| voisinages `_rloc_neigh` | `simulate.py` l.217-225 | pour chaque voix : indices où \|w\| > 10⁻¹², poids \|w\| normalisés à somme 1 |
| résultat vérifié | reconstruit par `lib_garde.build_neigh` | voix 1 à 98 : voisines {n−1, n+1}, poids 0,5 et 0,5 ; **voix 0 : voisines {1, 99}** ; **voix 99 : aucune voisine**. Identique pour les graines 12345, 7 et 777 (les poids ne dépendent pas de la graine). |
| Rloc par voix | `dynamics.py` l.1636-1639 (`local_coherence`) | `Rloc_n = \|Σ_j pw_j·e^{iθ_j}\|` sur le voisinage ; 1,0 pour une voix sans voisine (donc Rloc_99 = 1 à tous les pas). Forme fermée : \|cos((θ_{n+1} − θ_{n−1})/2)\|. |
| phase passée | `simulate.py` l.514-516 | `_theta_att = phase_acc + _phi_prev` : phase intégrée avant l'intégration du pas, plus φ_n du pas précédent (signature pentagonale 2π·(n mod 5)/5, `init.py` l.92, et sa petite danse) |
| σ_Rloc | `simulate.py` l.517 | `float(np.std(_rloc_att))` : écart-type entre les 100 voix (voix 99 comprise), à l'instant, sans lissage |
| référence de repos | `simulate.py` l.287 (fenêtre = celle de l'activité : `activite.calib_start_t` 40, `calib_window_t` 20), l.518-521 | σ empilé tant que 40 ≤ t < 60 (200 valeurs) ; au premier pas où t ≥ 60 (pas 600), la **médiane** est figée dans `sigma_ref_value`. Jamais révisée ensuite. |
| garde | `dynamics.py` l.1642-1646 (`attention_guard`), appelée `simulate.py` l.522 | `clip((σ/ref − 0,5)/0,3, 0, 1)` ; 1,0 sans référence (donc avant t = 60) ou si ref ≤ 10⁻⁶. Rampe linéaire : 1 à partir de 0,8 × ref, 0,5 à 0,65 ×, 0 à 0,5 ×. Un seul côté (un σ au-dessus du repos ne freine jamais), pas d'hystérésis, pas de mémoire : un creux d'un pas freine un pas. |
| ce qu'elle multiplie | `simulate.py` l.611-612 → `dynamics.py` l.1613-1633 (`attention_delta_fn`) | l.1623 : garde ≤ 0 → Δf nul partout. l.1629 : `κ·garde·s·(f̄_îlot − f_n)` (compression des rythmes). l.1632 : `K₀·s·garde·\|Z_k\|·sin(arg Z_k − θ_n)/2π` (accrochage de phase). Un même scalaire pour tous les îlots et toutes les voix. Puis `fn_t = max(fn_t + Δf, 1e-6)` (l.615). |
| ce qu'elle ne multiplie pas | `simulate.py` l.523-610 | la saillance s (l.610), l'attachement m, le silence, le rappel, le rêve. Le geste d'un rappel passe par la même `attention_delta_fn` : il est freiné comme les autres. |
| journal | `simulate.py` l.1158 et l.1191 | colonne `attention_garde` |

Contrôles directs (lecture seule, 1 s) : les huit valeurs de `attention_guard` attendues (dont les cinq de `test_fps.py`
l.1148-1153) : **PASS** ; `attention_delta_fn(garde = 0,5)` = 0,5 × `attention_delta_fn(garde = 1)` à 0,0 près ; garde = 0 →
tout nul ; aucune voix hors îlot touchée.

À côté de la garde, σ_Rloc sert aussi de seconde composante à la signature du soi (`simulate.py` l.535), et `_rloc_att` va à
`cherished_update_rloc` (l.536), au rêve du substrat (l.582) et aux éclats (l.992-994). Je n'ai pas étudié ces lecteurs.

Écarts entre la consigne et le code ou les documents :
- `docs/Attention.md` n'existe pas ; le fichier est `Attention.md` à la racine (frein : l.1348 ; essai de mise en défaut :
  l.1368-1386). `docs/GLOSSAIRE_deux_portes.md` et `docs/CARTE_chantiers.md` ne définissent pas la garde. Les définitions sont
  dans `docs/FPS_aujourdhui.md` l.67-70, `docs/ATTENTION_sources_saillance.md` l.157-161, `docs/CARTE_etats_boucle.md` l.35 et
  l.64.
- La formule Rloc_n = |cos((θ_{n+1} − θ_{n−1})/2)| et le niveau 2/π sont déjà écrits dans `docs/DOUBLONS_metriques.md`
  l.548-566 et `docs/REGULATION_etat_des_lieux.md` l.16-18. Ce travail les confirme et les rattache à la garde.
- « Elle tient par paires de voisines accrochées » : ces paires existent mais Rloc ne lit pas la paire (n, n+1) ; voir 6.

## 2. Témoins

**(a) Garde rejouée contre garde journalisée — PASS, mais faible.** `q2_temoin.py` recalcule Rloc, σ, la référence et la garde
depuis `theta`, pour les 3 témoins puis les 30 autres fichiers `res_*.npz`.

| fichier | référence rejouée (200 valeurs) | σ / réf sur t ≥ 60 : min, médiane, max | garde rejouée min | garde journalisée min | écart max | verdict |
|---|---|---|---|---|---|---|
| tem_s12345 | 0,310357 | 0,8386 · 0,9928 · 1,1146 | 1,0000 | 1,0000 | 0,0 | PASS |
| tem_s7 | 0,309803 | 0,8318 · 0,9894 · 1,1177 | 1,0000 | 1,0000 | 0,0 | PASS |
| tem_s777 | 0,310558 | 0,8394 · 0,9888 · 1,1402 | 1,0000 | 1,0000 | 0,0 | PASS |
| les 30 autres | mêmes références par graine | min de 0,8132 à 0,8611 | 1,0000 | 1,0000 | 0,0 | PASS (30 sur 30) |

Réserve : la garde journalisée vaut 1,0 à tous les pas de tous les fichiers. L'accord dit seulement que σ/réf rejoué ne passe
jamais sous 0,8 (au plus bas 0,8132, `l6_disp_s777`, t = 230,4). Une référence rejouée trop basse ne serait pas vue par ce témoin.

**(b) Témoin renforcé, graine 12345 — PASS.** `q2b_temoin_moteur.py` relance le moteur dans le montage du banc (T = 340, sans
foyer), lit en mémoire ce que le moteur passe lui-même à `attention_guard`, et arrête le processus après 650 pas (15 s).
`q2c_compare_moteur.py` compare :

| contrôle | résidu | verdict |
|---|---|---|
| θ vu par le moteur contre θ enregistré dans `res_tem_s12345.npz` (650 pas) | 0,0 | PASS |
| σ passé à `attention_guard` contre `std(local_coherence(θ enregistré))` | 0,0 | PASS |
| référence : `None` jusqu'au pas 599 (t = 59,9), posée au pas 600 (t = 60,0) ; moteur 0,310357380471, hors ligne 0,310357380471 ; constante ensuite | 0,0 | PASS |
| garde renvoyée par le moteur contre garde rejouée, et contre garde journalisée | 0,0 | PASS |

Non fait : ce témoin renforcé pour les graines 7 et 777.

## 3. États construits (ce que la garde lit)

`q3_q5_etats.py` ; 4000 tirages par état aléatoire ; rapports contre 0,3104 (graine 12345). « Amas contigus » = blocs de voix
voisines de phase identique, un décalage tiré au hasard par amas.

| état | Rloc moyen | Rloc : centiles 5 / 25 / 50 / 75 / 95 | voix à Rloc > 0,95 | voix à Rloc < 0,30 | σ_Rloc (moyenne ± é.-t. entre tirages) | σ / repos [5 % ; 95 %] | garde moyenne | tirages à garde 0 | tirages à garde 1 |
|---|---|---|---|---|---|---|---|---|---|
| (a) unisson | 1,000 | 1,00 partout | 100 % | 0 % | 0,0000 | 0,000 | 0,000 | 100 % | 0 % |
| (a′) phases intégrées égales + signatures pentagonales | 0,316 | 0,31 partout | 1 % | 0 % | 0,0688 | 0,222 | 0,000 | 100 % | 0 % |
| (b) 2 amas contigus de 50 | 0,989 | 1,00 partout | 98 % | 1 % | 0,0611 ± 0,0524 | 0,197 [0,00 ; 0,51] | 0,005 | 94 % | 0 % |
| (b) 4 amas contigus de 25 | 0,975 | 0,90 / 1 / 1 / 1 / 1 | 94 % | 1 % | 0,1144 ± 0,0430 | 0,369 [0,11 ; 0,57] | 0,032 | 83 % | 0 % |
| (b) 10 amas contigus de 10 | 0,931 | 0,40 / 1 / 1 / 1 / 1 | 85 % | 4 % | 0,1907 ± 0,0396 | 0,615 [0,39 ; 0,82] | 0,421 | 18 % | 7 % |
| (b) 10 amas de 10, bruit interne 0,2 rad | 0,923 | 0,40 / 0,97 / 0,99 / 1 / 1 | 83 % | 4 % | 0,1883 ± 0,0376 | 0,607 [0,39 ; 0,80] | 0,396 | 18 % | 5 % |
| (b) 2 amas alternés (voix paires / impaires) | 1,000 | 1,00 partout | 100 % | 0 % | 0,0000 | 0,000 | 0,000 | 100 % | 0 % |
| (b) 4 amas, appartenance tirée au hasard | 0,727 | 0,10 / 0,50 / 0,87 / 1 / 1 | 41 % | 15 % | 0,2814 ± 0,0892 | 0,907 [0,31 ; 1,29] | 0,819 | 12 % | 74 % |
| (c) chimère : 50 cohérentes + 50 au hasard | 0,815 | 0,15 / 0,70 / 1 / 1 / 1 | 59 % | 10 % | 0,2834 ± 0,0222 | 0,913 [0,79 ; 1,03] | 0,993 | 0 % | 94 % |
| (d) phases au hasard | 0,641 | 0,08 / 0,39 / 0,71 / 0,93 / 1,00 | 21 % | 19 % | 0,3062 ± 0,0148 | 0,987 [0,91 ; 1,06] | 1,000 | 0 % | 100 % |
| (+) gradient constant, 1 rad par voix | 0,543 | 0,54 partout | 1 % | 0 % | 0,0518 | 0,167 | 0,000 | 100 % | 0 % |
| (e) repos réel, graine 12345, t 100-200 | 0,630 | 0,08 / 0,37 / 0,70 / 0,92 / 1,00 | 20 % | 20 % | 0,3081 ± 0,0127 | 0,993 [0,92 ; 1,06] | 1,000 | 0 % | 100 % |
| (e) repos réel, graine 7 | 0,636 | 0,08 / 0,38 / 0,71 / 0,93 / 1,00 | 21 % | 20 % | 0,3072 ± 0,0151 | 0,992 [0,91 ; 1,07] | 1,000 | 0 % | 100 % |
| (e) repos réel, graine 777 | 0,642 | 0,08 / 0,39 / 0,72 / 0,93 / 1,00 | 21 % | 19 % | 0,3068 ± 0,0157 | 0,988 [0,90 ; 1,07] | 1,000 | 0 % | 100 % |

Lecture :
- **Unisson contre plusieurs amas cohérents.** Pour 2 et 4 grands amas : même lecture que l'unisson (frein fermé ou presque).
  Pour 10 amas de 10 : lecture intermédiaire et instable d'un tirage à l'autre. Pour des amas sans lieu (appartenance au hasard) :
  lecture proche du repos.
- **La garde lit un écart-type, pas une cohérence.** Tout état où Rloc est le même partout donne σ ≈ 0 et ferme le frein, quelle
  que soit cette valeur commune : 1,00 (unisson), 0,54 (gradient constant), 0,31 (phases intégrées égales, signatures comprises).
- **Repos réel et phases au hasard** : mêmes centiles de Rloc à 0,02 près, même σ (0,307-0,308 contre 0,306), même garde.
- **Chimère classique** : σ plus bas que le hasard (0,283 contre 0,306), parce que les voix incohérentes ont déjà, entre elles, un
  Rloc étalé de 0 à 1 ; ajouter des voix à Rloc = 1 ne creuse pas le contraste.

**Taille de l'amas contre taille du voisinage** (amas contigus couvrant tout le chœur, 2000 tirages par ligne). Un amas de L voix
a L − 2 voix intérieures (Rloc = 1) et 2 voix de bord (Rloc = |cos(décalage/2)|) : la part des voix de bord vaut 2/L.

| taille L | amas | voix de bord (mesuré) | σ_Rloc | σ / repos | garde moyenne | tirages à garde 0 | tirages à garde 1 | R global moyen |
|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 96 % | 0,3062 | 0,986 | 1,000 | 0 % | 100 % | 0,089 |
| 2 | 50 | 96 % | 0,3045 | 0,981 | 0,999 | 0 % | 99 % | 0,126 |
| 3 | 34 | 64 % | 0,3005 | 0,968 | 0,995 | 0 % | 97 % | 0,154 |
| 4 | 25 | 48 % | 0,2785 | 0,897 | 0,962 | 0 % | 82 % | 0,177 |
| 5 | 20 | 38 % | 0,2569 | 0,828 | 0,893 | 0 % | 62 % | 0,201 |
| 6 | 17 | 32 % | 0,2419 | 0,779 | 0,817 | 1 % | 45 % | 0,216 |
| 8 | 13 | 24 % | 0,2153 | 0,694 | 0,620 | 6 % | 20 % | 0,250 |
| 10 | 10 | 18 % | 0,1902 | 0,613 | 0,413 | 17 % | 6 % | 0,284 |
| 15 | 7 | 13 % | 0,1606 | 0,518 | 0,202 | 43 % | 1 % | 0,340 |
| 17 | 6 | 11 % | 0,1461 | 0,471 | 0,132 | 56 % | 0 % | 0,376 |
| 20 | 5 | 9 % | 0,1320 | 0,425 | 0,077 | 71 % | 0 % | 0,395 |
| 25 | 4 | 7 % | 0,1158 | 0,373 | 0,031 | 84 % | 0 % | 0,453 |
| 50 | 2 | 3 % | 0,0639 | 0,206 | 0,005 | 94 % | 0 % | 0,626 |
| 100 | 1 | 0 % | 0,0000 | 0,000 | 0,000 | 100 % | 0 % | 1,000 |

(Lignes L = 7, 12, 34 dans `q3_q5_etats.txt`.) Des **paires** accrochées (L = 2) se lisent comme le hasard : dans une paire,
chaque voix a une voisine hors de la paire. Contrôle analytique : si une part p des voix lit une différence au hasard et le reste
lit 1, σ² = p·v + p(1−p)(1−m)², avec m = 2/π et v = 1/2 − 4/π² ; σ/repos = 0,80 à p = 0,34 et 0,50 à p = 0,113, en accord avec la
table.

**Un seul bloc cohérent de n voix, le reste au hasard** (2000 tirages par ligne) :

| voix cohérentes | 0 | 12 | 20 | 30 | 40 | 50 | 60 | 66 | 70 | 75 | 80 | 85 | 90 | 95 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| σ / repos | 0,988 | 0,998 | 0,998 | 0,986 | 0,957 | 0,912 | 0,851 | 0,806 | 0,767 | 0,715 | 0,648 | 0,579 | 0,484 | 0,354 | 0,000 |
| garde moyenne | 1,000 | 1,000 | 1,000 | 1,000 | 0,999 | 0,992 | 0,959 | 0,902 | 0,828 | 0,696 | 0,498 | 0,298 | 0,096 | 0,007 | 0,000 |
| R global moyen | 0,089 | 0,140 | 0,209 | 0,303 | 0,405 | 0,501 | 0,601 | 0,660 | 0,702 | 0,751 | 0,800 | 0,851 | 0,900 | 0,950 | 1,000 |

σ monte très légèrement jusqu'à environ 14 voix cohérentes (0,999 ×), revient au niveau de départ vers 30, et ne passe sous 0,8 ×
qu'au-delà de 66.

## 4. Dans les runs enregistrés avec stimulus (t de 200 à 260)

`q4_stimulus.py`, `q4b_creux.py`. Les runs sont identiques à leur témoin avant t = 200 (écart max de θ : 0,0), donc la différence
appariée run − témoin, pas à pas, isole l'effet du stimulus.

| run | condition | centre | σ × repos, moyenne : run / témoin | différence appariée (moyenne ± é.-t. sur 600 pas) | σ × repos, minimum : run / témoin | pas sous 0,85 : run / témoin | garde minimum (rejouée = journalisée) |
|---|---|---|---|---|---|---|---|
| l6_tenu_s12345 | foyer | 61 | 0,9802 / 0,9771 | +0,0031 ± 0,0270 | 0,8353 / 0,8622 | 4 / 0 | 1,000 |
| l6_disp_s12345 | foyer | 83 | 0,9804 / 0,9771 | +0,0033 ± 0,0312 | 0,8532 / 0,8622 | 0 / 0 | 1,000 |
| bal_c14_s12345 | foyer | 14 | 0,9880 / 0,9771 | +0,0109 ± 0,0338 | 0,8493 / 0,8622 | 1 / 0 | 1,000 |
| bal_c26_s12345 | foyer | 26 | 0,9850 / 0,9771 | +0,0079 ± 0,0293 | 0,8631 / 0,8622 | 0 / 0 | 1,000 |
| bal_c38_s12345 | foyer | 38 | 0,9778 / 0,9771 | +0,0007 ± 0,0295 | 0,8287 / 0,8622 | 4 / 0 | 1,000 |
| bal_c44_s12345 | foyer | 44 | 0,9758 / 0,9771 | −0,0013 ± 0,0274 | 0,8268 / 0,8622 | 4 / 0 | 1,000 |
| bal_c50_s12345 | foyer | 50 | 0,9751 / 0,9771 | −0,0020 ± 0,0338 | 0,8257 / 0,8622 | 6 / 0 | 1,000 |
| bal_c72_s12345 | foyer | 72 | 0,9862 / 0,9771 | +0,0091 ± 0,0278 | 0,8735 / 0,8622 | 0 / 0 | 1,000 |
| ep_c50_s12345 | épuisant | 50 | 0,9750 / 0,9771 | −0,0021 ± 0,0358 | 0,8292 / 0,8622 | 7 / 0 | 1,000 |
| l6_tenu_s7 | foyer | 14 | 0,9880 / 0,9874 | +0,0006 ± 0,0313 | 0,8281 / 0,8747 | 2 / 0 | 1,000 |
| l6_disp_s7 | foyer | 32 | 0,9901 / 0,9874 | +0,0027 ± 0,0319 | 0,8747 / 0,8747 | 0 / 0 | 1,000 |
| ep_c50_s7 | épuisant | 50 | 0,9937 / 0,9874 | +0,0063 ± 0,0331 | 0,8847 / 0,8747 | 0 / 0 | 1,000 |
| l6_tenu_s777 | foyer | 80 | 0,9851 / 0,9866 | −0,0015 ± 0,0347 | 0,8429 / 0,8753 | 1 / 0 | 1,000 |
| l6_disp_s777 | foyer | 58 | 0,9838 / 0,9866 | −0,0028 ± 0,0296 | 0,8132 / 0,8753 | 7 / 0 | 1,000 |
| ep_c50_s777 | épuisant | 50 | 0,9824 / 0,9866 | −0,0043 ± 0,0276 | 0,8795 / 0,8753 | 0 / 0 | 1,000 |

- **La garde freine-t-elle ?** Non, dans aucun des 15 runs ci-dessus ni dans les 18 autres fichiers (`2f_*`, `col_*`, témoins) :
  1,000 à tous les pas, aucun pas sous 0,80 × repos.
- **σ_Rloc bouge-t-il ?** Différence appariée moyenne sur les 15 runs : +0,0020 (de −0,0043 à +0,0109). Le témoin lui-même varie
  de ± 0,0058 à 0,0076 (écart-type) d'une fenêtre de 60 u.t. à l'autre. Aucun effet ne sort de ce bruit.
- **Les creux.** Pas sous 0,85 × repos : 36 sur 9000 pendant les stimulus (0,40 %), 12 sur 8400 dans les témoins (0,14 %), 0,37 %
  pour des phases au hasard. Non concluant : pour la graine 12345, quatre des creux sous 0,85 tombent à t ≈ 217,5 (un cinquième run
  y a son minimum, 0,853), là où le témoin a déjà son propre creux (0,8622) ; le stimulus l'approfondit de 0,01 à 0,04, sans le créer. Les témoins descendent à 0,832-0,839 sans
  stimulus (t = 120,9 ; 271,6 ; 163,7).

Ce que le geste fait là où il agit, et ce que σ en voit (accrochages mesurés sur t de 230 à 260) :

| run | centre | voix désignées (s > 0,05, moyenne) | paires de voisines accrochées, PLV > 0,8, tout le chœur : run / témoin | voix à deux voisines alignées (Rloc moyen > 0,9) : run / témoin | Rloc moyen des voix désignées : run / témoin | μ_Rloc du chœur : run / témoin | différence appariée de σ × repos |
|---|---|---|---|---|---|---|---|
| l6_tenu_s12345 | 61 | 14,9 | 13 / 13 | 6 / 1 | 0,790 / 0,637 | 0,667 / 0,644 | +0,0031 |
| l6_disp_s12345 | 83 | 16,7 | 14 / 13 | 2 / 1 | 0,731 / 0,638 | 0,667 / 0,644 | +0,0033 |
| bal_c14_s12345 | 14 | 20,3 | 23 / 13 | 11 / 1 | 0,830 / 0,652 | 0,677 / 0,644 | +0,0109 |
| bal_c26_s12345 | 26 | 16,6 | 22 / 13 | 10 / 1 | 0,859 / 0,617 | 0,671 / 0,644 | +0,0079 |
| bal_c38_s12345 | 38 | 14,0 | 18 / 13 | 1 / 1 | 0,754 / 0,683 | 0,648 / 0,644 | +0,0007 |
| bal_c44_s12345 | 44 | 13,4 | 16 / 13 | 3 / 1 | 0,777 / 0,673 | 0,657 / 0,644 | −0,0013 |
| bal_c50_s12345 | 50 | 15,3 | 18 / 13 | 6 / 1 | 0,820 / 0,657 | 0,663 / 0,644 | −0,0020 |
| bal_c72_s12345 | 72 | 15,4 | 17 / 13 | 4 / 1 | 0,735 / 0,647 | 0,657 / 0,644 | +0,0091 |
| ep_c50_s12345 | 50 | 8,5 | 13 / 13 | 1 / 1 | (aucune voix désignée plus de la moitié du temps) | 0,648 / 0,644 | −0,0021 |
| l6_tenu_s7 | 14 | 21,1 | 17 / 7 | 13 / 2 | 0,833 / 0,653 | 0,688 / 0,648 | +0,0006 |
| l6_disp_s7 | 32 | 14,8 | 15 / 7 | 11 / 2 | 0,866 / 0,649 | 0,678 / 0,648 | +0,0027 |
| ep_c50_s7 | 50 | 8,9 | 8 / 7 | 2 / 2 | 0,625 / 0,632 (1 voix) | 0,644 / 0,648 | +0,0063 |
| l6_tenu_s777 | 80 | 16,2 | 15 / 11 | 6 / 2 | 0,793 / 0,611 | 0,671 / 0,643 | −0,0015 |
| l6_disp_s777 | 58 | 15,1 | 15 / 11 | 4 / 2 | 0,734 / 0,597 | 0,657 / 0,643 | −0,0028 |
| ep_c50_s777 | 50 | 7,5 | 13 / 11 | 1 / 2 | 0,598 / 0,668 (1 voix) | 0,643 / 0,643 | −0,0043 |

- **Lié à l'endroit ?** Sur les 8 foyers calmes de la graine 12345 : Spearman(différence de σ, centre) = −0,17.
- **Lié au nombre de voix accrochées ?** Spearman avec les voix désignées +0,76 ; avec les paires accrochées en plus +0,31 ; avec
  les voix à deux voisines alignées en plus +0,40 (8 points). Sur les 15 runs : +0,21 et +0,40. Le signe est positif : quand le
  geste aligne plus de voix, σ **monte** un peu, ce que la table du bloc cohérent prédit pour un îlot de 12 à 20 voix (environ +1 %).
  Les écarts en jeu (au plus +0,011) restent de la taille du bruit ; à lire comme une indication.
- **Le geste est vu localement, pas par σ.** Le Rloc des voix désignées monte de 0,60-0,68 à 0,73-0,87 pour le foyer calme, et
  μ_Rloc du chœur passe de 0,643-0,648 (témoins) à 0,648-0,688 (foyers calmes), pendant que σ_Rloc reste à ± 1 %.

## 5. D'autres lectures sur les mêmes états (mesure seule)

`q3_q5_etats.py`, table 5. R global = |moyenne de e^{iθ}|. Amas de phase = groupes de voix reliées de proche en proche sur le
cercle (≤ 0,2 rad), au moins 3 voix, largeur ≤ 1 rad. Parois = paires de voisines (n, n+1) à plus de 0,5 rad. Indice de chimère =
variance, entre blocs de 10 (ou 5) voix contiguës, du paramètre d'ordre du bloc (Shanahan 2010, version à un instant).

| état | σ_Rloc | garde | μ_Rloc | R global [5 % ; 95 %] | amas de phase | part du plus gros amas | parois | ordre moyen par blocs de 10 | indice de chimère, blocs de 10 | indice de chimère, blocs de 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) unisson | 0,000 | 0,00 | 1,000 | 1,000 | 1,0 | 100 % | 0,0 | 1,000 | 0,0000 | 0,0000 |
| (a′) phases intégrées égales + signatures | 0,069 | 0,00 | 0,316 | 0,000 | 5,0 | 20 % | 99,0 | 0,000 | 0,0000 | 0,0000 |
| (b) 2 amas contigus de 50 | 0,061 | 0,00 | 0,989 | 0,642 [0,08 ; 1,00] | 1,9 | 53 % | 0,8 | 1,000 | 0,0000 | 0,0000 |
| (b) 4 amas contigus de 25 | 0,114 | 0,03 | 0,975 | 0,454 [0,12 ; 0,84] | 3,6 | 34 % | 2,5 | 0,927 | 0,0424 | 0,0000 |
| (b) 10 amas contigus de 10 | 0,191 | 0,42 | 0,931 | 0,279 [0,07 ; 0,54] | 7,5 | 25 % | 7,6 | 1,000 | 0,0000 | 0,0000 |
| (b) 10 amas de 10, bruit 0,2 rad | 0,188 | 0,40 | 0,923 | 0,278 [0,07 ; 0,53] | 2,1 | 17 % | 14,5 | 0,982 | 0,0001 | 0,0001 |
| (b) 2 amas alternés | 0,000 | 0,00 | 1,000 | 0,636 [0,08 ; 1,00] | 1,9 | 53 % | 84,1 | 0,636 | 0,0000 | 0,0000 |
| (b) 4 amas, appartenance au hasard | 0,281 | 0,82 | 0,727 | 0,453 [0,12 ; 0,84] | 3,6 | 37 % | 62,5 | 0,517 | 0,0225 | 0,0388 |
| (c) chimère 50 + 50 | 0,283 | 0,99 | 0,815 | 0,503 [0,42 ; 0,58] | 6,3 | 49 % | 42,1 | 0,642 | 0,1530 | 0,1138 |
| (d) phases au hasard | 0,306 | 1,00 | 0,641 | 0,089 [0,02 ; 0,17] | 1,8 | 11 % | 83,3 | 0,283 | 0,0204 | 0,0387 |
| (+) gradient constant | 0,052 | 0,00 | 0,543 | 0,005 | 0,0 | 0 % | 99,0 | 0,200 | 0,0000 | 0,0000 |
| (e) repos réel, graine 12345 | 0,308 | 1,00 | 0,630 | 0,087 [0,02 ; 0,17] | 1,9 | 11 % | 82,7 | 0,281 | 0,0210 | 0,0396 |
| (e) repos réel, graine 7 | 0,307 | 1,00 | 0,636 | 0,091 [0,02 ; 0,17] | 1,9 | 11 % | 82,8 | 0,285 | 0,0208 | 0,0394 |
| (e) repos réel, graine 777 | 0,307 | 1,00 | 0,642 | 0,089 [0,02 ; 0,17] | 1,8 | 11 % | 83,8 | 0,285 | 0,0212 | 0,0382 |

Ce que chaque lecture sépare, sur ces états :
- **R global** : unisson 1,00 ; 4 amas 0,45 ; 10 amas 0,28 ; repos 0,09. Pour 2 amas il dépend du décalage tiré (0,08 à 1,00,
  moyenne 0,64) : deux amas presque en phase sont, pour lui, presque un unisson.
- **Parois le long de la chaîne** : unisson 0 ; K amas contigus ≈ K − 1 (0,8 ; 2,5 ; 7,6, les décalages de moins de 0,5 rad n'étant
  pas comptés) ; repos 83. Cette lecture passe par les paires (n, n+1), donc les signatures pentagonales y entrent (état a′ : 99).
- **Nombre d'amas de phase** : 1 ; 1,9 ; 3,6 ; 7,5. Fragile : 10 amas avec 0,2 rad de bruit interne tombent à 2,1, et le hasard
  donne 1,8 petits amas fortuits. Dépend des trois tolérances choisies.
- **Indice de chimère par blocs** : même angle mort que σ_Rloc pour la question posée (0 pour l'unisson comme pour des amas
  alignés sur les blocs ; le 0,042 des 4 amas de 25 vient des blocs de 10 qui enjambent une frontière). Il sépare en revanche la
  chimère 50 + 50 (0,153) du hasard (0,020) et du repos réel (0,021), ce que σ_Rloc ne fait pas (0,283 ; 0,306 ; 0,308).
- **μ_Rloc** (déjà calculé par le moteur) : unisson 1,00 ; amas 0,93 à 0,99 ; repos 0,63-0,64 ; hasard 0,64. Il ne sépare pas
  l'unisson des amas, et ne sépare pas le repos du hasard.

## 6. Ce que la garde protège, vu de près

`q6_repos.py`.

**Battement, pas carte fixe.** Au repos (t de 100 à 200), 96,1 % ; 98,9 % ; 97,8 % de la variance de Rloc(t, n) est temporelle
(chaque voix passe de 0 à 1 au fil du temps), 3,9 % ; 1,1 % ; 2,2 % vient d'une carte fixe entre voix. Le Rloc moyen dans le temps
vaut 0,60 à 0,66 pour 80 % des voix. La même lecture lissée sur 100 u.t. par voix donnerait un écart-type entre voix de 0,071 ;
0,049 ; 0,058 au lieu de 0,307-0,308 à l'instant.

**Les paires accrochées du repos ne sont pas ce qu'elle lit.**

| graine | paires (n, n+1) à PLV > 0,8, t 100-200 (sur 99) | paires (n−1, n+1) à PLV > 0,8 (sur 98) | Rloc moyen : voix d'une paire accrochée / autres | variance dans le temps : voix d'une paire / autres |
|---|---|---|---|---|
| 12345 | 8 | 2 | 0,592 (14 voix) / 0,632 (85 voix) | 0,0877 / 0,0927 |
| 7 | 1 | 1 | 0,635 (2 voix) / 0,633 | 0,0952 / 0,0944 |
| 777 | 2 | 1 | 0,628 (4 voix) / 0,639 | 0,0936 / 0,0929 |

Sur une fenêtre plus courte (t de 230 à 260, témoins) : 13 ; 7 ; 11 paires. Les voix d'une paire accrochée ont le même Rloc et
le même battement que les autres. Graine 12345 : la voix 96, au centre d'un triplet accroché (95-96 et 96-97), a un Rloc moyen de
0,22 — un triplet accroché à décalage fixe se lit bas, pas haut (compatible avec |cos(2π/5)| = 0,31 attendu quand les phases
intégrées sont égales et que seules les signatures diffèrent ; cause non vérifiée en détail).

**Substitut.** Chaque voix garde sa trajectoire de phase mais est décalée dans le temps d'un délai tiré au hasard (20 substituts
par graine) : toutes les relations entre voix sont détruites.

| graine | paires accrochées : réel / substitut | σ_Rloc : réel / substitut | σ × repos : réel / substitut | garde moyenne : réel / substitut |
|---|---|---|---|---|
| 12345 | 8 / 0,1 | 0,3081 / 0,3064 ± 0,0011 | 0,993 / 0,987 | 1,0000 / 1,0000 |
| 7 | 1 / 0,1 | 0,3072 / 0,3064 ± 0,0009 | 0,992 / 0,989 | 1,0000 / 1,0000 |
| 777 | 2 / 0,0 | 0,3068 / 0,3063 ± 0,0009 | 0,988 / 0,986 | 1,0000 / 1,0000 |

L'écart réel − substitut est de 0,2 à 0,6 % du repos, soit 0,5 à 1,5 écart-type entre substituts : au repos, la garde
ne lit pas, ou à peine, ce qui relie les voix entre elles.

**Marge au seuil et excursions spontanées** (témoins, t ≥ 60, 2800 pas) :

| graine | σ × repos : moyenne | écart-type | centiles 0,1 / 1 / 5 | minimum (t) | pas sous 0,85 | pas sous 0,80 | seuil 0,8 à combien d'écarts-types | temps de corrélation de σ |
|---|---|---|---|---|---|---|---|---|
| 12345 | 0,9913 | 0,0435 | 0,850 / 0,881 / 0,918 | 0,8386 (120,9) | 3 | 0 | 4,40 | 0,7 u.t. |
| 7 | 0,9899 | 0,0465 | 0,841 / 0,880 / 0,910 | 0,8318 (271,6) | 6 | 0 | 4,08 | 0,7 u.t. |
| 777 | 0,9862 | 0,0477 | 0,851 / 0,869 / 0,902 | 0,8394 (163,7) | 3 | 0 | 3,90 | 0,7 u.t. |

Phases tirées au hasard, 100 000 tirages, voisinages du moteur :

| N | σ_Rloc : moyenne, écart-type | σ / médiane : centile 1, minimum | tirages sous 0,8 (garde < 1) | tirages sous 0,65 (garde < 0,5) |
|---|---|---|---|---|
| 100 | 0,3065 ; 0,0151 | 0,878 ; 0,756 | 0,017 % | 0,0000 % |
| 30 | 0,3031 ; 0,0287 | 0,750 ; 0,492 | 2,707 % | 0,083 % |

À N = 100 le seuil est à environ 4 écarts-types du bruit d'échantillonnage de σ ; à N = 30, sans aucune structure, 2,7 % des
tirages feraient lire une garde sous 1. (Tirages indépendants, pas un run : `test_fps.py` l.1190 et l.1201 demandent une garde
minimale > 0,5 à N = 60 et N = 30, ce qui est cohérent, mais je n'ai lancé aucun run à petit N.)

**Autres faits relevés.**
- Départ : σ = 0 à t = 0 (toutes les phases égales), passe 0,8 × repos à t = 1,0 ; sur t de 20 à 40 : moyenne 0,3097. La fenêtre
  de référence 40-60 est donc en régime établi (min 0,2610, médiane 0,3104, max 0,3422).
- La voix 99 entre dans l'écart-type avec Rloc = 1 constant ; la voix 0 lit les voix 1 et 99. Effet sur σ au repos : le niveau
  théorique passe de 0,3078 (99 voix au hasard) à 0,3084.
- La garde et le geste lisent la même phase (`_theta_att`, signature comprise) : un îlot que le geste aligne est bien lu à
  Rloc → 1 par la garde.
- `docs/ATTENTION_ecoute.md` l.184 rapporte une garde à 0,77 (soit σ ≈ 0,73 × repos) à t = 2495 d'une longue écoute. Ce niveau est
  sous le minimum des 100 000 tirages au hasard (0,756). Je n'ai pas ces données ; non vérifié.

## Lectures et options (pour décision de l'autrice ; aucune n'est recommandée ici)

Ce que les mesures permettent de dire sur chaque voie, sans trancher :

1. **Garder la lecture actuelle.** Elle ferme le frein quand environ deux tiers des voix ont leurs voisines alignées, ou quand
   Rloc devient uniforme. Elle ne distingue pas unisson et grands amas (les deux ferment), ni repos, hasard et chimère 50 + 50
   (les trois laissent ouvert). Dans les runs enregistrés elle n'est jamais sollicitée.
2. **Lire R global à côté.** Sépare l'unisson (1,00) de 4 amas (0,45) et de 10 amas (0,28) ; reste ambigu pour 2 amas (0,08 à
   1,00). Au repos : 0,09.
3. **Lire les parois ou les domaines le long de la chaîne.** Compte directement les amas contigus (0 ; ≈ K − 1). Demande un seuil
   d'écart de phase et un choix sur les signatures.
4. **Lire un indice par communautés (blocs).** Sépare la chimère du hasard et du repos (0,153 contre 0,020), ce que σ_Rloc ne
   fait pas ; garde le même angle mort entre unisson et amas alignés ; dépend du découpage.
5. **L'échelle du voisinage.** Avec deux voisines, la bascule se fait pour des amas de 6 à 17 voix ; tout ce qui est plus fin que
   3 voix se lit comme du hasard. Une autre largeur déplacerait cette bascule ; non mesuré.
6. **Le temps.** σ instantané fluctue de 4,4 à 4,8 % (corrélation 0,7 u.t.) ; lissé par voix sur 100 u.t., il lirait 0,05-0,07 au
   repos. Une lecture dans le temps changerait donc la référence d'un facteur 4 à 6 ; son comportement sous stimulus n'a pas été
   mesuré.

Questions que ces mesures laissent à l'autrice : quel « trop uniforme » la garde doit reconnaître (l'unisson seul, ou aussi
quelques grands amas) ; si son repos doit se distinguer de phases au hasard dans cette lecture ; si le frein doit pouvoir être
atteint par ce que le geste sait produire (12 à 21 voix désignées ici, pour un seuil vers 66).

## Relancer

```
export FPS_RES=<dossier des res_*.npz du banc de résonance> FPS_OUT=<dossier de travail>
cd calib/garde
python3 q2_temoin.py            # 35 s ; écrit q2_temoin.txt et les séries sig_*.npz dont les scripts suivants ont besoin
python3 q2b_temoin_moteur.py 12345 650   # 15 s ; 650 premiers pas du moteur, écrit moteur_debut_s12345.npz
python3 q2c_compare_moteur.py 12345      # 1 s ; q2c_compare_moteur.txt
python3 q3_q5_etats.py          # 75 s ; q3_q5_etats.txt (tables 3, 3b, 3c, 5)
python3 q4_stimulus.py          # 20 s ; q4_stimulus.txt
python3 q4b_creux.py            # < 1 s ; q4b_creux.txt
python3 q6_repos.py             # 57 s ; q6_repos.txt
```
`lib_garde.py` porte la reconstruction des voisinages et le rejeu de la garde. Graines des tirages fixées dans les scripts.
Un seul processus à la fois. `q2b` est le seul script qui fait tourner le moteur (dans un dossier temporaire sous
le dossier de travail `FPS_OUT`, supprimé à la fin ; rien n'est écrit dans le dépôt, pas de `.pyc`).

## Ce que je n'ai pas vérifié

- Aucun run où la garde freine n'était disponible : le chemin « garde < 1 » est lu dans le code et contrôlé sur la fonction
  (linéarité du geste), pas observé dans une dynamique. L'effet de la garde sur le chœur (avec ou sans frein) n'a pas été mesuré.
- Le témoin renforcé (arguments réels du moteur) n'a été fait que pour la graine 12345 et les 650 premiers pas.
- Les états construits sont des instantanés : je n'ai pas cherché si le moteur peut atteindre ou tenir un unisson, de grands
  amas ou une chimère 50 + 50.
- Amas construits à phase identique (une variante à 0,2 rad de bruit) ; pas d'amas accrochés en fréquence avec un gradient de
  phase interne, hormis le gradient constant.
- Les fichiers `2f_*` et `col_*` ne figurent que dans le témoin (2), pas dans les tables de 4.
- Petit N : seulement des tirages de phases au hasard à N = 30, aucun run du moteur.
- Les corrélations de 4 portent sur 8 ou 15 runs non indépendants (trois graines).
- La cause du Rloc bas de la voix 96 ; la garde à 0,77 de la longue écoute ; l'usage de σ_Rloc dans la signature du soi et de
  Rloc dans le rêve et les éclats.
- La suite de tests du dépôt n'a pas été lancée.
- Le compte d'amas de phase et l'indice par blocs dépendent de tolérances et d'un découpage que j'ai choisis ; d'autres choix
  donneraient d'autres chiffres pour ces deux colonnes.
