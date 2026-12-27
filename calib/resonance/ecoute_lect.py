"""Ecouter un texte avec l'observation `attention.lectures` (27/12/2026), sans toucher au banc d'ecoute : `calib/relire_npz.py` est lance tel quel.
Deux choses sont faites en memoire seulement : (1) si LECTURES=1, `attention.lectures` est mis a vrai dans la config que le banc passe au moteur
(le banc range alors tout seul les nouvelles colonnes `attention_*` : lect_n, lect_ilots, lect_accord, lect_resserrement, cout_geste, ...) ;
(2) ce que le banc ecrit d'habitude dans `calib/attention_sources/` va dans un dossier temporaire : rien n'est ecrit dans le depot.
VOISINES=6 : rend au pont son option `voisines` (run_ecoute_texte.projeter, decidee le 20/11 : des directions voisines pour des strates voisines, pour que
les lieux d'un texte soient des regions et non des strates isolees). A utiliser avec `--habitude none`, le seul chemin de relire_npz qui passe par `projeter`.
FPS_ROOT : la racine du depot a utiliser (par defaut celle de ce fichier) ; sert au temoin « moteur d'avant » (un autre arbre du depot).
usage: [LECTURES=1] [FPS_ROOT=...] python ecoute_lect.py --textes <texte.npz> [--k 12 --apres 50 --seed 12345 ...] --out <ecoute.npz>"""
import os, sys, shutil, tempfile
ROOT=os.environ.get('FPS_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')))
sys.dont_write_bytecode=True; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT,'calib'))
import relire_npz, run_ecoute_texte as banc, simulate
if os.environ.get('LECTURES')=='1':
    _orig=simulate.run_fps_simulation
    def avec_lectures(cfg, *a, **k):
        cfg['attention']['lectures']=True; return _orig(cfg, *a, **k)
    simulate.run_fps_simulation=avec_lectures
if os.environ.get('VOISINES'):
    _proj=banc.projeter; _v=float(os.environ['VOISINES'])
    banc.projeter=lambda E, N, dirs_seed, echelle=0.25, dims_relatives=True, voisines=0.0: _proj(E, N, dirs_seed, echelle, dims_relatives, _v)
tmp=tempfile.mkdtemp(); os.makedirs(os.path.join(tmp,'calib','attention_sources')); shutil.copy(os.path.join(ROOT,'config.json'), os.path.join(tmp,'config.json'))
banc.ROOT=tmp
try: relire_npz.main()
finally: shutil.rmtree(tmp, ignore_errors=True)
