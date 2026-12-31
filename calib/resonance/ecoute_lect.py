"""Ecouter un texte avec l'observation `attention.lectures` (27/12/2026), sans toucher au banc d'ecoute : `calib/relire_npz.py` est lance tel quel.
Deux choses sont faites en memoire seulement : (1) si LECTURES=1, `attention.lectures` est mis a vrai dans la config que le banc passe au moteur
(le banc range alors tout seul les nouvelles colonnes `attention_*` : lect_n, lect_ilots, lect_accord, lect_resserrement, cout_geste, ...) ;
(2) ce que le banc ecrit d'habitude dans `calib/attention_sources/` va dans un dossier temporaire : rien n'est ecrit dans le depot.
VOISINES=6 : rend au pont son option `voisines` (run_ecoute_texte.projeter, decidee le 20/11 : des directions voisines pour des strates voisines, pour que
les lieux d'un texte soient des regions et non des strates isolees). A utiliser avec `--habitude none`, le seul chemin de relire_npz qui passe par `projeter`.
SCENE=40 : une sonde de l'idee d'Andrea (27/12) : donner a la FPS la SCENE LENTE du texte au lieu du mot a mot. Filtre du premier ordre, tau en u.t., sur
l'entree de chaque strate (le coeur commun de docs/ATTENTION_reconnaissance.md), puis remise a l'echelle du pont (chaque strate centree-reduite sur le texte,
rendue a l'ecart-type moyen de l'entree d'origine ; sans cela la scene, moyennee, passerait sous tous les seuils). Sonde seulement : rien n'est decide.
ENTREE=<fichier.npy> (29/12) : un autre pont. L'entree de chaque mot (mots x strates) est lue dans ce fichier, prepare hors moteur, a la place de celle du banc.
PARVOIX=1 (avec LECTURES=1 ; 28/12) : ecrit a cote de l'ecoute `<out>_parvoix.npz` : `xr` (pas x voix : le resserrement de l'ilot de chaque voix) et `xn` (taille de l'ilot).
DT=0.05 (31/12) : un autre pas de temps pour cette ecoute (dans la copie temporaire de la config ; a utiliser avec --k 24 pour qu'un mot dure toujours 1,2 u.t.). Pas avec SCENE.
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
if os.environ.get('SCENE'):
    import json, numpy as np
    _ec=banc.ecouter; _tau=float(os.environ['SCENE']); _dt=float(json.load(open(os.path.join(ROOT,'config.json')))['system']['dt'])
    def ecouter_scene(nom, mots, I_tok, k, seed, silence=200.0, N=None, reve=None):
        I=np.asarray(I_tok,dtype=float); a=float(np.exp(-k*_dt/_tau)); S=np.zeros_like(I); acc=np.zeros(I.shape[1])
        for i in range(len(I)): acc=a*acc+(1.0-a)*I[i]; S[i]=acc
        S=(S-S.mean(0))/(S.std(0)+1e-9)*float(I.std(0).mean())
        return _ec(nom, mots, S, k, seed, silence, N, reve)
    banc.ecouter=ecouter_scene
if os.environ.get('ENTREE'):                              # (29/12) un autre PONT : l'entree de chaque mot est lue dans un fichier .npy (mots x strates) prepare hors moteur
    import numpy as np                                   # (pont_rare_scene.py). Le banc et le moteur ne changent pas : seule l'entree donnee a banc.ecouter est remplacee, en memoire.
    _ec2=banc.ecouter; _ent=np.load(os.environ['ENTREE']).astype(float)
    def ecouter_entree(nom, mots, I_tok, k, seed, silence=200.0, N=None, reve=None):
        assert _ent.shape==np.asarray(I_tok).shape, (_ent.shape, np.asarray(I_tok).shape)
        return _ec2(nom, mots, _ent, k, seed, silence, N, reve)
    banc.ecouter=ecouter_entree
XR={'r':[], 'n':[], 'agg':[]}
if os.environ.get('PARVOIX')=='1':                       # (28/12) pour la sonde x : la lecture par voix (parvoix.py), ecrite A COTE de l'ecoute, dans <out>_parvoix.npz
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import parvoix, dynamics; parvoix.envelopper(dynamics, XR)
tmp=tempfile.mkdtemp(); os.makedirs(os.path.join(tmp,'calib','attention_sources')); shutil.copy(os.path.join(ROOT,'config.json'), os.path.join(tmp,'config.json'))
banc.ROOT=tmp
if os.environ.get('DT'):                                  # (31/12) banc du pas de temps : un autre pas, ecrit dans la COPIE temporaire de la config que lit le banc ; `config.json` du depot n'est pas touche.
    import json as _json; _c=_json.load(open(os.path.join(tmp,'config.json'))); _c['system']['dt']=float(os.environ['DT']); _json.dump(_c,open(os.path.join(tmp,'config.json'),'w'))
try: relire_npz.main()
finally: shutil.rmtree(tmp, ignore_errors=True)
if XR['r']:
    import numpy as _np; _o=sys.argv[sys.argv.index('--out')+1]; _d=_np.load(_o, allow_pickle=True); _a=_np.asarray(XR['agg'])
    assert len(_a)==len(_d['lect_resserrement']) and _np.array_equal(_a,_d['lect_resserrement'],equal_nan=True), (len(_a), len(_d['lect_resserrement']))   # un appel par pas, dans l'ordre
    _np.savez_compressed(_o[:-4]+'_parvoix.npz', xr=_np.asarray(XR['r'],dtype=_np.float32), xn=_np.asarray(XR['n'],dtype=_np.int16))
