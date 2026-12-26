"""Les etats caches du modele ouvert pour un texte, ranges comme calib/textes_sens/*.npz (cles mots, E, layer, model), par le
chemin du banc (run_ecoute_texte.plongement_modele : mots recolles par des espaces, fenetres de 512 tokens, couche 12).
Temoin : A_base.txt recalcule ici contre calib/textes_sens/A_base.npz.
usage: etats.py <texte.txt> <sortie.npz>"""
import sys, os, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT+'/calib'); sys.path.insert(0, ROOT)
import run_ecoute_texte as banc
M='Qwen/Qwen2.5-0.5B'; L=12
A=np.load(ROOT+'/calib/textes_sens/A_base.npz',allow_pickle=True); mots,E=banc.plongement_modele(' '.join(banc.tokens_mots(open(ROOT+'/calib/textes_sens/A_base.txt',encoding='utf-8').read())), M, L)
ok=[str(x) for x in A['mots']]==mots
print('temoin A_base : memes tokens', ok, '| tokens', len(mots), '| ecart max des etats', float(np.abs(E-A['E']).max()) if E.shape==A['E'].shape else ('formes', E.shape, A['E'].shape), '| etendue des etats', float(np.abs(A['E']).max()))
txt=open(sys.argv[1],encoding='utf-8').read(); mots,E=banc.plongement_modele(' '.join(banc.tokens_mots(txt)), M, L)
np.savez_compressed(sys.argv[2], mots=np.array(mots,dtype=object), E=E.astype(np.float32), layer=L, model=M)
print('texte :', len(banc.tokens_mots(txt)), 'mots,', len(mots), 'tokens, etats', E.shape, E.dtype)
