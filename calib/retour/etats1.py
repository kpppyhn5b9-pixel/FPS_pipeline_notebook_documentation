"""Les etats du modele pour un texte, en UNE seule fenetre (le modele lit le texte d'un trait, sans repartir de zero tous les 512
tokens comme le fait le banc). Meme tokenisation, meme couche 12. Sortie rangee comme calib/textes_sens/*.npz.
usage: etats1.py <texte.txt> <sortie.npz>"""
import sys, os, re, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
M='Qwen/Qwen2.5-0.5B'; L=12
txt=' '.join(re.findall(r"[^\s]+", open(sys.argv[1],encoding='utf-8').read()))
tok=AutoTokenizer.from_pretrained(M); mdl=AutoModel.from_pretrained(M, torch_dtype=torch.float32); mdl.eval()
ids=tok(txt, return_tensors='pt', add_special_tokens=False)['input_ids'][0]
with torch.no_grad(): E=mdl(input_ids=ids[None], output_hidden_states=True).hidden_states[L][0].numpy()
mots=[tok.decode([int(i)]) for i in ids]
np.savez_compressed(sys.argv[2], mots=np.array(mots,dtype=object), E=E.astype(np.float32), layer=L, model=M, ids=ids.numpy())
print('une fenetre :', len(mots), 'tokens, etats', E.shape)
