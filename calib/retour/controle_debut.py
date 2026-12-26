"""Controle : la porte gagne-t-elle parce qu'elle prend le debut du texte ? Bras « debut » (les q premiers blocs), la porte privee
des deux premiers blocs (remplaces par ses suivants), et deux blocs du debut + sept au hasard. Meme mesure, meme cache.
usage: controle_debut.py <etats.npz> <mesure.json>"""
import sys, os, json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
M='Qwen/Qwen2.5-0.5B'; et=np.load(sys.argv[1],allow_pickle=True); J=json.load(open(sys.argv[2])); me=J['meta']
ids=et['ids'].astype(int); W,nb,q,passe=me['W'],me['nb'],me['q'],me['passe']; amorce=8; suite=ids[passe:]; note=np.arange(amorce,len(suite))
tk=AutoTokenizer.from_pretrained(M); mdl=AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32); mdl.eval(); TROU=tk(' (…) ', add_special_tokens=False)['input_ids']
def contexte(blocs):
    blocs=sorted(set(blocs)); out=[]; prec=None
    for b in blocs:
        if prec is not None and b!=prec+1: out+=TROU
        out+=ids[b*W:(b+1)*W].tolist(); prec=b
    if blocs and blocs[-1]!=nb-1: out+=TROU
    return out
CACHE=sys.argv[2]+'.cache.json'; cache=json.load(open(CACHE))
def bits(blocs):
    cle=','.join(str(b) for b in sorted(set(int(b) for b in blocs)))
    if cle not in cache:
        c=contexte(blocs); x=torch.tensor([c+suite.tolist()])
        with torch.no_grad(): lg=mdl(input_ids=x).logits[0]
        lp=torch.log_softmax(lg[len(c)+note-1].double(),-1); cache[cle]=float(-lp[torch.arange(len(note)),torch.tensor(suite[note])].mean()/np.log(2)); json.dump(cache,open(CACHE,'w'))
    return cache[cle]
h=np.array(J['res']['hasard']); bp=np.array(J['bp']); r=lambda v: f"{v:.3f} ({100*(h<v).mean():.0f} % des tirages font mieux)"
ordre=[int(b) for b in np.argsort(-bp)]; porte=ordre[:q]; sans=[b for b in ordre if b not in (0,1)][:q]
rng=np.random.default_rng(1); d2=[bits([0,1]+rng.choice(np.arange(2,nb),q-2,replace=False).tolist()) for _ in range(20)]
print(f"hasard {h.mean():.3f} (ecart-type {h.std():.3f}) | porte {r(bits(porte))} | debut (blocs 0 a {q-1}) {r(bits(list(range(q))))} | les deux premiers blocs seuls {bits([0,1]):.3f}")
print(f"porte sans les blocs 0 et 1 (remplaces par ses deux suivants) : {sorted(sans)} → {r(bits(sans))}")
print(f"blocs 0 et 1 + {q-2} au hasard (20 tirages) : {np.mean(d2):.3f} (ecart-type {np.std(d2):.3f}, de {min(d2):.3f} a {max(d2):.3f}) ; part de ces tirages qui font mieux que la porte : {100*np.mean(np.array(d2)<bits(porte)):.0f} %")
