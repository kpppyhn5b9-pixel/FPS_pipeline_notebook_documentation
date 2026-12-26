"""Fermer la boucle une fois, de la plus petite facon : elle rend des passages, le modele predit la suite.

Elle a ecoute le texte (ecoute .npz du banc relire_npz.py). Le PASSE = les premiers 80 % du texte, en blocs de W tokens ; la SUITE =
le reste. Elle rend un budget de 20 % des blocs du passe : ceux ou elle a le plus ECRIT dans sa memoire (somme, sur les pas du
token et sur les strates, des hausses de m et de m_long). Seconde lecture d'« elle », celle du banc d'ecoute (`passages`) : ce
qu'elle cherit ENCORE a la fin du passe (m lu par strate), et les blocs ou l'entree a le plus sonne sur ces strates. Le modele ouvert (le meme que celui qu'elle ecoute) recoit ces passages,
dans l'ordre du texte, puis les premiers tokens de la suite, et on lit a quel point il predit la suite (bits par token, plus bas =
mieux). Bras, a budget egal : rien · les blocs les plus RECENTS · des blocs au HASARD (R tirages) · ceux que la PORTE seule designe
(voix designees par cherished_context, sans elle) · les SIENS · et TOUT le passe (plafond). Seconde famille, le cas d'usage d'une
memoire : les recents + q blocs choisis parmi le reste (hasard, porte, elle), contre les 2q plus recents.
Les `amorce` premiers tokens de la suite sont donnes dans tous les bras ; on ne note que les suivants.
Les bras qui ne dependent pas d'elle (rien, tout, recents, hasard) peuvent etre calcules d'avance : `aucune` a la place de l'ecoute ;
chaque contexte note est garde dans <sortie>.cache.json et relu au passage suivant (memes tirages : meme graine, meme ordre).
usage: mesure.py <ecoute.npz | aucune> <etats.npz avec ids> <sortie.json> [R] [W] [budget] [graine] [fils]"""
import sys, os, json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
M='Qwen/Qwen2.5-0.5B'
AVANCE=(sys.argv[1]=='aucune'); ec=None if AVANCE else np.load(sys.argv[1],allow_pickle=True); et=np.load(sys.argv[2],allow_pickle=True); sortie=sys.argv[3]
R=int(sys.argv[4]) if len(sys.argv)>4 else 60; W=int(sys.argv[5]) if len(sys.argv)>5 else 24; budget=float(sys.argv[6]) if len(sys.argv)>6 else 0.2; graine=int(sys.argv[7]) if len(sys.argv)>7 else 0
if len(sys.argv)>8: torch.set_num_threads(int(sys.argv[8]))
ids=et['ids'].astype(int); n=len(ids)
if AVANCE: elle=porte=fin=np.zeros(n)
else:
    tok=ec['tok']; assert ec['I_tok'].shape[0]==n, (ec['I_tok'].shape, n)
    dm=np.diff(ec['m'],axis=0,prepend=ec['m'][:1])+np.diff(ec['m_long'],axis=0,prepend=ec['m_long'][:1]); pos=np.maximum(dm,0).sum(1)
    elle=np.array([pos[tok==i].sum() for i in range(n)])
    cx=(np.nan_to_num(ec['ctx'])>0.5).sum(1).astype(float); porte=np.array([cx[tok==i].mean() for i in range(n)])
    _nb=int(0.8*n)//W; i_fin=np.where(tok==_nb*W-1)[0][-1]; mr=np.maximum(ec['m'][i_fin],ec['m_long'][i_fin]); I=ec['I_tok'].astype(float)
    fin=(np.clip(I-np.median(I,axis=1,keepdims=True),0,None)*mr).sum(1)            # l'entree, la ou elle cherit a la fin du passe
nb=int(0.8*n)//W; passe=nb*W; q=max(1,round(budget*nb)); amorce=8; suite=ids[passe:]; note=np.arange(amorce,len(suite))
B=lambda x: x[:passe].reshape(nb,W).mean(1); be,bp,bf=B(elle),B(porte),B(fin)
top=lambda x,k,exclus=(): [int(b) for b in np.argsort(-x) if int(b) not in exclus][:k]
recents=list(range(nb-q,nb)); recents2=list(range(nb-2*q,nb)); reste=[b for b in range(nb) if b not in recents]
tk=AutoTokenizer.from_pretrained(M); mdl=AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32); mdl.eval(); torch.manual_seed(0)
TROU=tk(' (…) ', add_special_tokens=False)['input_ids']
def contexte(blocs):
    blocs=sorted(set(blocs)); out=[]; prec=None
    for b in blocs:
        if prec is not None and b!=prec+1: out+=TROU
        out+=ids[b*W:(b+1)*W].tolist(); prec=b
    if blocs and blocs[-1]!=nb-1: out+=TROU          # un trou avant la suite, sauf si le contexte la touche
    return out
CACHE=sortie+'.cache.json'; cache=json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def bits(blocs):
    cle=','.join(str(b) for b in sorted(set(int(b) for b in blocs)))
    if cle not in cache: cache[cle]=_bits(blocs); json.dump(cache,open(CACHE,'w'))
    return cache[cle]
def _bits(blocs):
    c=contexte(blocs); x=torch.tensor([c+suite.tolist()])
    with torch.no_grad(): lg=mdl(input_ids=x).logits[0]
    lp=torch.log_softmax(lg[len(c)+note-1].double(),-1); return float(-lp[torch.arange(len(note)),torch.tensor(suite[note])].mean()/np.log(2))
rng=np.random.default_rng(graine); res={}
res['rien']=bits([]); res['recents']=bits(recents); res['tout']=bits(list(range(nb))); res['recents2']=bits(recents2)
res['hasard']=[bits(rng.choice(nb,q,replace=False).tolist()) for _ in range(R)]
res['recents+hasard']=[bits(recents+rng.choice(reste,q,replace=False).tolist()) for _ in range(R)]
if AVANCE: print('bras independants d\'elle notes et gardes :', len(cache), 'contextes'); sys.exit(0)
res['porte']=bits(top(bp,q)); res['elle']=bits(top(be,q)); res['recents+porte']=bits(recents+top(bp,q,recents)); res['recents+elle']=bits(recents+top(be,q,recents))
res['elle_fin']=bits(top(bf,q)); res['recents+elle_fin']=bits(recents+top(bf,q,recents))
meta=dict(n=n,W=W,nb=nb,passe=passe,q=q,suite=len(suite),notes=len(note),R=R,blocs_elle=sorted(top(be,q)),blocs_porte=sorted(top(bp,q)),blocs_elle_hors_recents=sorted(top(be,q,recents)),blocs_porte_hors_recents=sorted(top(bp,q,recents)),
          communs=len(set(top(be,q))&set(top(bp,q))), blocs_elle_fin=sorted(top(bf,q)), communs_fin=len(set(top(bf,q))&set(top(bp,q))), part_tokens_ou_elle_ecrit=float((elle[:passe]>0).mean()), part_tokens_porte=float((porte[:passe]>0).mean()))
json.dump(dict(meta=meta,res=res,be=be.tolist(),bp=bp.tolist(),bf=bf.tolist()),open(sortie,'w'))
h=np.array(res['hasard']); h2=np.array(res['recents+hasard']); rang=lambda v,d: 100*float((d<v).mean())
print(f"{n} tokens ; passe {passe} tokens en {nb} blocs de {W} ; budget {q} blocs ({q*W} tokens) ; suite {len(suite)} tokens dont {len(note)} notes")
print(f"elle ecrit sur {100*meta['part_tokens_ou_elle_ecrit']:.0f} % des tokens du passe ; la porte designe sur {100*meta['part_tokens_porte']:.0f} % ; blocs communs elle / porte : {meta['communs']} sur {q}")
print(f"blocs ou elle ecrit : {meta['blocs_elle']} | de la porte : {meta['blocs_porte']} | de ce qu'elle cherit a la fin : {meta['blocs_elle_fin']} (communs avec la porte : {meta['communs_fin']} sur {q})")
print("bits par token sur la suite (plus bas = mieux)")
print(f"  rien {res['rien']:.3f} | tout le passe {res['tout']:.3f}")
print(f"  a budget egal ({q} blocs) : hasard {h.mean():.3f} (ecart-type {h.std():.3f}, de {h.min():.3f} a {h.max():.3f}) | recents {res['recents']:.3f} | porte seule {res['porte']:.3f} | elle (ce qu'elle ecrit) {res['elle']:.3f} | elle (ce qu'elle cherit a la fin) {res['elle_fin']:.3f}")
print(f"     part des tirages au hasard qui font MIEUX : que la porte {rang(res['porte'],h):.0f} %, qu'elle-ecrit {rang(res['elle'],h):.0f} %, qu'elle-cherit {rang(res['elle_fin'],h):.0f} %, que les recents {rang(res['recents'],h):.0f} %")
print(f"  avec les recents ({2*q} blocs) : recents + hasard {h2.mean():.3f} (ecart-type {h2.std():.3f}) | les {2*q} plus recents {res['recents2']:.3f} | recents + porte {res['recents+porte']:.3f} | recents + elle-ecrit {res['recents+elle']:.3f} | recents + elle-cherit {res['recents+elle_fin']:.3f}")
print(f"     part des tirages qui font MIEUX : que recents + porte {rang(res['recents+porte'],h2):.0f} %, que recents + elle-ecrit {rang(res['recents+elle'],h2):.0f} %, que recents + elle-cherit {rang(res['recents+elle_fin'],h2):.0f} %, que les {2*q} recents {rang(res['recents2'],h2):.0f} %")
