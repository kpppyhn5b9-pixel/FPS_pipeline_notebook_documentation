"""La porte seule a plusieurs tempos, jugee par la meme mesure : a chaque k (pas par token), la fonction du moteur
dynamics.cherished_context tourne seule sur l'entree de l'ecoute (calib/regulation/reste.py), on prend les q blocs du passe ou elle
designe le plus de voix, et le modele predit la suite. Temoin : a k de l'ecoute, la porte hors boucle doit redonner la porte du
moteur case pour case (il faut pour cela l'horloge du banc au flottant pres : sinon 0.02 % des cases different). Memes blocs, meme budget, meme cache que mesure.py.
usage: porte_k.py <ecoute.npz> <etats.npz avec ids> <mesure.json de mesure.py> <k> [k ...]"""
import sys, os, json, numpy as np, torch
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT+'/calib/regulation'); import reste
from transformers import AutoTokenizer, AutoModelForCausalLM
M='Qwen/Qwen2.5-0.5B'; ec=np.load(sys.argv[1],allow_pickle=True); et=np.load(sys.argv[2],allow_pickle=True); J=json.load(open(sys.argv[3])); me=J['meta']; ks=[int(x) for x in sys.argv[4:]]
ids=et['ids'].astype(int); n=len(ids); I=ec['I_tok'].astype(float); W,nb,q,passe=me['W'],me['nb'],me['q'],me['passe']; amorce=8; suite=ids[passe:]; note=np.arange(amorce,len(suite)); dt=float(ec['dt'])
tk=AutoTokenizer.from_pretrained(M); mdl=AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32); mdl.eval(); TROU=tk(' (…) ', add_special_tokens=False)['input_ids']
def contexte(blocs):
    blocs=sorted(set(blocs)); out=[]; prec=None
    for b in blocs:
        if prec is not None and b!=prec+1: out+=TROU
        out+=ids[b*W:(b+1)*W].tolist(); prec=b
    if blocs and blocs[-1]!=nb-1: out+=TROU
    return out
CACHE=sys.argv[3]+'.cache.json'; cache=json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def bits(blocs):
    cle=','.join(str(b) for b in sorted(set(int(b) for b in blocs)))
    if cle not in cache:
        c=contexte(blocs); x=torch.tensor([c+suite.tolist()])
        with torch.no_grad(): lg=mdl(input_ids=x).logits[0]
        lp=torch.log_softmax(lg[len(c)+note-1].double(),-1); cache[cle]=float(-lp[torch.arange(len(note)),torch.tensor(suite[note])].mean()/np.log(2)); json.dump(cache,open(CACHE,'w'))
    return cache[cle]
h=np.array(J['res']['hasard']); h2=np.array(J['res']['recents+hasard']); recents=list(range(nb-q,nb)); top=lambda x,k,ex=(): [int(b) for b in np.argsort(-x,kind='stable') if int(b) not in ex][:k]
print(f"reperes : rien {J['res']['rien']:.3f} | hasard {h.mean():.3f} (ecart-type {h.std():.3f}) | tout {J['res']['tout']:.3f} | recents + hasard {h2.mean():.3f} (ecart-type {h2.std():.3f})")
print("  k | tenu (tokens) | la porte designe (% du temps du passe) | voix par pas | blocs choisis | bits : porte seule (tirages qui font mieux) | recents + porte (tirages qui font mieux)")
for k in ks:
    # l'horloge du banc d'ecoute, au flottant pres : t = j*dt, token = int((t - 20)/dt) // k (un token dure parfois 11 ou 13 pas au lieu de 12)
    E=reste.Ecoute(); nsteps=int(round(20.0/dt))+n*k+k; ctx=np.zeros((nsteps,I.shape[1]),bool); ti=np.full(nsteps,-1)
    for j in range(nsteps):
        i=int((j*dt-20.0)/dt)//k; ok=(0<=i<n); ctx[j]=E.pas(I[i] if ok else np.zeros(I.shape[1])); ti[j]=i if ok else -1
    tx=ti>=0; porte=np.array([ctx[ti==i].sum(1).mean() for i in range(n)]); bp=porte[:passe].reshape(nb,W).mean(1); S=sorted(top(bp,q)); S2=recents+top(bp,q,recents); dans=tx&(ti<passe)
    tem=''
    if k==int(ec['k']):
        eng=(np.nan_to_num(ec['ctx'])>0.5); m=min(len(eng),nsteps); tem=f" · temoin : cases differentes de la porte du moteur {int((ctx[:m]!=eng[:m]).sum())} sur {ctx[:m].size} ; memes blocs : {'oui' if S==sorted(me['blocs_porte']) else 'NON'}"
    a,b=bits(S),bits(S2); print(f" {k:2d} | {50/k:4.1f} | {100*ctx[dans].any(1).mean():3.0f} | {ctx[dans].sum(1).mean():.2f} | {S} | {a:.3f} ({100*(h<a).mean():.0f} %) | {b:.3f} ({100*(h2<b).mean():.0f} %){tem}")
