"""Premier regard, sans modele : sur une ecoute enregistree (calib/attention_sources/<nom>.npz), les blocs du passe ou elle ecrit le plus
dans sa memoire (hausses de m et de m_long) contre ceux que la porte seule designe (cherished_context hors boucle) et contre le
relief brut de l'entree. Budget 20 %, blocs de 24 tokens.
usage: premier_regard.py <nom de l'ecoute, sans extension>"""
import sys, os, json, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT+'/calib/regulation'); import reste
from scipy.stats import spearmanr
nom=sys.argv[1]; d=np.load(f'{ROOT}/calib/attention_sources/{nom}.npz'); mots=json.load(open(f'{ROOT}/calib/attention_sources/{nom}.json'))['mots']
t=d['t']; tok=d['tok']; k=int(d['k']); I=d['I_tok'].astype(float); n=len(I); dt=float(d['dt'])
dm=np.diff(d['m'],axis=0,prepend=d['m'][:1])+np.diff(d['m_long'],axis=0,prepend=d['m_long'][:1]); pos=np.maximum(dm,0).sum(1)
elle=np.array([pos[tok==i].sum() for i in range(n)])
E=reste.Ecoute(); E.repos(int(round(float(d['t_debut'])/dt))); ctx,_=E.lire(I,0,k,n*k*dt); porte=ctx.reshape(n,k,-1).sum(2).mean(1)
entree=np.clip(I-np.median(I,axis=1,keepdims=True),0,None).sum(1)          # le relief brut de l'entree, sans la persistance
W=24; passe=int(0.8*n)//W*W; nb=passe//W; B=lambda x: x[:passe].reshape(nb,W).mean(1); be,bp,br=B(elle),B(porte),B(entree); q=max(1,round(0.2*nb))
top=lambda x: set(np.argsort(-x)[:q].tolist()); se,sp,sr=top(be),top(bp),top(br)
print(f"{nom} : {n} tokens, k {k} ; passe = {passe} premiers tokens en {nb} blocs de {W} ; budget {q} blocs ({q*W} tokens, {100*q/nb:.0f} %)")
print(f"par token : elle ecrit (>0) sur {100*(elle>0).mean():.0f} % des tokens ; la porte designe sur {100*(porte>0).mean():.0f} % ; Spearman elle ~ porte {spearmanr(elle,porte)[0]:+.2f}, elle ~ relief brut {spearmanr(elle,entree)[0]:+.2f}")
print(f"par bloc : Spearman elle ~ porte {spearmanr(be,bp)[0]:+.2f}, elle ~ relief brut {spearmanr(be,br)[0]:+.2f} ; blocs communs elle/porte {len(se&sp)} sur {q} (au hasard on en attend {q*q/nb:.1f}) ; elle/relief brut {len(se&sr)} sur {q}")
print('blocs choisis par elle :', sorted(se), '| par la porte seule :', sorted(sp))
txt=lambda b: ''.join(mots[b*W:(b+1)*W]).replace('\n',' ').strip()
for b in sorted(se, key=lambda b:-be[b])[:4]: print(f"  elle, bloc {b} (tokens {b*W}-{(b+1)*W}, dans la porte : {'oui' if b in sp else 'non'}) : « {txt(b)} »")
for b in sorted(sp-se, key=lambda b:-bp[b])[:2]: print(f"  porte seule, bloc {b} : « {txt(b)} »")
