"""Le filtre effort du moteur et la forme en rapport de sommes : lequel designe le mieux OU regarder ?
Hors boucle, sur les bancs run_sS.py. Pour chaque fenetre de 5 u.t., les deux deficits par voix passent par le meme
gabarit du moteur (dynamics._echelle_attention) ; on lit :
  - la separation zone troublee / reste du choeur (AUC : 0.5 = hasard, 1 = parfaite), zone = voix 43 a 57 ;
  - le poids moyen dans la zone et ailleurs ;
  - au repos : l'etalement des poids (ecart-type) et leur tenue d'une fenetre a la suivante (correlation).
usage: an_sS3.py [graines...]"""
import os, sys, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import dynamics
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); seeds=[int(s) for s in sys.argv[1:]] or [12345,7,777]
W=50; zone=np.zeros(100,bool); zone[43:58]=True
def auc(x, z):
    r=np.argsort(np.argsort(x))+1.0; n1=z.sum(); n0=(~z).sum(); return (r[z].sum()-n1*(n1+1)/2)/(n1*n0)
def lire(cond, s):
    d=np.load(D+f'/sS_{cond}_s{s}.npz',allow_pickle=True); t=d['t']; A=d['A'].astype(float); O=d['O'].astype(float); F=d['F'].astype(float); R={}
    for nom,(a,b) in (('repos',(150,200)),('pendant',(205,260))):
        rows=[]; prev=None
        for i in np.where((t>=a+W*0.1)&(t<b))[0][::W]:              # fenetres disjointes
            Aw,Ow,Fw=A[i-W:i],O[i-W:i],F[i-W:i]
            df=dynamics.compute_perception_deficit('effort',Ow,Aw,Fw,0.1)
            dr=np.abs(np.diff(Aw,axis=0)).sum(0)/np.abs(Aw[1:]).sum(0)+np.abs(np.diff(Fw,axis=0)).sum(0)/np.abs(Fw[1:]).sum(0)
            wf,wr=dynamics._echelle_attention(df),dynamics._echelle_attention(dr)
            c=(np.corrcoef(wf,prev[0])[0,1],np.corrcoef(wr,prev[1])[0,1]) if prev is not None else (np.nan,np.nan); prev=(wf,wr)
            rows.append((auc(df,zone),auc(dr,zone),wf[zone].mean(),wf[~zone].mean(),wr[zone].mean(),wr[~zone].mean(),wf.std(),wr.std(),c[0],c[1],np.corrcoef(wf,wr)[0,1]))
        R[nom]=np.nanmean(np.array(rows),0)
    return R
f3=lambda L,fm='%.2f': ' / '.join(fm%x for x in L)
print(f"graines : {' / '.join(map(str,seeds))}. Filtre du moteur (moyenne des |dA|/A pas a pas)  contre  rapport de sommes, meme gabarit.")
for cond in ('epuisant','calme','trouble','repos'):
    L=[lire(cond,s) for s in seeds]; P=[x['pendant'] for x in L]; R=[x['repos'] for x in L]
    print(f"\n=== {cond} (205-260) ===")
    print(f"  separation zone / reste (AUC)      : filtre {f3([p[0] for p in P])} | rapport de sommes {f3([p[1] for p in P])}")
    print(f"  poids dans la zone / ailleurs      : filtre {f3([p[2] for p in P])} / {f3([p[3] for p in P])} | rapport de sommes {f3([p[4] for p in P])} / {f3([p[5] for p in P])}")
    print(f"  etalement des poids (ecart-type)   : filtre {f3([p[6] for p in P])} | rapport de sommes {f3([p[7] for p in P])}")
    print(f"  tenue d'une fenetre a la suivante  : filtre {f3([p[8] for p in P],'%+.2f')} | rapport de sommes {f3([p[9] for p in P],'%+.2f')}")
    print(f"  accord entre les deux jeux de poids: {f3([p[10] for p in P],'%+.2f')}")
    if cond=='repos':
        print(f"  (meme lecture sur 150-200 : etalement filtre {f3([p[6] for p in R])} | sommes {f3([p[7] for p in R])} ; tenue filtre {f3([p[8] for p in R],'%+.2f')} | sommes {f3([p[9] for p in R],'%+.2f')})")
