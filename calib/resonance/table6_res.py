"""Les six runs du banc tenu / disperse, ranges par le rythme du lieu : rythme, accrochage au repos, activite, bien-etre, m.
usage: table6_res.py <dossier> <largeur> <graine:centre_tenu:centre_disperse> [...]"""
import sys, numpy as np
from scipy.stats import spearmanr
D=sys.argv[1]; W=float(sys.argv[2]); L='%g'%W; rows=[]
for spec in sys.argv[3:]:
    g,ct,cd=spec.split(':'); T=np.load(f'{D}/res_tem_s{g}.npz'); t=T['t']; N=T['A'].shape[1]; rest=(t>=150)&(t<200); m5=(t>=205)&(t<260); k=np.where(t<260)[0][-1]
    p=np.abs(np.exp(1j*(T['theta'][rest][:,:-1]-T['theta'][rest][:,1:])).mean(0)); x=np.arange(N-1)+0.5
    for nom,c in (('tenu',float(ct)),('disp',float(cd))):
        d=np.load(f'{D}/res_l{L}_{nom}_s{g}.npz'); zz=np.exp(-0.5*((np.arange(N)-c)/W)**2)>0.5; bb=np.exp(-0.5*((x-c)/W)**2)
        rows.append((int(g),nom,c,T['F'][rest][:,zz].mean(),(bb*p).sum()/bb.sum(),np.nanmean(d['act_rel'][m5]),np.nanmean(T['act_rel'][m5]),np.nanmean(d['w'][m5]),float(np.nanmean(d['m'][k][zz]))))
print('graine lieu centre | rythme f | accrochage repos | activite (temoin) | w | m a 260')
for r in sorted(rows,key=lambda r:r[3]): print('%5d %4s %3.0f | %.2f | %.2f | %.3f (%.3f) | %.3f | %.3f'%r)
R=np.array([[r[3],r[4],r[5],r[5]/r[6],r[7],r[8]] for r in rows])
for a,b,la,lb in ((0,2,'rythme','activite'),(0,3,'rythme','activite / temoin'),(0,5,'rythme','m'),(1,5,'accrochage','m'),(1,2,'accrochage','activite'),(4,5,'w','m')):
    print('  Spearman %s ~ %s : %+.2f'%(la,lb,spearmanr(R[:,a],R[:,b])[0]))
