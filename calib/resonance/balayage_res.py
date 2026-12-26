"""Le meme foyer pose a plusieurs endroits d'une meme graine, du plus lent au plus rapide : ce qu'elle en retient suit-il le rythme
des voix du lieu, ou leur accrochage au repos ? Et d'ou vient l'activite en plus : des amplitudes ou des rythmes, du lieu ou du reste ?
L'effort du moteur (metrics.compute_effort) = somme |dA| / moyenne(A) + somme |df| / moyenne(f) (+ gamma), par unite de temps : il est
recompose ici hors ligne et separe en quatre parts (amplitudes du lieu, amplitudes du reste, rythmes du lieu, rythmes du reste).
Deux lectures en plus : « par periode propre » (chaque |dA_n| divise par f_n : le changement par tour de la voix, pas par pas), et
« chaque voix relative a elle-meme » (|dA_n| moyen pendant le foyer / |dA_n| moyen de la meme voix dans le temoin, moyenne sur les voix du lieu, puis sur toutes).
usage: balayage_res.py <dossier> <graine> <largeur> <fichier:centre> [...]     (le temoin res_tem_s<graine>.npz est lu dans le dossier)"""
import sys, numpy as np
from scipy.stats import spearmanr
D,g,W=sys.argv[1],sys.argv[2],float(sys.argv[3]); T=np.load(f'{D}/res_tem_s{g}.npz'); t=T['t']; N=T['A'].shape[1]; dt=float(T['dt'])
rest=(t>=150)&(t<200); pres=(t>=205)&(t<260); k260=np.where(t<260)[0][-1]
p=np.abs(np.exp(1j*(T['theta'][rest][:,:-1]-T['theta'][rest][:,1:])).mean(0)); x=np.arange(N-1)+0.5
def parts(d, zz):
    # memes denominateurs que metrics.compute_effort : eps = max(0.001, 0.01 x la plus grande des references) ; l'amplitude moyenne (~0.025) est SOUS eps (~0.035),
    # donc la part d'amplitude est divisee par 1 % du rythme moyen, pas par l'amplitude moyenne. La part de gamma (petite, ~constante) n'est pas recomposee.
    A=d['A'].astype(float); F=d['F'].astype(float); dA=np.abs(np.diff(A,axis=0)); dF=np.abs(np.diff(F,axis=0)); mA=A[1:].mean(1); mF=F[1:].mean(1); m=pres[1:]
    eps=np.maximum(0.001,0.01*np.maximum(np.maximum(mA,mF),np.nan_to_num(d['gamma'][1:]))); denA=np.maximum(mA,eps); denF=np.maximum(mF,eps)
    q=lambda X,den,sel: float((X[m][:,sel].sum(1)/den[m]).mean()/dt)
    return np.array([q(dA,denA,zz),q(dA,denA,~zz),q(dF,denF,zz),q(dF,denF,~zz)]), float(((dA/np.maximum(F[1:],1e-9))[m].sum(1)/denA[m]).mean()/dt)
rows=[]
for spec in sys.argv[4:]:
    f,c=spec.split(':'); c=float(c); d=np.load(f'{D}/{f}'); b=np.exp(-0.5*((np.arange(N)-c)/W)**2); zz=b>0.5; bb=np.exp(-0.5*((x-c)/W)**2)
    P,per=parts(d,zz); PT,perT=parts(T,zz); m1=pres[1:]; rn=np.abs(np.diff(d['A'].astype(float),axis=0))[m1].mean(0)/np.maximum(np.abs(np.diff(T['A'].astype(float),axis=0))[m1].mean(0),1e-15); eff=np.nanmean(d['effort'][pres]); effT=np.nanmean(T['effort'][pres])
    rows.append(dict(c=c, f=T['F'][rest][:,zz].mean(), acc=(bb*p).sum()/bb.sum(), act=np.nanmean(d['act_rel'][pres]), actT=np.nanmean(T['act_rel'][pres]), w=np.nanmean(d['w'][pres]),
        m=float(np.nanmean(d['m'][k260][zz])), ml=float(np.nanmean(d['m_long'][k260][zz])), A=d['A'][pres][:,zz].mean()/T['A'][pres][:,zz].mean(), dP=P-PT, PT=PT, eff=eff, effT=effT, rec=P.sum()/eff, per=per/perT, partT=PT[0]/PT.sum(), pl=float(rn[zz].mean()), pt=float(rn.mean()), ph=float(rn[~zz].mean()),
        ctx=(np.nan_to_num(d['ctx'])>0.5)[(t>=200)&(t<260)].sum(1).mean()))
rows.sort(key=lambda r:r['f'])
def controle(d):   # l'effort recompose (amplitudes + rythmes, denominateurs du moteur, plafond 100 par pas) contre la colonne effort(t) du moteur, pas a pas
    A=d['A'].astype(float); F=d['F'].astype(float); dA=np.abs(np.diff(A,axis=0)).sum(1); dF=np.abs(np.diff(F,axis=0)).sum(1); mA=A[1:].mean(1); mF=F[1:].mean(1); m=pres[1:]
    eps=np.maximum(0.001,0.01*np.maximum(np.maximum(mA,mF),np.nan_to_num(d['gamma'][1:]))); eA=dA/np.maximum(mA,eps); eF=dF/np.maximum(mF,eps); rec=np.minimum(eA+eF,100.0)/dt; eff=d['effort'][1:]
    return np.corrcoef(eff[m],rec[m])[0,1], (eA[m]/(eA+eF)[m]).mean(), mA[m].mean(), eps[m].mean(), np.nanmean(eff[m])-rec[m].mean()
cc,pa,ma,ep,reste=controle(T)
print(f"controle sur le temoin (205-260) : effort recompose contre effort du moteur, pas a pas, corr {cc:.3f} (le reste, {reste:.0f} par u.t., est la part de gamma) ; part des amplitudes dans l'effort {100*pa:.0f} % ; amplitude moyenne {ma:.4f} < plancher eps {ep:.4f} : l'effort d'amplitude est divise par eps (1 % du rythme moyen), pas par l'amplitude moyenne")
print(f"graine {g} · largeur {W:g} · temoin : activite {rows[0]['actT']:.3f}, effort {rows[0]['effT']:.3f}")
print("centre | rythme f | accrochage repos | voix designees | amplitude x temoin | activite | w | m a 260 | m_long | part de l'effort que le lieu porte deja sans entree | effort en plus : amplitudes lieu · amplitudes reste · rythmes lieu · rythmes reste | recompose/moteur | activite par periode propre x temoin | chaque voix relative a elle-meme : lieu · reste · toutes")
for r in rows:
    print(f"  {r['c']:4.0f} | {r['f']:.2f} | {r['acc']:.2f} | {r['ctx']:.1f} | {r['A']:.2f} | {r['act']:.3f} | {r['w']:.3f} | {r['m']:.3f} | {r['ml']:.3f} | {100*r['partT']:.0f} % | {r['dP'][0]:+.1f} · {r['dP'][1]:+.1f} · {r['dP'][2]:+.2f} · {r['dP'][3]:+.2f} | {r['rec']:.2f} | {r['per']:.3f} | {r['pl']:.2f} · {r['ph']:.2f} · {r['pt']:.2f}")
col=lambda k: np.array([r[k] for r in rows])
print("Spearman sur ces lieux :", " · ".join(f"{la} ~ {lb} {spearmanr(col(a),col(b))[0]:+.2f}" for a,b,la,lb in (('f','act','rythme','activite'),('f','m','rythme','m'),('acc','act','accrochage','activite'),('acc','m','accrochage','m'),('w','m','w','m'),('f','per','rythme','activite par periode propre'),('f','pl','rythme','remuement propre du lieu'),('f','pt','rythme','remuement propre de toutes'))))
res=np.polyfit(col('f'),col('m'),1); reste=col('m')-np.polyval(res,col('f'))
print(f"une fois le rythme retire (droite m = {res[0]:+.3f}·f {res[1]:+.3f}) : Spearman accrochage ~ reste de m {spearmanr(col('acc'),reste)[0]:+.2f} ; etendue de m {col('m').min():.3f} a {col('m').max():.3f} ; etendue de l'activite par periode propre {col('per').min():.3f} a {col('per').max():.3f} contre {(col('act')/col('actT')).min():.3f} a {(col('act')/col('actT')).max():.3f} pour celle du moteur")
