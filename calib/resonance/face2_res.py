"""Le meme balayage avec la seconde face du bien-etre allumee (`attachement.seconde_face`, option du moteur, eteinte par defaut) :
w = max(calme, elan tenu), ou l'elan tenu = coherence des dix porteuses d'un eclat en cours / leur habituel, si la surprise est confirmee.
Pour chaque lieu : bras eteint (config livree) contre bras allume. Ce que les eclats disent du foyer (part du temps en eclat, duree du
plus long, part du temps ou la tenue est lue, sa valeur, verdict), le bien-etre, ce qu'elle retient. Et le temoin sans entree : la
seconde face change-t-elle quelque chose au repos ?
usage: face2_res.py <dossier> <graine> <largeur> <centre:fichier_eteint:fichier_allume[:fichier_eteint_avec_colonnes]> [...]
       (temoins res_tem_s<graine>.npz et, s'il existe, res_2f_tem_s<graine>.npz lus dans le dossier)"""
import sys, numpy as np
from scipy.stats import spearmanr
import os
D,g,W=sys.argv[1],sys.argv[2],float(sys.argv[3]); T=np.load(f'{D}/res_tem_s{g}.npz'); T2=np.load(f'{D}/res_2f_tem_s{g}.npz') if os.path.exists(f'{D}/res_2f_tem_s{g}.npz') else None; t=T['t']; N=T['A'].shape[1]; dt=float(T['dt'])
rest=(t>=150)&(t<200); pres=(t>=205)&(t<260); foy=(t>=200)&(t<260); k260=np.where(t<260)[0][-1]
CH=('theta','A','F','u','s','m','m_long','act_rel','w','fluid')
ident=lambda a,b,sel=slice(None): all(np.array_equal(np.nan_to_num(a[k][sel]),np.nan_to_num(b[k][sel])) for k in CH)
def plus_long(on):
    best=cur=0
    for v in on: cur=cur+1 if v else 0; best=max(best,cur)
    return best*dt
def eclat(d):
    e=np.nan_to_num(d['eclat_etat']); ten=np.nan_to_num(d['eclat_tenue']); enc=(e==1)|(e==2); v=e[(t>=260)&(t<300)]; ver=[int(x) for x in (4,5,6,7) if (v==x).any()]
    return dict(part=100*enc[foy].mean(), long=plus_long(enc[foy]), lu=100*(ten[foy]>0).mean(), val=float(ten[foy][ten[foy]>0].mean()) if (ten[foy]>0).any() else float('nan'), ver=ver)
NOM={4:'tenu',5:'revenu',6:'eparpille',7:'sans surprise'}
print(f"graine {g} · temoin sans entree, seconde face allumee contre eteinte : " + (f"identique au bit pres sur tout le run : {'oui' if ident(T,T2) else 'NON'} ; part du temoin allume passee en eclat (200-260) : {eclat(T2)['part']:.0f} %" if T2 is not None else "pas lance pour cette graine"))
rows=[]
for spec in sys.argv[4:]:
    p=spec.split(':'); c=float(p[0]); a=np.load(f'{D}/{p[1]}'); b=np.load(f'{D}/{p[2]}'); zz=np.exp(-0.5*((np.arange(N)-c)/W)**2)>0.5
    r=dict(c=c, f=T['F'][rest][:,zz].mean(), act0=np.nanmean(a['act_rel'][pres]), act1=np.nanmean(b['act_rel'][pres]), w0=np.nanmean(a['w'][pres]), w1=np.nanmean(b['w'][pres]),
           m0=float(np.nanmean(a['m'][k260][zz])), m1=float(np.nanmean(b['m'][k260][zz])), ml0=float(np.nanmean(a['m_long'][k260][zz])), ml1=float(np.nanmean(b['m_long'][k260][zz])),
           e1=eclat(b), avant=ident(a,b,t<200), ctx1=(np.nan_to_num(b['ctx'])>0.5)[foy].sum(1).mean())
    if len(p)>3:
        cfile=np.load(f'{D}/{p[3]}'); r['e0']=eclat(cfile); r['rejoue']=ident(a,cfile)
    rows.append(r)
rows.sort(key=lambda r:r['f'])
print("centre | rythme f | activite eteint → allume | w eteint → allume | m a 260 eteint → allume | m_long eteint → allume | bras allume : part du foyer en eclat · plus long eclat (u.t.) · part du foyer ou la tenue est lue · tenue moyenne · verdict apres | identique avant t = 200")
for r in rows:
    e=r['e1']; print(f"  {r['c']:4.0f} | {r['f']:.2f} | {r['act0']:.3f} → {r['act1']:.3f} | {r['w0']:.3f} → {r['w1']:.3f} | {r['m0']:.3f} → {r['m1']:.3f} | {r['ml0']:.3f} → {r['ml1']:.3f} | {e['part']:.0f} % · {e['long']:.1f} · {e['lu']:.0f} % · {e['val']:.2f} · {'/'.join(NOM[x] for x in e['ver']) or '—'} | {'oui' if r['avant'] else 'NON'}")
for r in rows:
    if 'e0' in r:
        e=r['e0']; print(f"  bras eteint, centre {r['c']:.0f} (rejoue avec les colonnes des eclats ; identique au premier passage : {'oui' if r['rejoue'] else 'NON'}) : en eclat {e['part']:.0f} % du foyer · plus long {e['long']:.1f} u.t. · tenue lue {e['lu']:.0f} % · valeur {e['val']:.2f} · verdict {'/'.join(NOM[x] for x in e['ver']) or '—'}")
col=lambda k: np.array([r[k] for r in rows])
if len(rows)>=3: print(f"Spearman rythme ~ m : eteint {spearmanr(col('f'),col('m0'))[0]:+.2f}, allume {spearmanr(col('f'),col('m1'))[0]:+.2f} ; etendue de m : eteint {col('m0').min():.3f} a {col('m0').max():.3f}, allume {col('m1').min():.3f} a {col('m1').max():.3f}")
