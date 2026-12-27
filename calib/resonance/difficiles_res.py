"""D'autres foyers difficiles (27/12/2026) : le signal « ce que je tiens se laisse-t-il tenir » (le resserrement des rythmes, lu par le moteur :
`attention.lectures`) tient-il ailleurs que sur le foyer calme et le foyer epuisant des sections 9 et 10 ?
Foyers : bruit a plusieurs doses · fort mais stable (GAIN) · mobile (VITESSE) · clignotant (PERIODE) · sautant entre deux lieux · epuisant a d'autres lieux · large.
Attentes ecrites AVANT de lire (message a Andrea, 27/12 21:28) : le foyer fort mais stable doit RASSEMBLER malgre son cout ; sinon le signal ne fait que
suivre le cout. Les foyers bruites, rapides, clignotants ou sautants doivent ecarter plus que le foyer calme.
usage: difficiles_res.py <dossier des nouveaux runs> <dossier des runs enregistres (temoins, jumeaux)>"""
import sys, os, numpy as np
from scipy.stats import spearmanr
D,R=sys.argv[1],sys.argv[2]; A0,A1=222.0,260.0; N=100; W=200
eq=lambda x,y: np.array_equal(x,y,equal_nan=True) if (x.dtype.kind in 'fc' and y.dtype.kind in 'fc') else np.array_equal(x,y)
HORS=('lectures','lect_n','lect_ilots','lect_coherence','lect_accord','lect_resserrement','lect_rythmes','cout_geste','gain','largeur','bruit','vitesse','periode','ecart')
def mm(x, w=W):
    x=np.asarray(x,float); ok=np.isfinite(x); c=np.concatenate([[0.0],np.cumsum(np.where(ok,x,0.0))]); k=np.concatenate([[0.0],np.cumsum(ok.astype(float))]); out=np.full(x.shape,np.nan)
    with np.errstate(invalid='ignore', divide='ignore'): out[w-1:]=np.where((k[w:]-k[:-w])>=w/2, (c[w:]-c[:-w])/np.maximum(k[w:]-k[:-w],1), np.nan)
    return out
def designees(d):
    c=(np.nan_to_num(d['ctx'])>0.5).astype(float); k=np.vstack([np.zeros((1,N)),np.cumsum(c,axis=0)]); out=np.zeros(c.shape,bool); out[W-1:]=(k[W:]-k[:-W])/W>=0.5; return out
def coh_lieu(d, des):                       # coherence du lieu entier (les voix designees au moins la moitie de la derniere respiration), comme au banc des lectures
    z=np.exp(1j*d['theta']); k=des.sum(1)
    with np.errstate(invalid='ignore'): return mm(np.where(k>=3, np.abs(np.where(des,z,0).sum(1))/np.maximum(k,1), np.nan))
print("0. LE BANC N'A PAS BOUGE : les deux foyers de controle, rejoues avec le banc modifie, contre leurs jumeaux enregistres (au bit pres)")
for nom,jum in (('ctl_calme_c50','res_bal_c50_s12345'),('ctl_ep_c50','res_ep_c50_s12345')):
    if os.path.exists(f'{D}/res_{nom}.npz'):
        a=np.load(f'{D}/res_{nom}.npz'); b=np.load(f'{R}/{jum}.npz'); com=[k for k in a.files if k in b.files and k not in HORS]; dif=[k for k in com if not eq(np.asarray(a[k]),np.asarray(b[k]))]
        print(f"   {nom} contre {jum} : {len(com)} champs communs, differents : {len(dif)} {dif[:4]}")
ORDRE=[('ctl_calme_c50','calme (controle)'),('large15','calme, large (15)'),('fort10','FORT stable, gain 1'),('fort20','FORT stable, gain 2'),('fort20_s7','FORT stable, gain 2, graine 7'),('fort20_s777','FORT stable, gain 2, graine 777'),
       ('bruit025','bruit 0.25'),('bruit05','bruit 0.5'),('bruit05_s7','bruit 0.5, graine 7'),('bruit10','bruit 1.0'),('ctl_ep_c50','bruit 1.5 = epuisant (controle)'),('ep_c14','epuisant, lieu lent (14)'),('ep_c83','epuisant, lieu rapide (83)'),
       ('mobile01','mobile lent (0.1 voix/u.t.)'),('mobile05','mobile rapide (0.5)'),('mobile05_s7','mobile rapide, graine 7'),('clig10','clignote lent (5 / 5)'),('clig2','clignote vite (1 / 1)'),('clig2_s7','clignote vite, graine 7'),('saute','saute entre deux lieux (5 / 5)')]
rows=[]
for nom,lab in ORDRE:
    if not os.path.exists(f'{D}/res_{nom}.npz'): continue
    a=np.load(f'{D}/res_{nom}.npz'); g=int(a['seed']); T=np.load(f'{R}/res_tem_s{g}.npz'); t=a['t']; f=(t>=A0)&(t<A1); k=int(np.argmin(np.abs(t-260.0))); c=np.nan_to_num(a['ctx'])>0.5; ever=c[f].any(0); des=designees(a)
    r=a['lect_resserrement'][f]; ok=np.isfinite(r); cl=coh_lieu(a,des)[f]; ct=coh_lieu(T,des)[f]
    with np.errstate(invalid='ignore'):
        rows.append(dict(nom=nom, lab=lab, act=float(np.nanmean(a['act_rel'][f])), w=float(np.nanmean(a['w'][f])), m=float(np.nanmax(a['m'][k])), duty=100*float(c[f][:,ever].mean()) if ever.any() else float('nan'),
                         voix=float(np.nanmean(a['lect_n'][f])), ilots=float(np.nanmean(a['lect_ilots'][f])), accord=float(np.nanmean(a['lect_accord'][f])) if np.isfinite(a['lect_accord'][f]).any() else float('nan'),
                         res=float(np.nanmedian(r)) if ok.any() else float('nan'), ecarte=100*float(np.mean(r[ok]>1.0)) if ok.any() else float('nan'), lis=100*float(ok.mean()),
                         lieu=float(np.nanmean(cl)/np.nanmean(ct)) if np.isfinite(cl).any() else float('nan'), cloche=float(np.nanmean(a['disp'][f])/np.nanmedian(T['disp'][(t>=100)&(t<200)]))))
print(f"\n1. CE QUE LE MOTEUR LIT, foyer par foyer · fenetre {A0:g}-{A1:g} · « ecarte » : part du temps lisible ou le geste ecarte les rythmes (resserrement > 1)")
print("   foyer                              | activite (cout) | w    | m max a 260 | assiduite de la designation | ilots | accord | resserrement (mediane) | ECARTE | lisible | coherence du lieu entier / temoin | cloche")
for r in rows: print(f"   {r['lab']:34s} | {r['act']:.2f}            | {r['w']:.2f} | {r['m']:.2f}        | {r['duty']:3.0f} %                       | {r['ilots']:.1f}   | {r['accord']:+.2f}  | {r['res']:.2f}                   | {r['ecarte']:3.0f} %  | {r['lis']:3.0f} %   | x{r['lieu']:.2f}                             | x{r['cloche']:.2f}")
B={r['nom']:r for r in rows}
print("\n2. LES ATTENTES, ecrites avant de lire")
fo=[B[n] for n in ('fort10','fort20','fort20_s7','fort20_s777') if n in B]
if fo and 'ctl_calme_c50' in B: print(f"   FORT MAIS STABLE : cout {', '.join(format(r['act'],'.2f') for r in fo)} (calme : {B['ctl_calme_c50']['act']:.2f} ; epuisant : {B['ctl_ep_c50']['act']:.2f}) · le geste ecarte {', '.join(format(r['ecarte'],'.0f')+' %' for r in fo)} du temps (calme : {B['ctl_calme_c50']['ecarte']:.0f} % ; epuisant : {B['ctl_ep_c50']['ecarte']:.0f} %) → {'RASSEMBLE malgre le cout : attente tenue' if max(r['ecarte'] for r in fo)<50 else 'ECARTE : attente NON tenue, le signal suit le cout'}")
br=[B[n] for n in ('ctl_calme_c50','bruit025','bruit05','bruit10','ctl_ep_c50') if n in B]
if len(br)>=4: print(f"   DOSE DE BRUIT (0 · 0.25 · 0.5 · 1.0 · 1.5) : ecarte {' · '.join(format(r['ecarte'],'.0f')+' %' for r in br)} · cout {' · '.join(format(r['act'],'.2f') for r in br)} · assiduite {' · '.join(format(r['duty'],'.0f')+' %' for r in br)}")
au=[B[n] for n in ('mobile01','mobile05','mobile05_s7','clig10','clig2','clig2_s7','saute','ep_c14','ep_c83') if n in B]
if au: print("   LES AUTRES : "+" · ".join(f"{r['lab'].split(',')[0].split(' (')[0]} {r['ecarte']:.0f} %" for r in au))
if len(rows)>=8:
    x=lambda k: np.array([r[k] for r in rows],float)
    def sp(a_,b_):
        ok=np.isfinite(x(a_))&np.isfinite(x(b_)); return f"{spearmanr(x(a_)[ok],x(b_)[ok])[0]:+.2f} ({int(ok.sum())})"
    print(f"\n3. A QUOI LE SIGNAL TIENT, sur les foyers lus (Spearman avec la part du temps ou le geste ecarte ; entre parentheses le nombre de foyers) : cout (activite) {sp('act','ecarte')} · assiduite de la designation {sp('duty','ecarte')} · nombre d'ilots {sp('ilots','ecarte')} · ce qu'elle cherit {sp('m','ecarte')}")
    print(f"   le cout tient-il a l'assiduite ? {sp('act','duty')} · et ce qu'elle cherit suit-il le cout ? {sp('act','m')}")
