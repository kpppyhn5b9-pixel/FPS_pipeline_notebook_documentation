"""Le banc des lectures (27/12/2026) : que lit-elle de son propre corps, et cette lecture peut-elle echouer ?
Hors moteur, sur les runs deja enregistres (run_res.py : temoins, foyers calmes geste allume / eteint, foyers epuisants). Rien n'est rejoue.
Chaque lecture est calculee comme elle pourrait la tenir elle-meme : causale, sur la derniere respiration (20 u.t. = 200 pas).
  lectures du choeur entier : cloche · activite · garde (ecart-type entre voix de la coherence locale) · coherence globale · indice par blocs ·
                              paires accrochees (part des 99 paires de voisines dont le PLV de la respiration depasse 0.8) · accrochage moyen · surprise moyenne
  lectures du lieu qu'elle designe (voix designees par la porte au moins la moitie de la derniere respiration ; rien d'autre n'est suppose connu) :
                              accrochage du lieu · coherence du lieu · resserrement des rythmes · surprise du lieu · tenue facon eclats (coherence locale / habituel, plafonnee a 1)
Trois questions a chacune :
  1. REPOS   reste-t-elle tranquille ? (niveau des trois temoins ; bruit = ecart-type, dans les temoins, de moyennes de meme longueur que la fenetre lue)
  2. GESTE   bouge-t-elle quand son geste agit (geste allume moins geste eteint), et pas seulement quand l'entree monte les amplitudes (geste eteint moins temoin) ?
             en unites de bruit ; « dose » : suit-elle la quantite d'accrochage que le geste a reellement produite (Spearman sur les 12 foyers) ?
  3. ECHEC   peut-elle echouer ? calme contre epuisant ; retour apres le foyer ; plafond ; penchant selon le rythme du lieu.
Pour une lecture du lieu, le « temoin » est la meme lecture sur les memes voix, dans le run sans entree de la meme graine.
usage: lectures_res.py <dossier>"""
import sys, os, numpy as np
from scipy.stats import spearmanr
D=sys.argv[1]; N=100; W=200; LW=6.0
L=lambda f: np.load(f'{D}/{f}.npz')
def mm(x, w=W):                         # moyenne causale sur la derniere respiration, en ignorant les NaN (NaN si moins de la moitie de la respiration est lisible)
    x=np.asarray(x,float); ok=np.isfinite(x); c=np.concatenate([[0.0],np.cumsum(np.where(ok,x,0.0))]); k=np.concatenate([[0.0],np.cumsum(ok.astype(float))]); out=np.full(x.shape,np.nan)
    num=c[w:]-c[:-w]; den=k[w:]-k[:-w]
    with np.errstate(invalid='ignore', divide='ignore'): out[w-1:]=np.where(den>=w/2, num/np.maximum(den,1), np.nan)
    return out
def rloc(th):                           # coherence locale du moteur : deux voisines (n-1, n+1) ; voix 0 : (1, 99) ; voix 99 : aucune (lue 1)
    z=np.exp(1j*th); out=np.ones(th.shape); out[:,1:99]=np.abs(z[:,:98]+z[:,2:])/2; out[:,0]=np.abs(z[:,1]+z[:,99])/2; return out
def plvW(th):                           # PLV de chaque paire de voisines (n, n+1) sur la derniere respiration
    e=np.exp(1j*(th[:,1:]-th[:,:-1])); c=np.cumsum(np.vstack([np.zeros((1,99),complex),e]),axis=0); out=np.full(e.shape,np.nan); out[W-1:]=np.abs(c[W:]-c[:-W])/W; return out
def lectures(d, des=None, ref=None):
    """des : (T, N) booleens, les voix du lieu designe a chaque pas (celles du run a foyer, aussi pour son temoin). ref : le run dont on prend les habitudes de repos."""
    t=d['t']; th=d['theta']; R=rloc(th); P=plvW(th); z=np.exp(1j*th); rep=(t>=100)&(t<200); ref=d if ref is None else ref
    out=dict(cloche=d['disp']/np.nanmedian(ref['disp'][rep]), activite=d['act_rel'], garde=mm(R.std(1)), coh_globale=mm(np.abs(z.mean(1))),
             blocs=mm(np.abs(z.reshape(len(t),10,10).mean(2)).std(1)), paires=(P>0.8).mean(1), accrochage=P.mean(1), surprise=mm(np.nan_to_num(d['u']).mean(1)))
    if des is not None:
        k=des.sum(1); ok=k>=3; pd=des[:,1:]&des[:,:-1]; npd=pd.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out['lieu_accrochage']=np.where(npd>0, np.where(pd,np.nan_to_num(P),0).sum(1)/np.maximum(npd,1), np.nan)
            out['lieu_coherence']=mm(np.where(ok, np.abs(np.where(des,z,0).sum(1))/np.maximum(k,1), np.nan))
            out['lieu_surprise']=mm(np.where(ok, np.where(des,np.nan_to_num(d['u']),0).sum(1)/np.maximum(k,1), np.nan))
            fr=ref['F'][rep].mean(0); F=d['F'].astype(float); m1=np.where(des,F,0).sum(1)/np.maximum(k,1); sd=np.sqrt(np.where(des,(F-m1[:,None])**2,0).sum(1)/np.maximum(k,1))
            mr=np.where(des,fr,0).sum(1)/np.maximum(k,1); sr=np.sqrt(np.where(des,(fr[None,:]-mr[:,None])**2,0).sum(1)/np.maximum(k,1))
            out['lieu_rythmes']=mm(np.where(ok, sd/np.maximum(sr,1e-9), np.nan))
            Rr=rloc(ref['theta']); rc=np.where(des,R,0).sum(1)/np.maximum(k,1); hab=np.array([np.median(Rr[rep][:,des[i]].mean(1)) if ok[i] else np.nan for i in range(0,len(t),50)]); hab=np.repeat(hab,50)[:len(t)]
            out['lieu_tenue_eclats']=mm(np.where(ok, np.clip(rc/hab,0,1), np.nan))
    return out
NOMS=['cloche','activite','garde','coh_globale','blocs','paires','accrochage','surprise','lieu_accrochage','lieu_coherence','lieu_rythmes','lieu_surprise','lieu_tenue_eclats']
def designees(d):                       # designee au moins la moitie de la derniere respiration
    c=(np.nan_to_num(d['ctx'])>0.5).astype(float); k=np.vstack([np.zeros((1,N)),np.cumsum(c,axis=0)]); out=np.zeros(c.shape,bool); out[W-1:]=(k[W:]-k[:-W])/W>=0.5; return out
def fen(x,t,a,b):
    with np.errstate(invalid='ignore'): return float(np.nanmean(x[(t>=a)&(t<b)])) if np.isfinite(x[(t>=a)&(t<b)]).any() else float('nan')
A0,A1=222.0,260.0; B0,B1=300.0,340.0; LONG=A1-A0
CALMES=[(12345,c,f) for c,f in ((14,'res_bal_c14'),(26,'res_bal_c26'),(38,'res_bal_c38'),(44,'res_bal_c44'),(50,'res_bal_c50'),(61,'res_l6_tenu'),(72,'res_bal_c72'),(83,'res_l6_disp'))]+[(7,14,'res_l6_tenu'),(7,32,'res_l6_disp'),(777,80,'res_l6_tenu'),(777,58,'res_l6_disp')]
TEM={g:L(f'res_tem_s{g}') for g in (12345,7,777)}
def plv_lieu(d,c):
    t=d['t']; f=(t>=205)&(t<260); zz=np.exp(-0.5*((np.arange(N)-c)/LW)**2)>0.5; pz=zz[1:]&zz[:-1]; return 100*np.mean(np.abs(np.exp(1j*(d['theta'][f][:,1:]-d['theta'][f][:,:-1])).mean(0))[pz]>0.8)
rows={n:dict(tem=[],off=[],on=[],apres=[],bruit=[]) for n in NOMS}; dose=[]; rythme=[]
for g,c,f in CALMES:
    on=L(f'{f}_s{g}'); off=L(f'res_g0_c{c}_s{g}'); T=TEM[g]; t=on['t']; des=designees(on); fixe=np.tile((np.nan_to_num(on['ctx'])[(t>=205)&(t<260)]>0.5).mean(0)>=0.5,(len(t),1))
    lo=lectures(on,des,T); lf=lectures(off,des,T); lt=lectures(T,des,T); lb=lectures(T,fixe,T)       # lb : le temoin avec le lieu fige, pour le bruit des lectures du lieu
    for n in NOMS:
        rows[n]['on'].append(fen(lo[n],t,A0,A1)); rows[n]['off'].append(fen(lf[n],t,A0,A1)); rows[n]['tem'].append(fen(lt[n],t,A0,A1)); rows[n]['apres'].append(fen(lo[n],t,B0,B1)-fen(lb[n],t,B0,B1) if n.startswith('lieu') else fen(lo[n],t,B0,B1)-fen(lt[n],t,B0,B1))
        rows[n]['bruit'].append(np.nanstd([fen(lb[n],t,a,a+LONG) for a in np.arange(120.0,340.0-LONG+0.1,LONG)]))
    dose.append(plv_lieu(on,c)-plv_lieu(off,c)); rythme.append(T['F'][(t>=150)&(t<200)][:,np.exp(-0.5*((np.arange(N)-c)/LW)**2)>0.5].mean())
EP={n:[] for n in NOMS}; EPOFF={n:[] for n in NOMS}
for g in (12345,7,777):
    on=L(f'res_ep_c50_s{g}'); off=L(f'res_g0_ep_c50_s{g}'); T=TEM[g]; t=on['t']; des=designees(on); lo=lectures(on,des,T); lf=lectures(off,des,T); lt=lectures(T,des,T)
    for n in NOMS: EP[n].append((fen(lo[n],t,A0,A1), fen(lt[n],t,A0,A1))); EPOFF[n].append(fen(lf[n],t,A0,A1))
dose=np.array(dose); rythme=np.array(rythme)
print(f"LE BANC DES LECTURES · 12 foyers calmes (8 lieux graine 12345, 2 graine 7, 2 graine 777), chacun geste allume / geste eteint / temoin sans entree ; 3 foyers epuisants (centre 50)")
print(f"fenetre lue : {A0:g}-{A1:g} (chaque lecture regarde la derniere respiration, donc tout entiere dans le foyer) · apres : {B0:g}-{B1:g} · bruit : ecart-type, dans le temoin, de moyennes de {LONG:g} u.t.")
print(f"ce que le geste a reellement accroche dans chaque lieu (points de % de paires, sur tout le foyer) : {' '.join(f'{x:+.0f}' for x in dose)}\n")
print("lecture            | repos (niveau du temoin) | bruit  | ENTREE SEULE (eteint - temoin) / bruit | GESTE (allume - eteint) / bruit        | dose  | apres / bruit | penchant | calme → epuisant (allume, / temoin)")
res={}
for n in NOMS:
    r={k:np.array(v,float) for k,v in rows[n].items()}; b=np.nanmedian(r['bruit']); ze=(r['off']-r['tem'])/b; zg=(r['on']-r['off'])/b; za=r['apres']/b
    ok=np.isfinite(zg)&np.isfinite(dose); ds=spearmanr(dose[ok],(r['on']-r['off'])[ok])[0]; pen=spearmanr(rythme[:8],(r['on']-r['tem'])[:8])[0]
    with np.errstate(invalid='ignore'): cal=np.nanmedian(r['on']/r['tem']); ep=np.array([a/b_ for a,b_ in EP[n]])
    if n.startswith('lieu'): za=np.full(len(za),np.nan)                                      # apres le foyer elle ne designe plus : pas de lieu a lire
    ep=np.asarray(ep); res[n]=dict(b=b,ze=ze,zg=zg,ds=ds,za=za,pen=pen,cal=r['on']/r['tem'],ep=ep,tem=r['tem'],on=r['on'],off=r['off'])
    print(f"{n:18s} | {np.nanmedian(r['tem']):.3f} ({np.nanmin(r['tem']):.3f}–{np.nanmax(r['tem']):.3f})     | {b:.4f} | {np.nanmedian(ze):+6.1f} ({np.nanmin(ze):+.1f} a {np.nanmax(ze):+.1f}), {int((np.abs(ze)>2).sum()):2d}/12 > 2 | {np.nanmedian(zg):+6.1f} ({np.nanmin(zg):+.1f} a {np.nanmax(zg):+.1f}), {int((zg>2).sum()):2d}/12 > 2, {int((zg<-2).sum())} < -2 | {ds:+.2f} | {(format(np.nanmedian(za),'+5.1f') if np.isfinite(za).any() else '  s.o.')}         | {pen:+.2f}    | x{cal:.2f} ({np.nanmin(r['on']/r['tem']):.2f}–{np.nanmax(r['on']/r['tem']):.2f}) → x{ep.mean():.2f} ({ep.min():.2f}–{ep.max():.2f})")
print("\nrapport au temoin (memes voix, sans entree), les 12 foyers calmes puis les 3 epuisants : mediane (min–max)")
for n in NOMS:
    r=res[n]; eo=np.array(EPOFF[n])/np.array([b for a,b in EP[n]]); print(f"  {n:18s} calme, geste eteint x{np.nanmedian(r['off']/r['tem']):.2f} ({np.nanmin(r['off']/r['tem']):.2f}–{np.nanmax(r['off']/r['tem']):.2f}) · geste allume x{np.nanmedian(r['cal']):.2f} ({np.nanmin(r['cal']):.2f}–{np.nanmax(r['cal']):.2f}) || epuisant, geste eteint x{np.nanmedian(eo):.2f} ({eo.min():.2f}–{eo.max():.2f}) · geste allume x{np.nanmedian(r['ep']):.2f} ({r['ep'].min():.2f}–{r['ep'].max():.2f})")
print("\nle foyer epuisant, geste eteint → geste allume (valeur lue, trois graines) :")
for n in NOMS: print(f"  {n:18s} "+" · ".join(f"{a:.3f} → {b[0]:.3f}" for a,b in zip(EPOFF[n],EP[n])))
print("\nvaleurs lues foyer par foyer (temoin / geste eteint / geste allume), pour les lectures du lieu et les paires :")
for n in ('paires','accrochage','lieu_accrochage','lieu_coherence','lieu_rythmes','lieu_surprise','lieu_tenue_eclats','cloche'):
    print(f"  {n:18s} "+" · ".join(f"{a:.2f}/{b:.2f}/{c:.2f}" for a,b,c in zip(res[n]['tem'],res[n]['off'],res[n]['on'])))

# --- la tenue du lieu depend-elle de ce qu'elle cherit ? Les memes foyers, geste allume, seconde face eteinte puis allumee (allumee, elle cherit aussi l'epuisant)
def cas(nom, g):
    if not os.path.exists(f'{D}/{nom}.npz'): return None
    d=L(nom); T=TEM[g]; t=d['t']; des=designees(d); lo=lectures(d,des,T); lt=lectures(T,des,T); f=(t>=A0)&(t<A1); c=np.nan_to_num(d['ctx'])>0.5
    sm=float(np.where(c[f],np.nan_to_num(d['s'])[f],0).sum()/max(c[f].sum(),1)); k=int(np.argmin(np.abs(t-260.0))); zz=des[(t>=A0)&(t<A1)].mean(0)>=0.5
    return dict(n=c[f].sum(1).mean(), s=sm, m=float(np.nanmean(d['m'][k][zz])) if zz.any() else float('nan'), w=fen(d['w'],t,A0,A1), coh=fen(lo['lieu_coherence'],t,A0,A1)/fen(lt['lieu_coherence'],t,A0,A1),
                acc=fen(lo['lieu_accrochage'],t,A0,A1)/fen(lt['lieu_accrochage'],t,A0,A1), ry=fen(lo['lieu_rythmes'],t,A0,A1)/fen(lt['lieu_rythmes'],t,A0,A1))
print("\nLA TENUE DU LIEU DEPEND-ELLE DE CE QU'ELLE CHERIT ? geste allume, seconde face eteinte → allumee (voix designees par pas · bien-etre w · ce qu'elle cherit a 260 · saillance s des voix designees · coherence du lieu / temoin · accrochage / temoin · rythmes / temoin)")
for lab,a,b,g in [(f"epuisant, centre 50, graine {g:5d}", f'res_ep_c50_s{g}', f'res_2f_ep_c50_s{g}', g) for g in (12345,7,777)]+[(f"calme, centre {c:2d}, graine 12345", f'{f}_s12345', f'res_2f_c{c}_s12345', 12345) for c,f in ((14,'res_bal_c14'),(26,'res_bal_c26'),(38,'res_bal_c38'),(44,'res_bal_c44'),(50,'res_bal_c50'),(61,'res_l6_tenu'),(72,'res_bal_c72'),(83,'res_l6_disp'))]:
    x=cas(a,g); y=cas(b,g)
    if x is None or y is None: continue
    print(f"  {lab} | voix {x['n']:.1f} → {y['n']:.1f} | w {x['w']:.2f} → {y['w']:.2f} | m {x['m']:.2f} → {y['m']:.2f} | s {x['s']:.2f} → {y['s']:.2f} | coherence x{x['coh']:.2f} → x{y['coh']:.2f} | accrochage x{x['acc']:.2f} → x{y['acc']:.2f} | rythmes x{x['ry']:.2f} → x{y['ry']:.2f}")
