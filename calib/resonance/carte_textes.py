"""La carte (27-28/12/2026) : la scene lente (tau) x le tempo (k) x le pont, sur deux textes (A_base, D_autre). Ecoutes faites avec `ecoute_lect.py`.
Deux lectures par case, definies AVANT de lancer :
  TIENT-ELLE ?    la part du temps ou son geste ecarte les rythmes (observation `attention.lectures`) : basse = elle tient
  CHOISIT-ELLE ?  (a) combien de voix elle garde a la fin du texte (m > 0.5 ; et le nombre effectif (somme m)^2 / somme m^2)
                  (b) ce qu'elle garde change-t-il d'un texte a l'autre : les voix gardees pour A et pour D, leur recouvrement compare au hasard
Pari ecrit avant (message a Andrea, 23:57) : un compromis ; nulle part elle ne tient bien ET ne garde peu.
usage: carte_textes.py <dossier des ecoutes>"""
import sys, os, numpy as np
D=sys.argv[1]; L=lambda n: np.load(f'{D}/{n}.npz', allow_pickle=True) if os.path.exists(f'{D}/{n}.npz') else None
def nom(txt, tau, k, v=False):
    n=txt+(f'_sc{tau}' if tau else '')+('v6' if v else '_v6' if (v and not tau) else '')
    if v and not tau: n=txt+'_v6'
    return n+(f'_k{k}' if k!=12 else '')
def lire(n):
    d=L(n)
    if d is None or 'lect_resserrement' not in d.files: return None
    te=d['passe']==1; idx=np.nonzero(te)[0]; m=d['m'][idx[-1]].astype(float); r=d['lect_resserrement'][te]; ok=np.isfinite(r); c=np.nan_to_num(d['ctx'][te])>0.5
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(ecarte=100*float(np.mean(r[ok]>1.0)) if ok.any() else float('nan'), garde=int((m>0.5).sum()), garde01=int((m>0.1).sum()), eff=float(m.sum()**2/max((m**2).sum(),1e-12)), m=m, porte=float(c.sum(1).mean()),
                    ilots=float(np.nanmean(np.where(d['lect_n'][te]>0,d['lect_ilots'][te],np.nan))), voix=float(np.nanmean(d['lect_n'][te])), w=float(np.nanmean(d['w'][te])), act=float(np.nanmean(d['activite_rel'][te] if 'activite_rel' in d.files else d['act'][te])))
TAUS=(0,5,10,40); KS=(12,16,24); cases={}
for v in (False,True):
    for tau in TAUS:
        for k in KS:
            a=lire(nom('A',tau,k,v)); b=lire(nom('D',tau,k,v))
            if a is None and b is None: continue
            cases[(v,tau,k)]=(a,b)
def recouvre(a,b):                      # voix gardees (m > 0.5) pour A et pour D : communes, et ce que le hasard donnerait
    A=a['m']>0.5; B=b['m']>0.5; return int((A&B).sum()), A.sum()*B.sum()/100.0, float(np.corrcoef(a['m'],b['m'])[0,1]) if a['m'].std()>0 and b['m'].std()>0 else float('nan')
print("LA CARTE · scene (tau, en u.t. ; 0 = mot a mot) x tempo (k pas par token) · textes A_base et D_autre · graine 12345 · reperes des foyers : calme, le geste ecarte 0 a 13 % ; epuisant 74 a 91 %")
for v,titre in ((False,"PONT D'AUJOURD'HUI (directions au hasard)"),(True,"PONT A DIRECTIONS VOISINES (k = 12)")):
    lignes=[(tau,k) for (vv,tau,k) in cases if vv==v]
    if not lignes: continue
    print(f"\n{titre}")
    print("   scene | tempo | TIENT : le geste ecarte (A · D) | la porte designe (voix/pas) | GARDE : voix a plus de 0.5 (A · D) · nombre effectif | A et D gardent-ils les memes ? communes (le hasard donnerait) · correlation des deux m")
    for tau in TAUS:
        for k in KS:
            if (v,tau,k) not in cases: continue
            a,b=cases[(v,tau,k)]; f=lambda x,key,fmt: (format(x[key],fmt) if x else '  .')
            rc=recouvre(a,b) if (a and b) else None
            print(f"   {('mot a mot' if not tau else 'tau '+str(tau)):9s} | k {k:2d}  | {f(a,'ecarte','3.0f')} % · {f(b,'ecarte','3.0f')} %                    | {f(a,'porte','4.1f')} · {f(b,'porte','4.1f')}               | {f(a,'garde','3d')} · {f(b,'garde','3d')} · effectif {f(a,'eff','4.0f')} · {f(b,'eff','4.0f')}          | "+(f"{rc[0]:3d} ({rc[1]:.0f}) · {rc[2]:+.2f}" if rc else '.'))
# le pari : y a-t-il une case ou elle tient (ecarte < 30 %) ET garde peu (moins de 30 voix a plus de 0.5) ?
print("\nLE PARI (ecrit avant) : nulle part elle ne tient bien ET ne garde peu.  « tient » : le geste ecarte moins de 30 % du temps · « garde peu » : moins de 30 voix a plus de 0.5")
tout=[]
for (v,tau,k),(a,b) in cases.items():
    for txt,x in (('A',a),('D',b)):
        if x: tout.append((v,tau,k,txt,x['ecarte'],x['garde'],x['eff']))
bon=[t for t in tout if t[4]<30 and t[5]<30]; print(f"   {len(tout)} ecoutes lues · tient ET garde peu : {len(bon)}"+("" if not bon else " → "+" ; ".join(f"{t[3]} {'voisines ' if t[0] else ''}tau {t[1]} k {t[2]} (ecarte {t[4]:.0f} %, garde {t[5]})" for t in bon)))
e=np.array([t[4] for t in tout]); g=np.array([t[5] for t in tout],float)
from scipy.stats import spearmanr
print(f"   sur toutes les ecoutes : Spearman (le geste ecarte ~ voix gardees) {spearmanr(e,g)[0]:+.2f} · tient et garde beaucoup (ecarte < 30 %, garde >= 30) : {int(((e<30)&(g>=30)).sum())} · ne tient pas et garde peu (ecarte >= 30 %, garde < 30) : {int(((e>=30)&(g<30)).sum())} · ne tient pas et garde beaucoup : {int(((e>=30)&(g>=30)).sum())}")
