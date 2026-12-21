"""Lecture des bancs run_sS.py : les trois scores locaux, en quatre lectures, pour chaque condition et chaque graine.
  (a) le score actuel du moteur (choeur entier, bareme actuel) ;
  (b) par voix, moyenne simple du choeur rapportee a son repos ;
  (c) (b) ponderee par les poids de S ;
  (d) (c) avec la regle des ilots (fluidite et activite seulement).
usage: an_sS.py [graines...]   (defaut : 12345 7 777)"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import scores_S
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
CONDS=(('repos','TEMOIN (rien)'),('calme','FOYER CALME'),('epuisant','FOYER EPUISANT'),('trouble','TROUBLE GLOBAL'))
LECT=(('b','par voix, simple'),('c','+ poids de S'),('d','+ regle des ilots'))

def note_actuelle(dim, x):
    if dim=='erreur': return 5 - sum(x > s for s in (0.1,0.3,0.5,1.0))
    if dim=='fluidite': return 5 - sum(x < s for s in (0.91,0.87,0.83,0.80))
    return scores_S.note(x)

def lire(cond, seed, W=50, PAS=10):
    f=D+f'/sS_{cond}_s{seed}.npz'
    if not os.path.exists(f): return None
    d=np.load(f,allow_pickle=True); t=d['t']; dt=float(d['dt']); T0,T1=float(d['T0']),float(d['T1'])
    A=d['A'].astype(float); F=d['F'].astype(float)
    XS=scores_S.lecture_propre(A,F,d['Al'].astype(float),dt); idx,pv=scores_S.par_voix(A,F,XS,W,PAS); tw=t[idx-1]
    moy=lambda X: np.array([np.nanmean(X[i-W:i],axis=0) for i in idx])
    Wt=moy(d['W'].astype(float)); ilot=(moy(np.nan_to_num(d['ctx'].astype(float)))>0.5)|(moy(d['rc'].astype(float))>0.5)
    plat=~((tw>=T0)&(tw<T1+W*dt)) if cond!='repos' else np.ones(len(tw),bool)      # la fenetre ne touche pas le stimulus
    r=(tw>=150)&(tw<T0); p=(tw>=T0+W*dt)&(tw<T1); ap=(tw>=T1+15)
    o={'t':tw,'ilot_n':float(ilot[p].sum(1).mean()),'ilot_ap':float(ilot[ap].sum(1).mean()),'pret':{},'serie':{},'rap':{}}
    o['filtres']={str(k):int(v) for k,v in zip(*np.unique(d['filtre'][(t>=T0)&(t<T1)],return_counts=True))}
    o['poids']=(float(np.mean(Wt[p][:,43:58])),float(np.mean(np.delete(Wt[p],np.s_[43:58],1))))
    g=lambda k,m: float(np.nanmean(d[k][m])); mr=(t>=150)&(t<T0); mp=(t>=T0+W*dt)&(t<T1); ma=(t>=T1+15)
    o['actuel']={'erreur':(g('err',mr),g('err',mp),g('err',ma)),'fluidite':(g('fluid',mr),g('fluid',mp),g('fluid',ma)),'activite':(g('act_rel',mr),g('act_rel',mp),g('act_rel',ma))}
    o['m_max']=float(np.nanmax(d['m_max'][(t>=T0)&(t<T1)])) if np.isfinite(d['m_max']).any() else float('nan')
    for dim in scores_S.DIMS + ('activite_amp','activite_freq'):
        X=pv[dim]; j=scores_S.repos_stable(tw,np.nanmean(X,axis=1),plat)
        if j is None: o['pret'][dim]=None; continue
        ref=np.nanmean(X[(tw>tw[j]-40)&(tw<=tw[j])],axis=0); o['pret'][dim]=float(tw[j])
        hors=None if dim=='erreur' else ilot
        S={'b':scores_S.agreger(X,ref),'c':scores_S.agreger(X,ref,Wt),'d':scores_S.agreger(X,ref,Wt,hors)}
        S['dedans']=np.array([np.nansum(X[k][ilot[k]])/max(np.sum(ref[ilot[k]]),1e-12) if ilot[k].any() else np.nan for k in range(len(tw))])
        o['serie'][dim]=S; o['rap'][dim]={k:(float(np.nanmean(v[r])),float(np.nanmean(v[p])),float(np.nanmean(v[ap]))) for k,v in S.items()}
    return o

if __name__=='__main__':
    seeds=[int(s) for s in sys.argv[1:]] or [12345,7,777]; f3=lambda L,fm: ' / '.join((fm%x) if x is not None and np.isfinite(x) else '  -  ' for x in L)
    print(f"graines : {' / '.join(map(str,seeds))}. Repos = 150-200 ; pendant = 205-260 ; apres = 275-300. Rapports du choeur a son repos (somme ponderee / somme ponderee des repos).")
    for cond,titre in CONDS:
        L=[lire(cond,s) for s in seeds]
        if not any(L): continue
        print(f"\n=== {titre} ===")
        print(f"  voix tenues (ctx ou lieu rappele) pendant : {f3([x['ilot_n'] if x else None for x in L],'%.1f')} ; apres : {f3([x['ilot_ap'] if x else None for x in L],'%.1f')} ; m max pendant : {f3([x['m_max'] if x else None for x in L],'%.2f')}")
        print(f"  poids de S pendant, zone 43-57 : {f3([x['poids'][0] if x else None for x in L],'%.2f')} ; ailleurs : {f3([x['poids'][1] if x else None for x in L],'%.2f')} ; filtres (pas) : {' / '.join(str(x['filtres']) if x else '-' for x in L)}")
        print(f"  {'dimension':9s} | {'lecture':20s} | {'repos':20s} | {'pendant':23s} | {'note':9s} | {'apres':20s} | note")
        for dim in scores_S.DIMS:
            a=[x['actuel'][dim] if x else None for x in L]; fm='%.4f' if dim!='activite' else 'x%.2f'
            print(f"  {dim:9s} | {'score actuel':20s} | {f3([v[0] if v else None for v in a],fm):20s} | {f3([v[1] if v else None for v in a],fm):23s} | {' / '.join('%d'%note_actuelle(dim,v[1]) if v else '-' for v in a):9s} | {f3([v[2] if v else None for v in a],fm):20s} | {' / '.join('%d'%note_actuelle(dim,v[2]) if v else '-' for v in a)}")
            for k,lab in LECT:
                if dim=='erreur' and k=='d': continue
                q=[x['rap'][dim][k] if x and dim in x['rap'] else None for x in L]
                print(f"  {'':9s} | {lab:20s} | {f3([v[0] if v else None for v in q],'x%.2f'):20s} | {f3([v[1] if v else None for v in q],'x%.2f'):23s} | {' / '.join('%d'%scores_S.note(v[1]) if v else '-' for v in q):9s} | {f3([v[2] if v else None for v in q],'x%.2f'):20s} | {' / '.join('%d'%scores_S.note(v[2]) if v else '-' for v in q)}")
            q=[x['rap'][dim]['dedans'] if x and dim in x['rap'] else None for x in L]
            print(f"  {'':9s} | {'(dans l ilot seul)':20s} | {'':20s} | {f3([v[1] if v else None for v in q],'x%.2f'):23s} |")
        for dim in ('activite_amp','activite_freq'):
            q=[x['rap'][dim] if x and dim in x['rap'] else None for x in L]
            print(f"  {dim:13s} : hors ilot, poids de S, pendant {f3([v['d'][1] if v else None for v in q],'x%.2f')} ; dans l'ilot {f3([v['dedans'][1] if v else None for v in q],'x%.2f')}")
        print(f"  repos pret a t = "+' ; '.join(f"{dim} {f3([x['pret'].get(dim) if x else None for x in L],'%.0f')}" for dim in scores_S.DIMS))
