"""Trois lectures complementaires des bancs run_sS.py :
  1. la surprise d'un foyer calme se resorbe-t-elle (debut / fin du foyer, puis depart) ? et celle d'un foyer epuisant ?
  2. quand la latence gamma bouge d'elle-meme, que lit la fluidite voix par voix ?
  3. chaque episode de gamma, un par un : glisse-t-il ou saute-t-il ?
usage: an_sS2.py [graines...]"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import scores_S, an_sS
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); seeds=[int(s) for s in sys.argv[1:]] or [12345,7,777]
f3=lambda L,fm='x%.2f': ' / '.join((fm%x) if x is not None and np.isfinite(x) else '  -  ' for x in L)
print(f"graines : {' / '.join(map(str,seeds))}\n\n1. L'ERREUR A TRAVERS S (poids de S, toutes les voix), rapport au repos, par tranche")
T=((205,225,'debut 205-225'),(225,245,'milieu 225-245'),(245,260,'fin 245-260'),(262,280,'depart 262-280'),(280,300,'ensuite 280-300'))
for cond in ('repos','calme','epuisant','trouble'):
    L=[an_sS.lire(cond,s) for s in seeds]
    print(f"  {cond:9s} | "+' | '.join(f"{lab} : {f3([float(np.nanmean(x['serie']['erreur']['c'][(x['t']>=a)&(x['t']<b)])) if x else None for x in L])}" for a,b,lab in T))
print("  et dans l'ilot seul (voix tenues) :")
for cond in ('calme','epuisant'):
    L=[an_sS.lire(cond,s) for s in seeds]
    print(f"  {cond:9s} | "+' | '.join(f"{lab} : {f3([float(np.nanmean(x['serie']['erreur']['dedans'][(x['t']>=a)&(x['t']<b)])) if x else None for x in L])}" for a,b,lab in T[:3]))
print("\n2. QUAND GAMMA BOUGE : fenetres ou la latence a change d'au moins un cran, entree plate (hors 200-265 pour les bancs stimules)")
print(f"  {'banc':9s} | part des fenetres ou gamma bouge      | etendue de gamma     | 1-fluidite par voix, rapport au repos : gamma immobile -> gamma bouge | fluidite du moteur : immobile -> bouge")
for cond in ('repos','calme','epuisant','trouble'):
    part=[]; et=[]; fl=[]; fm=[]
    for s in seeds:
        f=D+f'/sS_{cond}_s{s}.npz'
        if not os.path.exists(f): part.append(None); et.append('-'); fl.append('-'); fm.append('-'); continue
        d=np.load(f,allow_pickle=True); t=d['t']; g=d['gamma']; x=an_sS.lire(cond,s); tw=x['t']; W=50
        idx=np.searchsorted(t,tw); bouge=np.array([np.nanmax(np.abs(np.diff(g[max(i-W,0):i+1])))>1e-9 for i in idx])
        ok=(tw>=120)&((tw<200)|(tw>=265)) if cond!='repos' else (tw>=120)
        ser=x['serie']['fluidite']['b']; fmot=np.array([np.nanmean(d['fluid'][max(i-W,0):i+1]) for i in idx])
        part.append(100*np.mean(bouge[ok])); et.append(f"{np.nanmin(g[t>=120]):.2f}-{np.nanmax(g[t>=120]):.2f}")
        fl.append(f"x{np.nanmean(ser[ok&~bouge]):.2f} -> "+(f"x{np.nanmean(ser[ok&bouge]):.2f}" if (ok&bouge).any() else '  -  '))
        fm.append(f"{np.nanmean(fmot[ok&~bouge]):.3f} -> "+(f"{np.nanmean(fmot[ok&bouge]):.3f}" if (ok&bouge).any() else '  -  '))
    print(f"  {cond:9s} | {f3(part,'%4.0f %%'):36s} | {' / '.join(et):20s} | {' / '.join(fl):69s} | {' / '.join(fm)}")
print("\n3. CHAQUE EPISODE DE GAMMA : duree, sommet, plus grand pas, fluidite par voix (rapport au repos) juste avant -> pendant, fluidite du moteur")
for cond in ('repos','calme','epuisant','trouble'):
    for s in seeds:
        f=D+f'/sS_{cond}_s{s}.npz'
        if not os.path.exists(f): continue
        d=np.load(f,allow_pickle=True); t=d['t']; g=d['gamma']; x=an_sS.lire(cond,s); tw=x['t']; ser=x['serie']['fluidite']['b']
        idx=np.where((t>=120)&(np.abs(g-0.1)>1e-9))[0]
        if not len(idx): continue
        seg=[]; st=pv=idx[0]
        for k in idx[1:]:
            if k-pv>30: seg.append((st,pv)); st=k
            pv=k
        seg.append((st,pv))
        for a,b in seg:
            dg=np.abs(np.diff(g[a-1:b+2])); m=(tw>=t[a]+2.5)&(tw<=t[b]+2.5); av=(tw>=t[a]-15)&(tw<t[a]-1)
            print(f"  {cond:9s} s{s:<6d} t {t[a]:6.1f}-{t[b]:6.1f} ({t[b]-t[a]:4.1f} u.t.) sommet {np.nanmax(g[a:b+1]):.3f} | plus grand pas {dg.max():.4f} ({'saute' if dg.max()>0.006 else 'glisse'}) | x{np.nanmean(ser[av]):.2f} -> x{np.nanmean(ser[m]):.2f} | {np.nanmean(d['fluid'][a:b+1]):.3f}")
