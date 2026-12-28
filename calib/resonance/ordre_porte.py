"""(28/12/2026) La porte lit-elle l'ORDRE des mots ? Test par permutations, HORS MOTEUR.
D'ou ca vient : dans la sonde x du 28/12, a scene courte (tau 5), la porte designait 5,7 et 5,0 voix par pas pour les textes en ordre (A, D)
et 2,7 pour le texte melange (E). Un seul texte melange : il fallait un vrai test.
Ce que fait ce banc : la porte (dynamics.cherished_context) ne lit que l'entree. On la REJOUE donc sans moteur sur l'entree d'un texte :
  1. l'entree brute du pont pour chaque mot (le `I_tok` d'une ecoute mot a mot enregistree) ;
  2. la scene (le filtre de ecoute_lect.py, tau en u.t. ; « sans » = mot a mot) ;
  3. la porte : entree lissee sur tau_c, relative a sa mediane, au-dessus du seuil depuis au moins tau_c.
On le fait pour le texte EN ORDRE, puis pour P melanges de ses propres mots (les memes activations, dans un autre ordre).
TEMOINS : la scene rejouee redonne le `I_tok` des ecoutes a scene enregistrees ; la porte rejouee redonne leur `ctx`, pas a pas.
Lectures, pendant le texte : voix designees par pas ; voix designees au moins 13,9 u.t. en tout (le temps qu'il faut a m pour passer 0,5,
tau_m ln 2) ; et, avant toute porte, la persistance de l'entree brute (correlation d'un mot au suivant, moyenne des voix).
Pari ecrit avant (message a Andrea, 28/12, 15 h) : l'ordre designe plus que ses melanges a scene courte ; pas mot a mot ni a scene longue.
usage : python ordre_porte.py <dossier des ecoutes mot a mot> [<dossier d'ecoutes a scene pour les temoins> ...]"""
import sys, os, json, glob, numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG=json.load(open(os.path.join(ROOT,'config.json'))); AT=CFG['attention']; AA=AT['attachement']; DT=float(CFG['system']['dt'])
TAU_C=float(AA.get('tau_c',5.0)); SEUIL=float(AA.get('seuil_contexte',0.5)); REL=float(AA.get('seuil_relatif',0.0)); SCALE=float(AT.get('saliency_scale',0.5))
T_GARDE=float(AA.get('tau_m',20.0))*np.log(2.0); T0=20.0

def scene(I, tau, k):
    """Le filtre de ecoute_lect.py, pour un lot de textes : I de forme (P, mots, voix)."""
    if tau is None: return I
    a=float(np.exp(-k*DT/tau)); S=np.zeros_like(I); acc=np.zeros((I.shape[0],I.shape[2]))
    for i in range(I.shape[1]): acc=a*acc+(1.0-a)*I[:,i]; S[:,i]=acc
    return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)*I.std(1).mean(1)[:,None,None]

def porte(I, k, n):
    """Rejoue cherished_context pour un lot (P, mots, voix) sur n pas. Rend ctx (P, n, voix) en booleens et l'indice du mot a chaque pas."""
    P,L,N=I.shape; t=np.arange(n)*DT; idx=np.trunc((t-T0)/DT).astype(int)//k; kc=min(1.0,DT/max(TAU_C,DT))
    bar=None; run=np.zeros((P,N)); out=np.zeros((P,n,N),dtype=bool); zero=np.zeros((P,N))
    for j in range(n):
        x=I[:,idx[j]] if 0<=idx[j]<L else zero
        bar=x.copy() if bar is None else bar+kc*(x-bar)
        d=bar-np.median(bar,axis=1,keepdims=True); above=np.clip(d/max(SCALE,1e-9),0.0,1.0)>SEUIL
        if REL>0.0: above&=d>REL*bar.std(1,keepdims=True)
        run=np.where(above,run+DT,0.0); out[:,j]=run>=TAU_C
    return out, idx

def lire(ctx, idx, L):
    te=(idx>=0)&(idx<L); c=ctx[:,te]; return c.sum(2).mean(1), (c.sum(1)*DT>=T_GARDE).sum(1)

def persistance(I):
    a=I[:,:-1]-I[:,:-1].mean(1,keepdims=True); b=I[:,1:]-I[:,1:].mean(1,keepdims=True)
    return ((a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1)+1e-18)).mean(1)

def temoins(dossiers, bruts):
    print("TEMOINS : la scene et la porte rejouees redonnent-elles les ecoutes enregistrees ?")
    ok=True
    for D in dossiers:
        for f in sorted(glob.glob(os.path.join(D,'*.npz'))):
            nom=os.path.basename(f)[:-4]
            if nom.endswith('_parvoix') or '_k' in nom or nom.startswith(('avant','eteint')): continue
            d=np.load(f,allow_pickle=True)
            if 'ctx' not in d.files or 'I_tok' not in d.files or int(d['k'])!=12: continue
            I=d['I_tok'][None].astype(float); c,idx=porte(I,int(d['k']),len(d['t'])); e=int((c[0]!=(np.nan_to_num(d['ctx'])>0.5)).sum())
            base=nom.split('_')[0]; sc=[p for p in nom.split('_')[1:] if p.startswith('sc')]; tau=(float(sc[0][2:].replace('v6','')) if sc else None); v6=('v6' in nom); cle=base+('_v6' if v6 else '')
            es=float('nan')
            if tau is not None and cle in bruts: es=float(np.abs(scene(bruts[cle][None],tau,12)[0]-d['I_tok']).max())
            ok&=(e==0) and not (es>1e-9)
            print(f"  {os.path.basename(D)}/{nom:14s} porte : {e} cases differentes sur {c[0].size}" + (f" · scene : ecart max {es:.1e}" if es==es else ""))
    print("  TOUS EXACTS" if ok else "  ATTENTION : un temoin n'est pas exact")

def banc(bruts, P=200, graine=2026):
    rng=np.random.default_rng(graine)
    print(f"\nL'ORDRE CONTRE SES PROPRES MELANGES ({P} melanges par case, k = 12) · pour chaque lecture : en ordre | melanges : moyenne (min a max) | melanges au moins aussi hauts que l'ordre")
    res=[]
    for cle,I0 in bruts.items():
        L=len(I0); n=int(round((T0+L*12*DT+50.0)/DT)); perms=np.stack([I0]+[I0[rng.permutation(L)] for _ in range(P)])
        pe=persistance(perms); print(f"\n  {cle} ({L} mots) · persistance de l'entree brute, d'un mot au suivant : en ordre {pe[0]:+.3f} | melanges {pe[1:].mean():+.3f} ({pe[1:].min():+.3f} a {pe[1:].max():+.3f})")
        for tau in (None,5.0,10.0,40.0):
            c,idx=porte(scene(perms,tau,12),12,n); v,g=lire(c,idx,L)
            print(f"    scene {'sans' if tau is None else 'tau %2d'%tau:6s} | voix designees par pas : {v[0]:5.2f} | {v[1:].mean():5.2f} ({v[1:].min():5.2f} a {v[1:].max():5.2f}) | {int((v[1:]>=v[0]).sum()):3d} sur {P}"
                  f"   || voix designees >= {T_GARDE:.1f} u.t. : {int(g[0]):3d} | {g[1:].mean():5.1f} ({int(g[1:].min()):3d} a {int(g[1:].max()):3d}) | {int((g[1:]>=g[0]).sum()):3d} sur {P}")
            res.append((cle,tau,float(v[0]),float(v[1:].mean()),float(v[1:].std()),int((v[1:]>=v[0]).sum()),int(g[0]),float(g[1:].mean()),int((g[1:]>=g[0]).sum())))
    return res

if __name__=='__main__':
    brut_dir=sys.argv[1]; bruts={}
    for nom in ('A','B','C','D','Dp','H','E','A_v6','D_v6','H_v6','E_v6'):
        f=os.path.join(brut_dir,nom+'.npz')
        if os.path.exists(f): bruts[nom]=np.load(f,allow_pickle=True)['I_tok'].astype(float)
    temoins([brut_dir]+sys.argv[2:], bruts); banc(bruts)
