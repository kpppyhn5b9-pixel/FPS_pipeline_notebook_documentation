"""(28/12/2026) SONDE x, dans le temps, HORS MOTEUR : ce qu'elle aurait garde si « ce qui s'effrite » avait eu son mot a dire.
Rien n'est branche, rien n'est decide. On REJOUE la regle d'attachement du moteur (dynamics.cherished_attach, monde seulement) sur des runs
enregistres : a chaque pas, sur les voix que la porte designe (`ctx`), m va vers la cible (le bien-etre, mode « soulagement »).
Trois bras :
  moteur : la regle telle quelle. C'est le TEMOIN : il doit redonner le m enregistre.
  doux   : quand l'ilot de la voix s'ecarte sous son geste (resserrement > 1 au pas precedent), m ne bouge pas a ce pas.
  franc  : quand l'ilot s'ecarte, m va vers 0 a ce pas (comme aujourd'hui pour ce qui coute trop) ; la trace lente, qui ne fait que monter, ne bouge pas.
Sans lecture (voix seule, ou hors de tout ilot), les trois bras font comme le moteur : x ne dit non que quand il lit un non.
Le signal est celui du pas PRECEDENT, comme le bien-etre : dans le moteur l'attachement passe avant le geste du meme pas.
Boucle OUVERTE : dans le moteur, m nourrit la saillance, donc le geste ; ici le geste reste celui du run enregistre.

Critères écrits avant de lire (message a Andrea, 28/12, 13 h) :
  1. temoin exact ; 2. foyers : le calme reste garde, le clignotant et le sautant ne le sont plus, le bruit de moins en moins selon la dose,
  le fort mais stable toujours pas ; 3. textes : elle garde moins, et pas seulement « les plus cheries d'aujourd'hui » (rival simple : un seuil plus haut).
Pari : doux ne change presque rien a la fin ; franc reussit les foyers ; sur les textes franc ne suffit pas et ressemble a un seuil plus haut.

usage : python x_temporel.py foyers <dossier>      (res_*.npz de run_res.py avec LECTURES=1 PARVOIX=1)
        python x_temporel.py textes <dossier>      (<nom>.npz de ecoute_lect.py et <nom>_parvoix.npz a cote)"""
import sys, os, json, glob, numpy as np
from scipy.stats import spearmanr
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AT=json.load(open(os.path.join(ROOT,'config.json')))['attention']['attachement']
TAU_M=float(AT.get('tau_m',20.0)); TAU_LONG=AT.get('tau_long'); TAU_REF=float(AT.get('tau_ref',40.0)); MODE=str(AT.get('mode','soulagement')); MONTE=bool(AT.get('long_monte_seulement',True))

def rejouer(ctx, w, xr, dt, bras):
    """Rend m et m_long (pas x voix) rejoues. xr : resserrement de l'ilot de chaque voix a chaque pas (NaN = pas de lecture) ; None pour le temoin."""
    n,N=ctx.shape; m=np.zeros(N); ml=np.zeros(N); wref=None; M=np.zeros((n,N)); ML=np.zeros((n,N))
    km=min(1.0,dt/max(TAU_M,dt)); kl=(None if TAU_LONG is None else min(1.0,dt/max(float(TAU_LONG),dt))); kr=min(1.0,dt/max(TAU_REF,dt))
    for i in range(n):
        wi=w[i]
        if np.isfinite(wi): wref=float(wi) if wref is None else wref+kr*(float(wi)-wref)
        on=ctx[i]>0.5
        if np.isfinite(wi) and on.any():
            cible=float(np.clip(wi+(wi-wref),0.0,1.0)) if (MODE=='soulagement' and wref is not None) else float(wi)
            non=np.zeros(N,dtype=bool)
            if bras!='moteur' and i>0:
                with np.errstate(invalid='ignore'): non=on&(xr[i-1]>1.0)
            ok=on&~non
            m[ok]+=km*(cible-m[ok])
            if kl is not None:
                d=cible-ml[ok]
                if MONTE: d=np.maximum(d,0.0)
                ml[ok]+=kl*d
            if bras=='franc' and non.any():
                m[non]+=km*(0.0-m[non])
                if kl is not None and not MONTE: ml[non]+=kl*(0.0-ml[non])
        M[i]=m; ML[i]=ml
    return M, ML

def signal(ctx, xr, sel):
    """Sur les pas `sel` et les voix designees : part avec lecture, et parmi elles part ou l'ilot s'ecarte."""
    on=(ctx[sel]>0.5); r=xr[sel]; lu=on&np.isfinite(r)
    with np.errstate(invalid='ignore'): ec=lu&(r>1.0)
    return (100.0*lu.sum()/max(on.sum(),1), 100.0*ec.sum()/max(lu.sum(),1), int(on.sum()))

def foyers(D):
    print("SONDE x DANS LE TEMPS · FOYERS · ce qu'elle garde = voix a m > 0.5, dix u.t. apres la fin du foyer (t = 270) · « lieu » = les voix designees plus de la moitie du foyer")
    print("  run            | temoin (ecart max au m enregistre) | signal sur les voix designees : avec lecture · l'ilot s'ecarte | GARDE : moteur · doux · franc | m moyen du lieu : moteur · doux · franc | franc ajoute-t-il ? (max m_franc - m_moteur)")
    lignes=[]
    for f in sorted(glob.glob(os.path.join(D,'res_*.npz'))):
        d=np.load(f, allow_pickle=True)
        if 'xr' not in d.files: continue
        t=d['t']; dt=float(d['dt']); ctx=np.nan_to_num(d['ctx'].astype(float)); w=d['w']; xr=d['xr'].astype(float); T0=float(d['T0']); T1=float(d['T1'])
        Mm,_=rejouer(ctx,w,None,dt,'moteur'); Md,_=rejouer(ctx,w,xr,dt,'doux'); Mf,_=rejouer(ctx,w,xr,dt,'franc')
        i1=int(np.searchsorted(t,T1+10.0)); pend=(t>=T0)&(t<T1+10.0)
        temoin=float(np.nanmax(np.abs(Mm[:i1+1]-d['m'][:i1+1].astype(float))))
        lu,ec,non=signal(ctx,xr,pend); part=(ctx[(t>=T0)&(t<T1)]>0.5).mean(0); lieu=part>0.5
        if not lieu.any(): lieu=part>0.0            # foyer qui se deplace : aucune voix n'est designee la moitie du temps ; on prend celles qui l'ont ete
        g=lambda M: int((M[i1]>0.5).sum()); mm=lambda M: float(M[i1][lieu].mean()) if lieu.any() else float('nan')
        nom=os.path.basename(f)[4:-4]
        print(f"  {nom:14s} | {temoin:.1e}                           | {lu:5.1f} % · {ec:5.1f} %                                        | {g(Mm):3d} · {g(Md):3d} · {g(Mf):3d}                | {mm(Mm):.2f} · {mm(Md):.2f} · {mm(Mf):.2f}                     | {float((Mf[i1]-Mm[i1]).max()):+.3f}")
        lignes.append((nom,temoin,lu,ec,g(Mm),g(Md),g(Mf),mm(Mm),mm(Md),mm(Mf),int(lieu.sum())))
    return lignes

def textes(D):
    print("SONDE x DANS LE TEMPS · TEXTES · ce qu'elle garde = voix a m > 0.5 a la fin du texte (comme la carte du 27/12)")
    print("  ecoute       | temoin (ecart max) | signal sur les voix designees : avec lecture · l'ilot s'ecarte | GARDE : moteur · doux · franc | rival simple : les K plus cheries du moteur (K = garde franc) : communes avec franc · le hasard donnerait | rang : Spearman(m moteur, m franc) sur les voix designees")
    lignes=[]
    for f in sorted(glob.glob(os.path.join(D,'*_parvoix.npz'))):
        nom=os.path.basename(f)[:-12]; d=np.load(os.path.join(D,nom+'.npz'), allow_pickle=True); xr=np.load(f)['xr'].astype(float)
        dt=float(d['dt']); ctx=np.nan_to_num(d['ctx'].astype(float)); w=d['w']; te=d['passe']==1; i1=int(np.nonzero(te)[0][-1])
        Mm,_=rejouer(ctx,w,None,dt,'moteur'); Md,_=rejouer(ctx,w,xr,dt,'doux'); Mf,_=rejouer(ctx,w,xr,dt,'franc')
        temoin=float(np.nanmax(np.abs(Mm[:i1+1]-d['m'][:i1+1].astype(float)))); lu,ec,non=signal(ctx,xr,te)
        a=Mm[i1]; b=Mf[i1]; E=a>0.5; X=b>0.5; K=int(X.sum()); des=(ctx[te]>0.5).any(0)
        top=np.zeros(len(a),dtype=bool); top[np.argsort(-a)[:K]]=True
        com=int((X&top).sum()); has=(K*K/max(int(E.sum()),1)) if K else float('nan')
        rho=float(spearmanr(a[des],b[des])[0]) if des.sum()>2 and a[des].std()>0 and b[des].std()>0 else float('nan')
        print(f"  {nom:12s} | {temoin:.1e}            | {lu:5.1f} % · {ec:5.1f} %                                        | {int(E.sum()):3d} · {int((Md[i1]>0.5).sum()):3d} · {K:3d}               | {com:3d} sur {K:3d} · {has:5.1f}                                                                          | {rho:+.2f}")
        lignes.append((nom,temoin,lu,ec,int(E.sum()),int((Md[i1]>0.5).sum()),K,com,has,rho))
    return lignes

if __name__=='__main__':
    (foyers if sys.argv[1]=='foyers' else textes)(sys.argv[2])
