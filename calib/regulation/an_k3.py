"""Grille fine autour du carrefour : le palier du rappel et la part du temps ou quelque chose reste tombent-ils au
meme tempo ? Sources modele (graines 12345 et 7) et temoin (graine 12345), tous les k disponibles.
usage: an_k3.py"""
import os, sys, glob, re, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
def lire(f):
    d=np.load(f,allow_pickle=True); t=d['t']; T0=float(d['T_DEB']); T1=T0+240.0; tx=(t>=T0+40)&(t<T1); ap=(t>=T1)&(t<T1+60)
    ctx=np.nan_to_num(d['ctx'].astype(float)); m=np.nan_to_num(d['m'][(t>=T1-10)&(t<T1)].astype(float)).mean(0); rap=d['rappel']; sil=d['silence']
    # le rappel dans le silence final, et sa tenue : part du silence ou un lieu est rappele ; nombre de reprises
    r=np.isfinite(rap[ap]); rep=int(np.sum(np.diff(r.astype(int))==1)+(1 if r[0] else 0))
    delai=(float(t[ap][np.argmax(r)]-T1) if r.any() else np.nan); i1=np.argmax(r) if r.any() else 0; tenu=100*float(np.mean(r[i1:])) if r.any() else np.nan
    lieu=(float(np.nanmedian(rap[ap][r])) if r.any() else np.nan); mlieu=(float(m[int(round(lieu))]) if r.any() else np.nan)
    return dict(ilot=100*float(np.mean(ctx[tx].sum(1)>0)), rap=100*float(np.mean(r)), rep=rep, delai=delai, tenu=tenu, lieu=lieu, mlieu=mlieu, v1=int((m>0.1).sum()), v3=int((m>0.3).sum()), m=float(m.max()),
                ts=(float(t[ap][np.argmax(sil[ap]>0)]-T1) if (sil[ap]>0).any() else np.nan), act=float(np.nanmean(d['act_rel'][tx])), w=float(np.nanmean(d['w'][tx])))
def serie(motif):
    out={}
    for f in glob.glob(D+'/'+motif):
        k=int(re.search(r'k_k(\d+)d_', os.path.basename(f)).group(1)); out[k]=lire(f)
    return dict(sorted(out.items()))
def croise(S, key, niveau):
    ks=list(S); 
    for a,b in zip(ks[:-1],ks[1:]):
        x0,x1=S[a][key],S[b][key]
        if (x0-niveau)*(x1-niveau)<=0 and x0!=x1: return float(np.exp(np.log(a)+(niveau-x0)/(x1-x0)*(np.log(b)-np.log(a))))
    return None
def palier(S, seuil=90.0):
    """Premier k a partir duquel le rappel reste >= seuil pour tous les k plus lents testes."""
    ks=list(S); ok=[all(S[j]['rap']>=seuil for j in ks[i:]) for i in range(len(ks))]
    return next((ks[i] for i in range(len(ks)) if ok[i]), None), next((ks[i-1] for i in range(1,len(ks)) if ok[i] and not ok[i-1]), None)
if __name__=='__main__':
    for titre,motif in (("SOURCE MODELE, graine 12345",'k_k*d_s12345.npz'),("SOURCE MODELE, graine 7",'k_k*d_s7.npz'),("SOURCE TEMOIN, graine 12345",'k_k*d_temoin_s12345.npz')):
        S=serie(motif)
        if not S: continue
        print(f"\n=== {titre} ===\n    k  | quelque chose reste | rappel : part du silence (reprises) | commence au bout de | une fois commence, tient | lieu rappele (son m) | voix cheries m>0.1 ; m>0.3 | m max | activite")
        for k,x in S.items():
            print(f"  {k:4d} | {x['ilot']:5.0f} %             | {x['rap']:5.0f} %  ({x['rep']:2d})                      | {x['delai']:5.1f} u.t.          | {x['tenu']:5.0f} %                  | {x['lieu']:3.0f} ({x['mlieu']:.2f})           | {x['v1']:3d} ; {x['v3']:3d}                  | {x['m']:.2f}  | {x['act']:.2f}")
        c=croise(S,'ilot',28.0); p,avant=palier(S)
        print(f"  -> quelque chose reste 28 % du temps a k = {c:.1f}" if c else "  -> 28 % non croise")
        print(f"  -> rappel plein (>= 90 % du silence, et pour tous les tempos plus lents) a partir de k = {p}" + (f" ; pas encore a k = {avant} ({S[avant]['rap']:.0f} %)" if avant else ""))
