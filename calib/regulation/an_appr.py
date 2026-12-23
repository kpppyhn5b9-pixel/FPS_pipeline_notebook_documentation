"""Lecture du banc run_appr.py : le chemin du tempo de silence en silence, et ce qui est cheri au fil des cycles.
usage: an_appr.py [noms...]   (fichiers appr_<nom>.npz ; defaut : tous)"""
import os, sys, glob, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
noms=sys.argv[1:] or sorted(os.path.basename(f)[5:-4] for f in glob.glob(D+'/appr_*.npz'))
def lire(nom):
    d=np.load(D+f'/appr_{nom}.npz',allow_pickle=True); return d
def plancher(k, tenu):
    """Le tempo le plus rapide qui a tenu alors que le tempo juste en dessous n'a pas tenu (derniere fois ou c'est vu)."""
    est=None
    for i in range(len(k)):
        for j in range(len(k)):
            if tenu[i] and not tenu[j] and k[j]==k[i]-1: est=int(k[i])
    return est
for nom in noms:
    d=lire(nom); k=d['c_k'].astype(int); tenu=d['c_tenu'].astype(bool); mode=str(d['MODE'])
    print(f"\n=== {nom} : {mode}, depart k = {int(d['K0'])}, {len(k)} cycles (texte {float(d['D_TEXT']):.0f} u.t. + silence {float(d['D_SIL']):.0f} u.t.), sources {', '.join(str(s)[7:40] for s in d['sources'])} ===")
    print("  cycle |  k | tokens lus | quelque chose reste | voix cheries m>0.1 ; m>0.3 | m max | bien-etre | rappel : commence a | tient | reprises | lieu | verdict")
    for i in range(len(k)):
        print(f"   {i+1:3d}  | {k[i]:2d} | {int(d['c_tok1'][i]-d['c_tok0'][i]+1):4d}       | {d['c_ilot'][i]:4.0f} %              | {int(d['c_v1'][i]):3d} ; {int(d['c_v3'][i]):3d}                  | {d['c_m_max'][i]:.2f}  | {d['c_w'][i]:.2f}      | {d['c_delai'][i]:5.1f} u.t.          | {d['c_tenue'][i]:3.0f} % | {int(d['c_reprises'][i]):2d}       | {d['c_lieu'][i]:3.0f}  | {'tenu' if tenu[i] else 'PAS TENU'}")
    print(f"  chemin du tempo : {' -> '.join(map(str,k.tolist()))} -> ({int(d['c_k_suivant'][-1])})")
    if mode=='appr':
        p=plancher(k,tenu); inv=[i for i in range(1,len(k)) if tenu[i]!=tenu[i-1]]
        print(f"  plancher lu sur ce chemin : {('k = %d'%p) if p else 'pas encore encadre'} ; premiere inversion au cycle {inv[0]+1 if inv else '-'} ; cycles passes sous le plancher apres l'avoir trouve : {int(np.sum((~tenu)[inv[0]:])) if inv else 0}")
