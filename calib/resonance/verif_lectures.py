"""Verification de `dynamics.attention_lectures` (27/12/2026, observation seule) sur des cas dont la reponse est connue,
et, si deux dossiers sont donnes, de la neutralite : chaque run rejoue avec le moteur modifie est-il identique au bit pres a son jumeau
enregistre avec le moteur d'avant ?  usage: verif_lectures.py [<run rejoue.npz> <run d'avant.npz> ...]"""
import sys, os, io, contextlib, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))); sys.path.insert(0,ROOT); sys.dont_write_bytecode=True
with contextlib.redirect_stdout(io.StringIO()): import dynamics
N=100; f0=np.linspace(1,2,N); rng=np.random.default_rng(0); ok=True
def dit(lab, cond):
    global ok; ok=ok and bool(cond); print(f"  {'PASS' if cond else 'FAIL'}  {lab}")
s=np.zeros(N); s[40:50]=0.5; L=dynamics.attention_lectures
r=L(f0,f0,f0,np.zeros(N),s); dit("ilot a l'unisson, geste nul : coherence 1, accord 1, resserrement 1, rythmes 1", abs(r['coherence']-1)<1e-12 and abs(r['accord']-1)<1e-12 and r['resserrement']==1.0 and r['rythmes']==1.0 and r['n']==10 and r['ilots']==1)
r=L(f0,np.full(N,f0[40:50].mean()),f0,np.zeros(N),s); dit("rythmes ecrases sur leur moyenne : resserrement 0", r['resserrement']==0.0 and r['rythmes']==0.0)
r=L(f0,f0,f0,np.zeros(N),np.zeros(N)); dit("rien de tenu : 0 voix, tout le reste NaN", r['n']==0 and all(np.isnan(r[k]) for k in ('coherence','accord','resserrement','rythmes')))
s1=np.zeros(N); s1[10]=0.4; r=L(f0,f0,f0,rng.uniform(0,2*np.pi,N),s1); dit("un ilot d'une seule voix : coherence 1 (comme dans le geste), accord et dispersions NaN", abs(r['coherence']-1)<1e-12 and np.isnan(r['accord']) and np.isnan(r['resserrement']))
for k in (2,4,8,15):
    sk=np.zeros(N); sk[40:40+k]=0.5; a=np.mean([L(f0,f0,f0,rng.uniform(0,2*np.pi,N),sk)['accord'] for _ in range(4000)]); c=np.mean([L(f0,f0,f0,rng.uniform(0,2*np.pi,N),sk)['coherence'] for _ in range(1000)])
    dit(f"phases au hasard, ilot de {k:2d} voix : accord {a:+.3f} (attendu 0 quelle que soit la taille) ; coherence brute {c:.3f} (elle, depend de la taille)", abs(a)<0.03)
th=rng.uniform(0,2*np.pi,N); d=dynamics.attention_delta_fn(f0,th,s,0.0,0.5,1.0); r=L(f0,f0+d,f0,th,s); dit(f"compression seule (kappa 0.5, s 0.5) : resserrement {r['resserrement']:.3f} (attendu 1 - 0.5 x 0.5 = 0.75)", abs(r['resserrement']-0.75)<1e-9)
d=dynamics.attention_delta_fn(f0,th,s,0.0,0.0,1.0); r=L(f0,f0+d,f0,th,s); dit("geste eteint : resserrement 1 exactement", r['resserrement']==1.0)
a=sys.argv[1:]
if a:
    eq=lambda x,y: np.array_equal(x,y,equal_nan=True) if (x.dtype.kind in 'fc' and y.dtype.kind in 'fc') else np.array_equal(x,y); HORS=('lectures','lect_n','lect_ilots','lect_coherence','lect_accord','lect_resserrement','lect_rythmes','cout_geste')
    for i in range(0,len(a)-1,2):
        A=np.load(a[i]); B=np.load(a[i+1]); com=[k for k in A.files if k in B.files and k not in HORS]; dif=[k for k in com if not eq(np.asarray(A[k]),np.asarray(B[k]))]
        dit(f"{os.path.basename(a[i])} (interrupteur {'allume' if bool(A['lectures']) else 'eteint'}) identique au bit pres a {os.path.basename(a[i+1])} sur {len(com)} champs", not dif)
print('TOUT PASSE' if ok else 'ECHEC')
