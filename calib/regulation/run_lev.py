"""Quels leviers bougent les scores ? usage: run_lev.py <nom> <gamma: valeur|sin20|sin2|jit> <G: libre|valeur> <repos|trouble> [seed] [T]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, dynamics, metrics, perturbations
name, gmode, Gmode, cond = sys.argv[1:5]
seed=int(sys.argv[5]) if len(sys.argv)>5 else 12345; T=int(sys.argv[6]) if len(sys.argv)>6 else 120
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
_orig=dynamics.compute_gamma_adaptive_aware; prng=np.random.default_rng(seed+5)
def gval(t):
    if gmode=='sin20': return 0.5+0.4*np.sin(2*np.pi*t/20.0)
    if gmode=='sin2':  return 0.5+0.4*np.sin(2*np.pi*t/2.0)
    if gmode=='jit':   return float(np.clip(0.5+0.2*prng.standard_normal(),0.1,1.0))
    return float(gmode)
def wrapped(*a, **k):
    g, regime, journal = _orig(*a, **k); return gval(a[0]), regime, journal
dynamics.compute_gamma_adaptive_aware=wrapped
if Gmode!='libre':
    gc=float(Gmode); dynamics.evaluate_G_adaptive_aware=lambda e,g,p: gc
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(100,float(base))
    if 80.0<=t<110.0: v=v+rng.normal(0.0,float(os.environ.get('SD','0.6')),100)
    return v
if cond=='trouble': perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; dt=0.1; W=metrics.reference_window(c,dt); out={}
lo,hi=(85,111) if cond=='trouble' else (40,10**6)
for sig in ('O','S'):
    rows=[]; raws=[]
    for i in range(int(lo/dt), min(len(H),int(hi/dt)), int(5/dt)):
        raw=metrics.compute_reference_metrics(H[i-W:i], dt, signal=sig, N=100); rows.append(metrics.score_reference_metrics(raw)); raws.append(raw)
    out['scores_'+sig]={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out['raw_'+sig]={k:float(np.nanmean([float(r[k]) for r in raws if r.get(k) is not None])) for k in raws[0] if isinstance(raws[0][k],(int,float,np.floating))}
A=np.array(res['An_history']); F=np.array(res['fn_history'])
out['A_mean']=float(A[int(lo/dt):min(len(A),int(hi/dt)) if cond=='trouble' else None].mean()); out['f_mean']=float(F[400:].mean())
json.dump(out,open(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/lev_{name}.json','w'),indent=1); print('DONE',name)
