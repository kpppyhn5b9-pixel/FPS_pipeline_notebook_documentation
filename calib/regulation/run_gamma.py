"""Gamma a-t-il une prise sur les scores ? usage: run_gamma.py <nom> <libre|valeur> [seed] [T]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, dynamics, metrics, perturbations
name, mode = sys.argv[1], sys.argv[2]
seed=int(sys.argv[3]) if len(sys.argv)>3 else 12345; T=int(sys.argv[4]) if len(sys.argv)>4 else 120
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
_orig=dynamics.compute_gamma_adaptive_aware; trace=[]
TROUBLE=len(sys.argv)>5 and sys.argv[5]=='trouble'
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(100,float(base))
    if 80.0<=t<110.0: v=v+rng.normal(0.0,0.6,100)
    return v
if TROUBLE: perturbations.compute_In=patched
def wrapped(*a, **k):
    g, regime, journal = _orig(*a, **k)
    t=a[0]; history=a[2]
    if mode=='libre':
        if len(history)>=50:
            gc=history[-1].get('gamma',1.0)
            allg=set(round(x,1) for x in np.linspace(0.1,1.0,10)); archs={'tanh','resonance','spiral_log','adaptive'}
            tested=set(journal['coupled_states'].keys())
            unt=[(x,ar) for x in allg for ar in archs if (x,ar) not in tested]
            cand=[(x,ar) for x,ar in unt if abs(x-gc)<0.3]
            trace.append((t, float(g), regime, len(tested), len(unt), cand[0][0] if cand else None, cand[0][1] if cand else None))
        return g, regime, journal
    return float(mode), regime, journal
dynamics.compute_gamma_adaptive_aware=wrapped
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; dt=0.1; W=metrics.reference_window(c,dt)
rows=[]; raws=[]
lo,hi=(85,111) if TROUBLE else (40,10**6)
for i in range(int(lo/dt), min(len(H),int(hi/dt)), int(5/dt)):
    raw=metrics.compute_reference_metrics(H[i-W:i], dt, signal='O', N=100); sc=metrics.score_reference_metrics(raw)
    rows.append(sc); raws.append(raw)
keys=list(rows[0].keys())
out={'scores':{k:float(np.mean([r[k] for r in rows])) for k in keys}, 'raw':{k:float(np.nanmean([float(r[k]) for r in raws if r.get(k) is not None])) for k in raws[0].keys() if isinstance(raws[0][k],(int,float,np.floating))},
     'gamma_mean':float(np.mean([h.get('gamma',np.nan) for h in H[400:]])), 'fn_mean':float(np.mean(np.array(res['fn_history'])[400:])), 'G':{k:int(v) for k,v in zip(*np.unique([h.get('G_arch_used','?') for h in H[400:]],return_counts=True))}}
if trace:
    out['trace_debut']=trace[:6]; out['trace_fin']=trace[-3:]
    out['testes_final']=sorted([list(map(str,k)) for k in res['gamma_journal']['coupled_states'].keys()]) if res.get('gamma_journal') else None
json.dump(out,open(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/gamma_{name}.json','w'),indent=1,default=str); print('DONE',name)
