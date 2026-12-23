"""Temoin de regulation : G livre contre G force a zero, au repos et sous trouble (bruit d'entree 80-110)."""
import sys, os, json, io, contextlib, tempfile, shutil, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations, dynamics
name, variant, cond = sys.argv[1], sys.argv[2], sys.argv[3]
T=170; N=100; seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345
cfg=json.load(open(os.path.join(ROOT,'config.json')))
cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if variant=='G0':
    dynamics.evaluate_G_adaptive_aware=lambda e,g,p: 0.0
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='trouble' and 80.0<=t<110.0: v=v+rng.normal(0.0,0.6,N)
    return v
perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp)
json.dump(cfg,open('cfg.json','w'))
import random; np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()):
    res=simulate.run_fps_simulation(c,st,lg,False)
import glob, pandas as pd
csv=[f for f in glob.glob('logs/run_*.csv')][0]; d=pd.read_csv(csv)
os.chdir(cwd)
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/{name}.npz', A=np.array(res['An_history']), O=np.array(res['On_history']), E=np.array(res['En_history']), F=np.array(res['fn_history']),
         err=d['mean_abs_error'].values, disp=d['dispersion_norm'].values, act=d['activite_rel'].values, gamma=d['gamma'].values, t=d['t'].values, G=d['G_arch_used'].values.astype(str))
shutil.rmtree(tmp,ignore_errors=True); print('DONE',name)
