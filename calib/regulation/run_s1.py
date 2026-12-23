"""Etape 1 (observation pure) : garder de quoi recalculer les scores locaux vus a travers S.
usage: run_s1.py <nom> <calme|epuisant|trouble> [seed] [sd]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations
name, cond = sys.argv[1], sys.argv[2]; seed=int(sys.argv[3]) if len(sys.argv)>3 else 12345; sd=float(sys.argv[4]) if len(sys.argv)>4 else (1.5 if cond=='epuisant' else 0.6)
N=100; T=170
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if cond in('calme','epuisant'): cfg['context']['foyers']=[{'center':50,'width':6,'gain':0.5,'t0':60,'t1':130}]
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In; bump=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='epuisant' and 60.0<=t<130.0: v=v+rng.normal(0.0,sd,N)*bump
    if cond=='trouble' and 60.0<=t<130.0: v=v+rng.normal(0.0,sd,N)
    return v
perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']
g=lambda k: np.array([h.get(k,np.nan) if isinstance(h.get(k,np.nan),(int,float,np.floating)) else np.nan for h in H],dtype=float)
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/s1_{name}.npz', A=np.array(res['An_history']), O=np.array(res['On_history']), E=np.array(res['En_history']), F=np.array(res['fn_history']),
  t=g('t'), filt=np.array([str(h.get('perception_filter','?')) for h in H]), err=g('mean_abs_error'), fluid=g('fluidity'), act=g('activite_rel'), disp=g('dispersion_norm'), effort=g('effort(t)'))
print('DONE',name, 'filtres vus :', {k:int(v) for k,v in zip(*np.unique([str(h.get('perception_filter','?')) for h in H],return_counts=True))})
