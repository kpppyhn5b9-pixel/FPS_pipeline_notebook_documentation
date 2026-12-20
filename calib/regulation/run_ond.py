"""D'ou vient l'ondulation de l'amplitude ? La tolerance de l'enveloppe (enveloppe.sigma_mode, sigma_rel_k).
usage: run_ond.py <nom> <k|statique> [seed] [T]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init
name, mode = sys.argv[1], sys.argv[2]; seed=int(sys.argv[3]) if len(sys.argv)>3 else 12345; T=int(sys.argv[4]) if len(sys.argv)>4 else 150
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if mode=='statique': cfg['enveloppe']['sigma_mode']='static'
else: cfg['enveloppe']['sigma_rel_k']=float(mode)
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; g=lambda k: np.array([h.get(k,np.nan) if isinstance(h.get(k,np.nan),(int,float,np.floating)) else np.nan for h in H],dtype=float)
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/ond_{name}.npz', A=np.array(res['An_history']), O=np.array(res['On_history']), E=np.array(res['En_history']), F=np.array(res['fn_history']),
         t=g('t'), disp=g('dispersion_norm'), err=g('mean_abs_error'), fluid=g('fluidity'), act=g('activite_rel'), mu=g('mu_Rloc(t)'), innov=g('innovation_cjs'))
print('DONE',name)
