import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init
name=sys.argv[1]; dtv=float(sys.argv[2]); T=int(sys.argv[3]); seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed; cfg['system']['dt']=dtv
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
buf=io.StringIO()
with contextlib.redirect_stdout(buf): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; g=lambda k: np.array([h.get(k,np.nan) if isinstance(h.get(k,np.nan),(int,float,np.floating)) else np.nan for h in H],dtype=float)
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/dt_{name}.npz', A=np.array(res['An_history']), F=np.array(res['fn_history']), O=np.array(res['On_history']), t=g('t'), disp=g('dispersion_norm'), err=g('mean_abs_error'), fluid=g('fluidity'), mu=g('mu_Rloc(t)'))
print('DONE',name,len(H),'pas ; avertissements/erreurs dans la sortie :',sum(1 for l in buf.getvalue().splitlines() if 'Erreur' in l or 'rreur ' in l))
