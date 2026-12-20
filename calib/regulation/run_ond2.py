"""Le fremissement sert-il a l'attention et a la memoire ? Foyer calme ou epuisant en 50 (t = 60 a 130), puis silence.
usage: run_ond2.py <nom> <k|statique> <calme|epuisant> [seed]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations
name, mode, cond = sys.argv[1:4]; seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345; N=100; T=230
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if mode=='statique': cfg['enveloppe']['sigma_mode']='static'
else: cfg['enveloppe']['sigma_rel_k']=float(mode)
cfg['context']['foyers']=[{'center':50,'width':6,'gain':0.5,'t0':60,'t1':130}]
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In; bump=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='epuisant' and 60.0<=t<130.0: v=v+rng.normal(0.0,1.5,N)*bump
    return v
perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; g=lambda k: np.array([h.get(k,np.nan) if isinstance(h.get(k,np.nan),(int,float,np.floating)) else np.nan for h in H],dtype=float)
cols={'t':'t','disp':'dispersion_norm','act':'activite_rel','m_max':'attention_m_max','silence':'attention_silence','rappel':'attention_rappel','porte':'attention_porte','garde':'attention_garde','part':'attention_salient_share','surp':'surprise_mean','audib':'attention_audibility'}
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/att_{name}.npz', A=np.array(res['An_history']), F=np.array(res['fn_history']), **{k:g(v) for k,v in cols.items()})
print('DONE',name)
