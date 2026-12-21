"""La reference de repos de l'activite : memoire mure, foyer calme ou epuisant en 50 de t = 150 a 210, puis silence.
usage: [ACT_REF=stable] run_ref.py <nom> <k|statique> <calme|epuisant|repos> [seed] [T]
ACT_REF=stable demande le drapeau activite.ref_mode du patch drapeau_reference_activite.patch."""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations
name, mode, cond = sys.argv[1:4]; seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345; N=100; T=int(sys.argv[5]) if len(sys.argv)>5 else 280; T0,T1=150.0,210.0
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if mode=='statique': cfg['enveloppe']['sigma_mode']='static'
else: cfg['enveloppe']['sigma_rel_k']=float(mode)
if os.environ.get('ACT_REF'): cfg.setdefault('activite',{})['ref_mode']=os.environ['ACT_REF']
if cond in('calme','epuisant'): cfg['context']['foyers']=[{'center':50,'width':6,'gain':0.5,'t0':T0,'t1':T1}]
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In; bump=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='epuisant' and T0<=t<T1: v=v+rng.normal(0.0,1.5,N)*bump
    return v
perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; g=lambda k: np.array([h.get(k,np.nan) if isinstance(h.get(k,np.nan),(int,float,np.floating)) else np.nan for h in H],dtype=float)
cols={'t':'t','effort':'effort(t)','act':'activite_rel','aref':'activite_ref','disp':'dispersion_norm','m_max':'attention_m_max','silence':'attention_silence','rappel':'attention_rappel','porte':'attention_porte','garde':'attention_garde','part':'attention_salient_share'}
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/ref_{name}.npz', F=np.array(res['fn_history']), **{k:g(v) for k,v in cols.items()})
print('DONE',name)
