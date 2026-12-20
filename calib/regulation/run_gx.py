"""Banc G sur la surprise d'enveloppe. usage: run_gx.py <nom> <ref|G0|Gx|Gx3> <trouble|foyer> [seed]"""
import sys, os, json, io, contextlib, tempfile, shutil, glob, random, numpy as np, pandas as pd
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations, dynamics
name, variant, cond = sys.argv[1], sys.argv[2], sys.argv[3]
seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345; N=100
T=170 if cond=='trouble' else 230
cfg=json.load(open(os.path.join(ROOT,'config.json')))
cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if variant=='G0': dynamics.evaluate_G_adaptive_aware=lambda e,g,p: 0.0
if variant=='Gm8': dynamics.evaluate_G_adaptive_aware=lambda e,g,p: -0.8
if variant in('Gx','Gx3'):
    cfg['regulation']['G_input']='enveloppe'; cfg['regulation']['G_input_gain']=3.0 if variant=='Gx3' else 1.0
if os.environ.get('K0'): cfg['attention']['K0']=float(os.environ['K0'])
if os.environ.get('GAMMA'):
    _g=float(os.environ['GAMMA']); _o=dynamics.compute_gamma_adaptive_aware
    def _w(*a,**k):
        g,r,j=_o(*a,**k); return _g,r,j
    dynamics.compute_gamma_adaptive_aware=_w
if cond=='foyer': cfg['context']['foyers']=[{'center':50,'width':6,'gain':0.5,'t0':60,'t1':130}]
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='trouble' and 80.0<=t<110.0: v=v+rng.normal(0.0,0.6,N)
    return v
EP=float(os.environ.get('EPUISANT','0'))
if EP>0:
    _bump=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)
    def patched_ep(t,c,state=None,history=None,dt=0.05,_o=_in0):
        base=_o(t,c,state,history,dt); v=np.full(N,float(base))
        if 60.0<=t<130.0: v=v+rng.normal(0.0,EP,N)*_bump
        return v
    perturbations.compute_In=patched_ep
if cond=='trouble': perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
d=pd.read_csv(glob.glob('logs/run_*.csv')[0]); os.chdir(cwd)
cols=['t','mean_abs_error','dispersion_norm','activite_rel','gamma','fluidity','mu_Rloc(t)','attention_garde','attention_m_max','attention_silence','attention_rappel','attention_porte','attention_salient_share','attention_rappel_etat','resilience_score','innovation_cjs']
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/{name}.npz', A=np.array(res['An_history']), O=np.array(res['On_history']), F=np.array(res['fn_history']), G=d['G_arch_used'].values.astype(str), **{k.replace('(t)','').replace('(','').replace(')',''):d[k].values for k in cols})
shutil.rmtree(tmp,ignore_errors=True); print('DONE',name)
