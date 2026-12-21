"""Etape 2 : G branche sur la lecture propre (x_s, sa propre lecture du present), temoin G = 0, deux pans.
Memoire mure : repos jusqu'a t = 150, puis de 150 a 210 un trouble global, un foyer epuisant ou un foyer calme.
usage: [ZONE=2] run_g2.py <nom> <ref|G0|Gs> <trouble|epuisant|calme> [seed] [gain] [pas_min] [T]   (ZONE : zone morte, en multiples du fremissement habituel de la voix ; 0 = sans)
Demande le drapeau regulation.G_input = 'surprise' dans simulate.py (patch drapeau_G_surprise.patch)."""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations, dynamics, metrics
name, bras, cond = sys.argv[1:4]; seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345
gain=float(sys.argv[5]) if len(sys.argv)>5 else 1.0; pas=int(sys.argv[6]) if len(sys.argv)>6 else 5
zone=float(os.environ.get('ZONE','0'))
N=100; T0,T1=150.0,210.0; T=int(sys.argv[7]) if len(sys.argv)>7 else (280 if cond=='calme' else 250)
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if bras=='G0': dynamics.evaluate_G_adaptive_aware=lambda e,g,p: 0.0
if bras=='Gs': cfg['regulation'].update({'G_input':'surprise','G_input_gain':gain,'G_input_pas_min':pas,'G_input_zone':zone})
if cond in('calme','epuisant'): cfg['context']['foyers']=[{'center':50,'width':6,'gain':0.5,'t0':T0,'t1':T1}]
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In; bump=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='epuisant' and T0<=t<T1: v=v+rng.normal(0.0,1.5,N)*bump
    if cond=='trouble' and T0<=t<T1: v=v+rng.normal(0.0,0.6,N)
    return v
perturbations.compute_In=patched
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; g=lambda k: np.array([h.get(k,np.nan) if isinstance(h.get(k,np.nan),(int,float,np.floating)) else np.nan for h in H],dtype=float)
cols={'t':'t','disp':'dispersion_norm','act':'activite_rel','fluid':'fluidity','err':'mean_abs_error','mu':'mu_Rloc(t)','m_max':'attention_m_max','silence':'attention_silence','rappel':'attention_rappel','porte':'attention_porte','garde':'attention_garde','part':'attention_salient_share','gamma':'gamma','resil':'resilience_score'}
np.savez(os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))+f'/g2_{name}.npz', A=np.array(res['An_history']), O=np.array(res['On_history']), E=np.array(res['En_history']), F=np.array(res['fn_history']),
  filt=np.array([str(h.get('perception_filter','?')) for h in H]), Garch=np.array([str(h.get('G_arch_used','?')) for h in H]), **{k:g(v) for k,v in cols.items()})
print('DONE',name)
