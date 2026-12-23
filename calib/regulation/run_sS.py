"""Banc des trois scores locaux a travers S : capture BRUTE, toute l'analyse se fait hors ligne (an_sS.py).
Memoire mure, repos jusqu'a t = 200, puis de 200 a 260 : rien (temoin), un foyer calme, un foyer epuisant ou un
trouble global ; silence ensuite jusqu'a 300.
Le moteur n'est pas modifie. Quatre fonctions de dynamics sont enveloppees pour LIRE ce qu'elles voient passer :
  compute_S (les poids de S a ce pas), _echelle_attention (l'echelle native du filtre erreur), update_self_memory
  (la memoire longue), cherished_context (l'entree par voix, et le lieu rappele).
GAMMA_FIXE=<valeur> : gamma tenu a cette valeur (l'explorateur tourne, sa valeur n'est pas suivie).
usage: [GAMMA_FIXE=0.1] run_sS.py <nom> <repos|calme|epuisant|trouble> [seed]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations, dynamics
name, cond = sys.argv[1], sys.argv[2]; seed=int(sys.argv[3]) if len(sys.argv)>3 else 12345
N=100; T=int(os.environ.get('T_RUN',300)); T0,T1=200.0,260.0
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if cond in('calme','epuisant'): cfg['context']['foyers']=[{'center':50,'width':6,'gain':0.5,'t0':T0,'t1':T1}]
rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In; bump=np.exp(-0.5*((np.arange(N)-50)/6.0)**2)
def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
    base=_o(t,c,state,history,dt); v=np.full(N,float(base))
    if cond=='epuisant' and T0<=t<T1: v=v+rng.normal(0.0,1.5,N)*bump
    if cond=='trouble' and T0<=t<T1: v=v+rng.normal(0.0,0.6,N)
    return v
perturbations.compute_In=patched
C={'W':[], 'Al':[], 'In':[], 'rc':[], 'ech':None, 'mem':None, 'ch':None, 'in':None}
_ech=dynamics._echelle_attention
def ech(err, *a, **k):
    r=_ech(err, *a, **k); C['ech']=np.asarray(r,dtype=float).copy(); return r
dynamics._echelle_attention=ech
_mem=dynamics.update_self_memory
def mem(m, *a, **k):
    C['mem']=m; return _mem(m, *a, **k)
dynamics.update_self_memory=mem
_ctx=dynamics.cherished_context
def ctx(st, In_t, *a, **k):
    C['ch']=st; C['in']=np.asarray(In_t,dtype=float).copy(); return _ctx(st, In_t, *a, **k)
dynamics.cherished_context=ctx
_cS=dynamics.compute_S
def capte(t, An, fn, phi, ph, conf, **k):
    if 'perception_weights' not in conf: return _cS(t, An, fn, phi, ph, conf, **k)      # appels internes (mode simple)
    r=_cS(t, An, fn, phi, ph, conf, **k); w=conf.get('perception_weights')
    C['W'].append(C['ech'].copy() if isinstance(w,str) else (np.ones(N) if w is None else np.asarray(w,dtype=float).copy()))
    m=C['mem']; C['Al'].append(np.asarray(m['A_l'],dtype=float).copy() if m is not None and m.get('born') else np.full(N,np.nan))
    C['In'].append(C['in'].copy() if C['in'] is not None else np.full(N,np.nan))
    rc=np.zeros(N,dtype=bool); ch=C['ch']
    if ch is not None and ch.get('recall_comp') is not None: rc[np.asarray(ch['recall_comp'])]=True
    C['rc'].append(rc); return r
dynamics.compute_S=capte
GF=os.environ.get('GAMMA_FIXE')                      # temoin : gamma tenu a une valeur, du premier au dernier pas
if GF is not None:
    _g=dynamics.compute_gamma_adaptive_aware
    def tenu(*a, **k):
        g, regime, journal = _g(*a, **k); return float(GF), regime, journal      # l'explorateur tourne (meme tirage aleatoire), sa valeur n'est pas suivie
    dynamics.compute_gamma_adaptive_aware=tenu
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; n=len(H)
V=lambda k: np.array([np.asarray(h[k],dtype=float) if h.get(k) is not None else np.full(N,np.nan) for h in H],dtype=np.float32)
g=lambda k: np.array([float(h[k]) if isinstance(h.get(k),(int,float,np.floating,np.integer,bool,np.bool_)) else np.nan for h in H],dtype=float)
f32=lambda L: np.asarray(L,dtype=np.float32)
assert len(C['W'])==n, (len(C['W']), n)
out=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
np.savez_compressed(out+f'/sS_{name}.npz', t=g('t'), A=V('An'), O=V('O'), E=V('E'), F=V('fn'), s=V('attention_s'), ctx=V('attention_ctx'), m=V('attention_m'),
    W=f32(C['W']), Al=f32(C['Al']), In=f32(C['In']), rc=np.asarray(C['rc'],dtype=bool), filtre=np.array([str(h.get('perception_filter','?')) for h in H]),
    effort=g('effort(t)'), act_ref=g('activite_ref'), act_rel=g('activite_rel'), fluid=g('fluidity'), err=g('mean_abs_error'), disp=g('dispersion_norm'),
    gamma=g('gamma'), G_arch=np.array([str(h.get('G_arch_used','?')) for h in H]), m_max=g('attention_m_max'), silence=g('attention_silence'), rappel=g('attention_rappel'), porte=g('attention_porte'), w=g('attention_w'), etat=g('attention_rappel_etat'),
    T0=T0, T1=T1, dt=float(cfg['system']['dt']), cond=cond, seed=seed)
print('DONE',name,cond,seed,'pas',n)
