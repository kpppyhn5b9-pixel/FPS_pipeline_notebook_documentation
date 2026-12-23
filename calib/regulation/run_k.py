"""Le tempo d'ecoute : le meme texte (l'entree par token d'une ecoute enregistree, source modele) a plusieurs k,
k = nombre de pas par token. Capture brute, moteur intact (memes enveloppes de lecture que run_sS.py).
Le texte commence a t = 100 (la reference de repos du moteur, 40-60, est prise au repos), silence de 60 u.t. ensuite.
  K=<entier>                 : k fixe (le banc d'ecoute d'aujourd'hui)
  K=auto  KMIN= KMAX= SEUIL= : ECRIT, JAMAIS LANCE (la surprise ne retombe pas a l echelle d un token : an_k.py).
                               k decide : token suivant quand la surprise du choeur est retombee sous SEUIL x son
                               niveau de repos (lu sur t = 60-100), jamais avant KMIN pas, au plus tard a KMAX pas
usage: K=12 [NTOK=200] run_k.py <nom> [seed]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations, dynamics
name=sys.argv[1]; seed=int(sys.argv[2]) if len(sys.argv)>2 else 12345
SRC=os.environ.get('SOURCE', os.path.join(ROOT,'calib','attention_sources','ecoute_modele_ATTENTION_soutien_k12_d0_12345.npz'))
NTOK=int(os.environ.get('NTOK',200)); I_tok=np.load(SRC,allow_pickle=True)['I_tok'][:NTOK].astype(float); NTOK,N=I_tok.shape
K=os.environ.get('K','12'); auto=(K=='auto'); KMIN=int(os.environ.get('KMIN',2)); KMAX=int(os.environ.get('KMAX',32)); SEUIL=float(os.environ.get('SEUIL',1.0))
T_DEB=100.0; SIL=float(os.environ.get('SILENCE',60.0)); dt=0.1
T=int(np.ceil(T_DEB+NTOK*(KMAX if auto else int(K))*dt+SIL))
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed; cfg['system']['N']=N
cfg['system']['input']['perturbations']=[{'type':'none','amplitude':0.0,'t0':0.0,'weight':1.0}]
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}; cfg['context']={'foyers':[]}
P={'i':-1,'depuis':0,'repos':None,'fin':None}            # le pointeur de token, les pas depuis son arrivee, la surprise de repos
_in0=perturbations.compute_In
def patched(t,c,state=None,history=None,dt_=dt,_o=_in0):
    base=_o(t,c,state,history,dt_); v=np.full(N,float(base))
    if t < T_DEB-1e-9 or P['fin'] is not None: return v
    if not auto: i=int(round((t-T_DEB)/dt_))//int(K)
    else:
        if P['repos'] is None:
            s=[h.get('surprise_mean') for h in history if 60.0<=h['t']<T_DEB and h.get('surprise_mean') is not None]; P['repos']=float(np.mean(s)) if s else 0.0
        i=P['i']; sur=history[-1].get('surprise_mean') if history else None
        pret = (sur is not None) and (sur <= SEUIL*P['repos'])
        if i < 0 or P['depuis'] >= KMAX or (P['depuis'] >= KMIN and pret): i=i+1; P['depuis']=0
        P['depuis']+=1
    if i >= NTOK: P['fin']=t; P['i']=NTOK; return v
    P['i']=i; return v+I_tok[i]
perturbations.compute_In=patched
C={'W':[], 'Al':[], 'rc':[], 'tok':[], 'ech':None, 'mem':None, 'ch':None}
_ech=dynamics._echelle_attention
def ech(err,*a,**k):
    r=_ech(err,*a,**k); C['ech']=np.asarray(r,dtype=float).copy(); return r
dynamics._echelle_attention=ech
_mem=dynamics.update_self_memory
def mem(m,*a,**k):
    C['mem']=m; return _mem(m,*a,**k)
dynamics.update_self_memory=mem
_ctx=dynamics.cherished_context
def ctx(st,In_t,*a,**k):
    C['ch']=st; return _ctx(st,In_t,*a,**k)
dynamics.cherished_context=ctx
_cS=dynamics.compute_S
def capte(t,An,fn,phi,ph,conf,**k):
    if 'perception_weights' not in conf: return _cS(t,An,fn,phi,ph,conf,**k)
    r=_cS(t,An,fn,phi,ph,conf,**k); w=conf.get('perception_weights')
    C['W'].append(C['ech'].copy() if isinstance(w,str) else (np.ones(N) if w is None else np.asarray(w,dtype=float).copy()))
    m=C['mem']; C['Al'].append(np.asarray(m['A_l'],dtype=float).copy() if m is not None and m.get('born') else np.full(N,np.nan))
    rc=np.zeros(N,dtype=bool); ch=C['ch']
    if ch is not None and ch.get('recall_comp') is not None: rc[np.asarray(ch['recall_comp'])]=True
    C['rc'].append(rc); C['tok'].append(P['i'] if (P['i']>=0 and P['fin'] is None and t>=T_DEB-1e-9) else -1); return r
dynamics.compute_S=capte
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; n=len(H)
V=lambda k: np.array([np.asarray(h[k],dtype=float) if h.get(k) is not None else np.full(N,np.nan) for h in H],dtype=np.float32)
g=lambda k: np.array([float(h[k]) if isinstance(h.get(k),(int,float,np.floating,np.integer,bool,np.bool_)) else np.nan for h in H],dtype=float)
f32=lambda L: np.asarray(L,dtype=np.float32); assert len(C['W'])==n, (len(C['W']), n)
out=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
np.savez_compressed(out+f'/k_{name}.npz', t=g('t'), tok=np.asarray(C['tok'],dtype=int), A=V('An'), O=V('O'), E=V('E'), F=V('fn'), s=V('attention_s'), ctx=V('attention_ctx'), m=V('attention_m'),
    W=f32(C['W']), Al=f32(C['Al']), rc=np.asarray(C['rc'],dtype=bool), filtre=np.array([str(h.get('perception_filter','?')) for h in H]),
    effort=g('effort(t)'), act_ref=g('activite_ref'), act_rel=g('activite_rel'), fluid=g('fluidity'), err=g('mean_abs_error'), disp=g('dispersion_norm'), surprise=g('surprise_mean'),
    gamma=g('gamma'), m_max=g('attention_m_max'), silence=g('attention_silence'), rappel=g('attention_rappel'), porte=g('attention_porte'), w=g('attention_w'), etat=g('attention_rappel_etat'),
    part=g('attention_part_saillante'), T_DEB=T_DEB, fin=(P['fin'] if P['fin'] is not None else np.nan), dt=dt, K=K, KMIN=KMIN, KMAX=KMAX, SEUIL=SEUIL, NTOK=NTOK, seed=seed)
print('DONE',name,'K',K,'seed',seed,'pas',n,'fin du texte',P['fin'])
