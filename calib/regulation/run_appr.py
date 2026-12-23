"""γ apprend son tempo de silence en silence (banc, moteur intact).
Une seule longue ecoute : repos jusqu'a t = 100, puis des cycles « texte de D_TEXT u.t. puis silence de D_SIL u.t. ».
A chaque cycle elle lit la SUITE du texte (les sources sont mises bout a bout), a k pas par token.
A la fin de chaque silence, une seule lecture decide du tempo du cycle suivant :
    le rappel a-t-il commence dans le premier tiers du silence et, une fois commence, tenu jusqu'au bout
    (>= SEUIL de sa duree) ?
    MODE=appr : si non, un pas plus lentement (k + 1) ; si oui, essayer un pas plus vite (k - 1). Un pas par silence.
    MODE=fixe : k ne change pas (temoin, et essai de la marge : K0 = plancher x (1 + marge)).
Le moteur n'est pas modifie : la fonction d'entree lit l'history que le moteur lui passe deja.
usage: K0=6 MODE=appr CYC=8 SOURCES=a.npz,b.npz run_appr.py <nom> [seed]"""
import sys, os, json, io, contextlib, tempfile, shutil, random, time, numpy as np
import gc; gc.disable()   # le ramasse-miettes cyclique ralentit le run a mesure que l'history grandit ; il ne change aucun resultat
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, perturbations
import metrics
if os.environ.get('RAPIDE','1')=='1':
    # metrics.activity_level relit TOUT l'historique d'effort a chaque pas (boucle Python), ce qui rend les longs runs
    # quadratiques. Ici : la meme valeur (mediane des `window` derniers efforts finis, None s'il y en a moins), lue
    # depuis la fin. Neutralite verifiee au bit pres contre RAPIDE=0 (voir README).
    def _niveau(effort_history, window):
        window=max(1,int(window)); vals=[]
        for v in reversed(effort_history):
            if v is not None and np.isfinite(v):
                vals.append(float(v))
                if len(vals)==window: break
        return float(np.median(vals[::-1])) if len(vals)==window else None
    metrics.activity_level=_niveau
name=sys.argv[1]; seed=int(sys.argv[2]) if len(sys.argv)>2 else 12345
S=os.path.join(ROOT,'calib','attention_sources')
SOURCES=os.environ.get('SOURCES', ','.join([S+'/ecoute_modele_ATTENTION_soutien_k12_d0_12345.npz', S+'/ecoute_modele_ATTENTION_enquetes_gepetto_k12_d0_12345.npz'])).split(',')
I_tok=np.concatenate([np.load(f,allow_pickle=True)['I_tok'].astype(float) for f in SOURCES],axis=0); NTOK,N=I_tok.shape
K0=int(os.environ.get('K0',6)); MODE=os.environ.get('MODE','appr'); CYC=int(os.environ.get('CYC',8)); SEUIL=float(os.environ.get('SEUIL',0.95))
D_TEXT=float(os.environ.get('D_TEXT',240.0)); D_SIL=float(os.environ.get('D_SIL',60.0)); KMIN=int(os.environ.get('KMIN',2)); KMAX=int(os.environ.get('KMAX',40))
T_DEB=100.0; dt=0.1; T=int(np.ceil(T_DEB+CYC*(D_TEXT+D_SIL)+1))
out=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); journal=open(out+f'/appr_{name}.log','w'); t_mur=time.time()
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed; cfg['system']['N']=N
cfg['system']['input']['perturbations']=[{'type':'none','amplitude':0.0,'t0':0.0,'weight':1.0}]
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}; cfg['context']={'foyers':[]}
P={'phase':'repos','cyc':0,'k':K0,'p0':0,'i':-1,'t0':None,'h0':0,'pas':0,'cycles':[],'m_fin':[],'cour':None}
PAS={'phase':[], 'cyc':[], 'k':[], 'tok':[]}
fini=lambda x: x is not None and isinstance(x,(int,float,np.floating,np.integer)) and np.isfinite(x)
def fin_texte(H):
    W=H[P['h0']:]; m=np.nan_to_num(np.asarray(W[-1].get('attention_m') if W[-1].get('attention_m') is not None else np.zeros(N),dtype=float))
    ctx=[np.nan_to_num(np.asarray(h['attention_ctx'],dtype=float)).sum() if h.get('attention_ctx') is not None else 0.0 for h in W]
    g=lambda key: float(np.nanmean([h[key] for h in W if fini(h.get(key))])) if any(fini(h.get(key)) for h in W) else float('nan')
    P['cour']=dict(cyc=P['cyc'], k=P['k'], tok0=P['p0'], tok1=P['i'], ilot=100*float(np.mean(np.asarray(ctx)>0)), v1=int((m>0.1).sum()), v3=int((m>0.3).sum()), m_max=float(m.max()), w=g('attention_w'), act=g('activite_rel'))
    P['m_fin'].append(m)
def fin_silence(H):
    W=H[P['h0']:]; r=np.array([fini(h.get('attention_rappel')) for h in W],dtype=bool); c=P['cour']
    if r.any():
        i1=int(np.argmax(r)); tenue=float(np.mean(r[i1:])); delai=i1*dt; rep=int(np.sum(np.diff(r.astype(int))==1)+(1 if r[0] else 0)); lieu=float(np.nanmedian([h['attention_rappel'] for h,x in zip(W,r) if x]))
    else: tenue,delai,rep,lieu=0.0,float('nan'),0,float('nan')
    tenu=bool(r.any() and delai<=D_SIL/3.0 and tenue>=SEUIL); c.update(part=100*float(np.mean(r)), tenue=100*tenue, delai=delai, reprises=rep, lieu=lieu, tenu=tenu)
    k=P['k']; kn=k if MODE=='fixe' else (max(KMIN,k-1) if tenu else min(KMAX,k+1)); c['k_suivant']=kn; P['cycles'].append(c)
    journal.write(f"cycle {c['cyc']+1:2d} | k = {k:2d} | tokens {c['tok0']:4d}-{c['tok1']:4d} | quelque chose reste {c['ilot']:3.0f} % | cheri {c['v1']:2d} ; {c['v3']:2d} | m max {c['m_max']:.2f} | rappel : commence a {delai:4.1f}, tient {100*tenue:3.0f} %, {rep} reprise(s), lieu {lieu:.0f} | {'TENU' if tenu else 'pas tenu'} -> k = {kn} | {time.time()-t_mur:5.0f} s\n"); journal.flush()
    P['k']=kn
_in0=perturbations.compute_In
def entree(t,c,state=None,history=None,dt_=dt,_o=_in0):
    base=_o(t,c,state,history,dt_); v=np.full(N,float(base)); H=history if history is not None else []
    P['pas']+=1
    if P['pas']%5000==0: journal.write(f"   ... pas {P['pas']}, t = {t:.0f}, {time.time()-t_mur:.0f} s\n"); journal.flush()
    if P['phase']=='repos' and t>=T_DEB-1e-9: P.update(phase='texte',t0=t,h0=len(H))
    if P['phase']=='silence' and t-P['t0']>=D_SIL-1e-9:
        fin_silence(H); P['cyc']+=1; P['p0']=P['i']+1
        P.update(phase=('texte' if P['cyc']<CYC and P['p0']<NTOK else 'fin'), t0=t, h0=len(H))
    if P['phase']=='texte':
        if t-P['t0']>=D_TEXT-1e-9: fin_texte(H); P.update(phase='silence',t0=t,h0=len(H))
        else:
            i=P['p0']+int(round((t-P['t0'])/dt_))//P['k']
            if i>=NTOK: fin_texte(H); P.update(phase='silence',t0=t,h0=len(H))
            else: P['i']=i; v=v+I_tok[i]
    PAS['phase'].append({'repos':0,'texte':1,'silence':2,'fin':3}[P['phase']]); PAS['cyc'].append(P['cyc']); PAS['k'].append(P['k']); PAS['tok'].append(P['i'] if P['phase']=='texte' else -1)
    return v
perturbations.compute_In=entree
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; n=len(H)
g=lambda k: np.array([float(h[k]) if fini(h.get(k)) else np.nan for h in H],dtype=float)
cy=P['cycles']; col=lambda key: np.array([x[key] for x in cy],dtype=float)
np.savez_compressed(out+f'/appr_{name}.npz', t=g('t'), phase=np.asarray(PAS['phase'][:n]), cyc=np.asarray(PAS['cyc'][:n]), k_pas=np.asarray(PAS['k'][:n]), tok=np.asarray(PAS['tok'][:n]),
    rappel=g('attention_rappel'), silence=g('attention_silence'), m_max=g('attention_m_max'), act_rel=g('activite_rel'), w=g('attention_w'), gamma=g('gamma'), disp=g('dispersion_norm'),
    m_fin=np.asarray(P['m_fin'],dtype=np.float32), **{'c_'+key: col(key) for key in ('cyc','k','tok0','tok1','ilot','v1','v3','m_max','w','act','part','tenue','delai','reprises','lieu','tenu','k_suivant')},
    K0=K0, MODE=MODE, CYC=CYC, SEUIL=SEUIL, D_TEXT=D_TEXT, D_SIL=D_SIL, NTOK=NTOK, seed=seed, sources=np.array([os.path.basename(f) for f in SOURCES]))
journal.write(f"FIN {name} : {len(cy)} cycles, tempos {[int(x['k']) for x in cy]}, {time.time()-t_mur:.0f} s\n"); journal.close(); print('DONE',name,[int(x['k']) for x in cy])
