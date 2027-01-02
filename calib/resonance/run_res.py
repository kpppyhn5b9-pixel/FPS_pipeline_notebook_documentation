"""Resonance du corps (26/12/2026) : la meme entree, posee la ou son corps se tient deja ensemble ou la ou il est disperse.
Capture BRUTE, toute l'analyse se fait hors ligne (carte_res.py, an_res.py).
Repos jusqu'a t = 200 (memoire mure, reference de repos prise), puis de 200 a 260 : rien (temoin) ou un foyer calme
(bosse gaussienne, gain 0.5, largeur 6 : le foyer calme des bancs de regulation) centre sur la strate demandee, ou le meme foyer
rendu epuisant (`epuisant` : un bruit porte par sa bosse) ; silence ensuite.
Le moteur n'est pas modifie. Quatre fonctions de dynamics sont enveloppees en memoire pour LIRE ce qu'elles voient passer :
  local_coherence (la phase integree par voix), update_self_memory (la surprise par voix), cherished_context (l'entree par voix,
  le lieu rappele), compute_S (un point de capture par pas).
SECONDE_FACE=1 : allume l'option `attachement.seconde_face` du moteur pour ce run (les colonnes des eclats sont gardees dans tous les cas).
GESTE=0 : eteint le geste d'attention pour ce run (attention.K0 = attention.kappa = 0 dans la config en memoire : `attention_delta_fn` rend
          alors zero). La porte, la saillance, l'attachement, la garde et les eclats restent ; seul le geste sur les rythmes est retire (27/12).
PARVOIX=1 (avec LECTURES=1 ; 28/12) : ajoute `xr` (pas x voix : le resserrement de l'ilot de chaque voix, NaN sans lecture) et `xn` (la taille de son ilot),
          pour la sonde x (x_temporel.py). `dynamics.attention_lectures` est enveloppee en memoire (parvoix.py) ; sans PARVOIX le fichier est inchange.
LECTURES=1 : allume l'observation `attention.lectures` du moteur (27/12, observation seule) : colonnes lect_n, lect_ilots, lect_coherence, lect_accord,
          lect_resserrement, lect_rythmes (dynamics.attention_lectures) et cout_geste. Sans LECTURES ces colonnes sont a NaN.
Autres foyers (27/12) : GAIN, LARGEUR (foyer, epuisant) · BRUIT (epuisant : ecart-type du bruit, 1.5 par defaut) · condition `mobile` (VITESSE voix par u.t.) ·
          `clignote` (PERIODE : moitie allume, moitie eteint) · `saute` (ECART entre deux lieux, PERIODE/2 sur chacun). Sans ces variables, rien ne change.
SURPRISE=tout|amplitude|rythme (01/01/2027) : la surprise de soi a deux parts, l'amplitude (uA) et le rythme (uf). Avec cette option, la NOUVEAUTE DU GESTE
          (dynamics.attention_saliency_parts, enveloppee en memoire) recoit |uA| + |uf| (`tout` : le temoin, qui doit redonner le run d'origine), |uA| seule ou |uf| seule ;
          les deux parts sont rangees (`uA`, `uf`). A chaque pas on verifie que la surprise que le moteur passe a la saillance est bien |uA| + |uf|. Sans SURPRISE, rien ne change.
GARDE2=1 (02/01/2027, apres-midi) : une SECONDE LECTURE pour la garde, en memoire (garde_ensemble.py, section 32 ; critere d'Andrea : un plancher, la moitie de choeur verrouillee,
          « et puis c'est tout, sans trop intervenir »). R = |moyenne des e^{i theta}| sur la phase que la garde lit deja, lissee sur TAU_R (2 u.t.) ; le frein vaut 1 tant que
          R lisse < R_BAS (0,30), 0 a partir de R_HAUT (0,50), lineaire entre les deux ; la garde rendue est le plus petit des deux freins. Sans GARDE2, rien ne change.
SAILLANCE_FORCEE=K, GARDE=0, K0=x (02/01/2027) : provoquer la garde (garde_provoquee.py ; question d'Andrea : une garde jamais sollicitee, est-ce de l'homeostasie ?).
          SAILLANCE_FORCEE=K : de t = 200 a 260, la saillance vaut 1 sur K voix voisines centrees sur la strate demandee (contexte et nouveaute forces a 1 a la sortie de
          `attention_saliency_parts`), quoi que dise l'entree : le geste est force a designer ces voix. GARDE=0 : `attention_guard` rend toujours 1 (le frein est retire) ; ce que la
          garde aurait dit est garde dans `garde_vraie`. K0=x : la force de l'appel de phase du geste dans la config EN MEMOIRE (5 dans config.json). Sans ces options, rien ne change.
NOUVEAUTE=temoin|habitude|habitude_seule (01/01/2027, nuit) : principe d'Andrea, « pour la nouveaute, revenir compte comme rester ». Chaque voix retient combien elle bouge d'habitude
          (moyenne de sa surprise de soi, oubli TAU_H = 40 u.t., la memoire longue du moteur). `habitude` : la NOUVEAUTE DU GESTE recoit la surprise rapportee a cette habitude, puis la
          mediane du choeur comme aujourd'hui (fonction du moteur inchangee). `habitude_seule` : sans la mediane du choeur, chaque voix ne se compare qu'a elle-meme. `temoin` : le montage,
          sans rien changer (doit redonner le run d'origine). En memoire : le moteur n'est pas touche ; le silence, les eclats, la memoire de soi ne changent pas. Sans NOUVEAUTE, rien ne change.
COUPLAGE=closed ou COUPLAGE=mirror (01/01/2027) : allume une option de bord du couplage pour ce run (config en memoire ; `config.json` n'est pas touche).
DT=0.05 (31/12) : un autre pas de temps pour ce run (config en memoire ; `config.json` n'est pas touche). Les foyers sont dates en u.t. : ils ne changent pas.
usage: [SECONDE_FACE=1] [GESTE=0] [LECTURES=1] run_res.py <nom> <temoin|foyer|epuisant|mobile|clignote|saute> [centre] [seed]      (T_RUN, FPS_OUT, FPS_ROOT en variables d'environnement)"""
import sys, os, json, io, contextlib, tempfile, shutil, random, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import simulate, init, dynamics, perturbations
name, cond = sys.argv[1], sys.argv[2]; centre=float(sys.argv[3]) if len(sys.argv)>3 else 50.0; seed=int(sys.argv[4]) if len(sys.argv)>4 else 12345
N=100; T=int(os.environ.get('T_RUN',340)); T0,T1=200.0,260.0
cfg=json.load(open(os.path.join(ROOT,'config.json'))); cfg['system']['T']=T; cfg['system']['seed']=seed
cfg['analysis']={**cfg.get('analysis',{}),'compare_kuramoto':False}
if os.environ.get('COUPLAGE'): cfg['coupling'][os.environ['COUPLAGE']]=True      # (01/01/2027) les options de bord du couplage, `closed` ou `mirror` (eteintes dans config.json), allumees EN MEMOIRE pour ce run ; sans COUPLAGE, rien ne change
if os.environ.get('DT'): cfg['system']['dt']=float(os.environ['DT'])      # (31/12) banc du pas de temps (pas_de_temps.py) : un autre pas, dans la config EN MEMOIRE seulement ; sans DT, rien ne change
GAIN=float(os.environ.get('GAIN',0.5)); LARGEUR=float(os.environ.get('LARGEUR',6)); BRUIT=float(os.environ.get('BRUIT',1.5)); VITESSE=float(os.environ.get('VITESSE',0.5)); PERIODE=float(os.environ.get('PERIODE',10)); ECART=float(os.environ.get('ECART',20))
if cond in ('foyer','epuisant'): cfg['context']['foyers']=[{'center':centre,'width':LARGEUR,'gain':GAIN,'t0':T0,'t1':T1}]
# (27/12) d'autres foyers difficiles, faits avec les foyers du moteur lui-meme (une liste de bosses, chacune avec sa fenetre de temps) :
elif cond=='mobile':    # le foyer se deplace de VITESSE voix par u.t. (par pas de 1 u.t.), centre au milieu du trajet
    cfg['context']['foyers']=[{'center':centre+VITESSE*(k-(T1-T0)/2+0.5),'width':LARGEUR,'gain':GAIN,'t0':T0+k,'t1':T0+k+1} for k in range(int(T1-T0))]
elif cond=='clignote':  # present la moitie du temps : PERIODE/2 allume, PERIODE/2 eteint
    cfg['context']['foyers']=[{'center':centre,'width':LARGEUR,'gain':GAIN,'t0':T0+k*PERIODE,'t1':min(T0+k*PERIODE+PERIODE/2,T1)} for k in range(int(np.ceil((T1-T0)/PERIODE)))]
elif cond=='saute':     # alterne entre deux lieux, centre - ECART/2 et centre + ECART/2, PERIODE/2 sur chacun
    cfg['context']['foyers']=[{'center':centre+(ECART/2 if k%2 else -ECART/2),'width':LARGEUR,'gain':GAIN,'t0':T0+k*PERIODE/2,'t1':min(T0+(k+1)*PERIODE/2,T1)} for k in range(int(np.ceil((T1-T0)/(PERIODE/2))))]
if os.environ.get('SECONDE_FACE')=='1': cfg['attention']['attachement']['seconde_face']=True      # option du moteur (14/12), eteinte par defaut : w = max(calme, elan tenu)
GESTE_ETEINT=(os.environ.get('GESTE')=='0')
LECTURES=(os.environ.get('LECTURES')=='1')
if LECTURES: cfg['attention']['lectures']=True
PARVOIX=(os.environ.get('PARVOIX')=='1'); XR={'r':[], 'n':[], 'agg':[]}      # (28/12) pour la sonde x : le resserrement lu ilot par ilot, rendu a chaque voix (parvoix.py) ; demande LECTURES=1
if PARVOIX:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import parvoix; parvoix.envelopper(dynamics, XR)
if GESTE_ETEINT: cfg['attention']['K0']=0.0; cfg['attention']['kappa']=0.0                         # le geste eteint : le temoin qui separe ce que fait l'entree de ce que fait le geste
if cond=='epuisant':                               # le foyer epuisant des bancs de regulation (run_sS.py) : un bruit porte par la bosse du foyer, ecart-type 1.5
    rng=np.random.default_rng(seed+99); _in0=perturbations.compute_In; bump=np.exp(-0.5*((np.arange(N)-centre)/LARGEUR)**2)      # BRUIT : son ecart-type (1.5 par defaut)
    def patched(t,c,state=None,history=None,dt=0.05,_o=_in0):
        base=_o(t,c,state,history,dt); v=np.full(N,float(base))
        if T0<=t<T1: v=v+rng.normal(0.0,BRUIT,N)*bump
        return v
    perturbations.compute_In=patched
C={'th':[], 'u':[], 'In':[], 'rc':[], 'theta':None, 'su':None, 'ch':None, 'in':None}
_lc=dynamics.local_coherence
def lc(theta, neigh):
    C['theta']=np.asarray(theta,dtype=float).copy(); return _lc(theta, neigh)
dynamics.local_coherence=lc
_mem=dynamics.update_self_memory
SURPRISE=os.environ.get('SURPRISE')                # (01/01/2027) 'tout' (temoin), 'amplitude' ou 'rythme' : la part de la surprise de soi donnee a la nouveaute du geste
def mem(m, *a, **k):
    r=_mem(m, *a, **k); C['su']=np.asarray(r['u'],dtype=float).copy()
    if SURPRISE: C['uA']=np.asarray(r['uA'],dtype=float).copy(); C['uf']=np.asarray(r['uf'],dtype=float).copy()
    return r
dynamics.update_self_memory=mem
if SURPRISE:                                       # en memoire : seule la nouveaute du GESTE (attention_saliency_parts) recoit une autre surprise ; le silence, les eclats, la memoire ne changent pas
    C['uA']=None; C['uf']=None; C['lA']=[]; C['lf']=[]; _sp=dynamics.attention_saliency_parts
    def sp(In_t, u_prev, *a, **k):
        if u_prev is None or C['uA'] is None: return _sp(In_t, u_prev, *a, **k)
        tout=np.abs(C['uA'])+np.abs(C['uf']); assert np.array_equal(tout, np.asarray(u_prev,dtype=float)), 'la surprise passee a la saillance n est pas la derniere calculee'   # temoin a chaque pas
        return _sp(In_t, {'tout':tout,'amplitude':np.abs(C['uA']),'rythme':np.abs(C['uf'])}[SURPRISE], *a, **k)
    dynamics.attention_saliency_parts=sp
NOUVEAUTE=os.environ.get('NOUVEAUTE')              # (01/01/2027, nuit) 'temoin', 'habitude' ou 'habitude_seule' : a quoi chaque voix se compare pour la nouveaute du geste
if NOUVEAUTE:
    assert not SURPRISE, 'NOUVEAUTE et SURPRISE montent la meme fonction : une seule a la fois'
    assert NOUVEAUTE in ('temoin','habitude','habitude_seule'), NOUVEAUTE
    TAU_H=float(os.environ.get('TAU_H',40.0)); DT_=float(cfg['system']['dt']); C['hab']=None; C['nu']=None; C['lnu']=[]; C['lh']=[]; C['nsp']=0; _sp=dynamics.attention_saliency_parts
    def sp(In_t, u_prev, *a, **k):
        C['nsp']+=1
        if u_prev is None or not np.all(np.isfinite(np.asarray(u_prev,dtype=float))):
            r=_sp(In_t, u_prev, *a, **k); C['nu']=np.asarray(r[1],dtype=float).copy(); return r
        u=np.asarray(u_prev,dtype=float)
        if C['hab'] is None: C['hab']=u.copy()
        ratio=u/np.maximum(C['hab'],1e-12)                       # la surprise rapportee a l'habitude d'AVANT ce mouvement
        C['hab']=C['hab']+(DT_/TAU_H)*(u-C['hab'])               # puis l'habitude apprend ce mouvement
        if NOUVEAUTE=='temoin': r=_sp(In_t, u_prev, *a, **k)
        elif NOUVEAUTE=='habitude': r=_sp(In_t, ratio, *a, **k)
        else:
            c_,_=_sp(In_t, u_prev, *a, **k); ns=float(a[1]) if len(a)>1 else float(k.get('novelty_scale',2.0))
            r=(c_, np.clip((ratio-1.0)/max(ns,1e-9),0.0,1.0))
        C['nu']=np.asarray(r[1],dtype=float).copy(); return r
    dynamics.attention_saliency_parts=sp
SAILL_F=os.environ.get('SAILLANCE_FORCEE'); GARDE_OFF=(os.environ.get('GARDE')=='0'); K0_ENV=os.environ.get('K0')      # (02/01/2027) provoquer la garde, en memoire
if K0_ENV: cfg['attention']['K0']=float(K0_ENV)
if SAILL_F:
    assert not SURPRISE and not NOUVEAUTE, 'SAILLANCE_FORCEE monte la meme fonction que SURPRISE et NOUVEAUTE : une seule a la fois'
    KF=int(SAILL_F); _a=int(round(centre-KF/2.0)); BLOC=np.arange(max(_a,0),min(_a+KF,N)); C['nsf']=0; DT_F=float(cfg['system']['dt']); _sp_f=dynamics.attention_saliency_parts
    def sp_f(In_t, u_prev, *a, **k):
        c_,nu_=_sp_f(In_t, u_prev, *a, **k); t_=C['nsf']*DT_F; C['nsf']+=1
        if T0<=t_<T1:
            c_=np.array(c_,dtype=float); nu_=np.array(nu_,dtype=float); c_[BLOC]=1.0; nu_[BLOC]=1.0
        return c_,nu_
    dynamics.attention_saliency_parts=sp_f
GARDE2=(os.environ.get('GARDE2')=='1')            # (02/01/2027) la seconde lecture de la garde : la coherence du choeur entier, lissee
if GARDE_OFF or SAILL_F or K0_ENV or GARDE2:
    C['gv']=np.nan; C['lgv']=[]; C['g2']=1.0; C['lg2']=[]; C['Rl']=None; C['lR']=[]; _gd=dynamics.attention_guard
    R_BAS=float(os.environ.get('R_BAS',0.30)); R_HAUT=float(os.environ.get('R_HAUT',0.50)); TAU_R=float(os.environ.get('TAU_R',2.0)); DT_G=float(cfg['system']['dt'])
    def gd(sigma, sigma_ref):
        v=_gd(sigma, sigma_ref); C['gv']=float(v)
        if C['theta'] is not None:                       # la phase que la garde vient de lire (capturee par local_coherence, appelee juste avant)
            R_=float(np.abs(np.exp(1j*np.asarray(C['theta'],dtype=float)).mean())); C['Rl']=R_ if C['Rl'] is None else C['Rl']+(DT_G/TAU_R)*(R_-C['Rl'])
            # comme la garde du moteur, le second frein attend que la reference de repos soit prise (t >= 60) : au depart toutes les phases sont egales (R = 1), ce n'est pas un danger
            C['g2']=1.0 if (sigma_ref is None) else float(np.clip((R_HAUT-C['Rl'])/(R_HAUT-R_BAS),0.0,1.0))
        if GARDE_OFF: return 1.0
        return min(v, C['g2']) if GARDE2 else v
    dynamics.attention_guard=gd
_ctx=dynamics.cherished_context
def ctx(st, In_t, *a, **k):
    C['ch']=st; C['in']=np.asarray(In_t,dtype=float).copy(); return _ctx(st, In_t, *a, **k)
dynamics.cherished_context=ctx
_cS=dynamics.compute_S
def capte(t, An, fn, phi, ph, conf, **k):
    r=_cS(t, An, fn, phi, ph, conf, **k)
    if 'perception_weights' not in conf: return r                      # appels internes (mode simple) : pas un pas
    C['th'].append(C['theta'].copy() if C['theta'] is not None else np.full(N,np.nan))
    C['u'].append(C['su'].copy() if C['su'] is not None else np.full(N,np.nan))
    C['In'].append(C['in'].copy() if C['in'] is not None else np.full(N,np.nan))
    rc=np.zeros(N,dtype=bool); ch=C['ch']
    if ch is not None and ch.get('recall_comp') is not None: rc[np.asarray(ch['recall_comp'])]=True
    C['rc'].append(rc)
    if GARDE_OFF or SAILL_F or K0_ENV or GARDE2: C['lgv'].append(C['gv']); C['lg2'].append(C['g2']); C['lR'].append(np.nan if C['Rl'] is None else C['Rl'])
    if NOUVEAUTE: C['lnu'].append(C['nu'].copy() if C['nu'] is not None else np.full(N,np.nan)); C['lh'].append(C['hab'].copy() if C['hab'] is not None else np.full(N,np.nan))
    if SURPRISE: C['lA'].append(C['uA'].copy() if C['uA'] is not None else np.full(N,np.nan)); C['lf'].append(C['uf'].copy() if C['uf'] is not None else np.full(N,np.nan))
    return r
dynamics.compute_S=capte
tmp=tempfile.mkdtemp(); cwd=os.getcwd(); os.chdir(tmp); json.dump(cfg,open('cfg.json','w'))
np.random.seed(seed); random.seed(seed)
c=init.load_config('cfg.json'); st=init.init_strates(c); lg=init.setup_logging(c,mode_suffix='FPS')
with contextlib.redirect_stdout(io.StringIO()): res=simulate.run_fps_simulation(c,st,lg,False)
os.chdir(cwd); shutil.rmtree(tmp,ignore_errors=True)
H=res['history']; n=len(H)
V=lambda k: np.array([np.asarray(h[k],dtype=float) if h.get(k) is not None else np.full(N,np.nan) for h in H],dtype=np.float32)
g=lambda k: np.array([float(h[k]) if isinstance(h.get(k),(int,float,np.floating,np.integer,bool,np.bool_)) else np.nan for h in H],dtype=float)
assert len(C['th'])==n, (len(C['th']), n)
out=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__)))
XTRA={}
if PARVOIX:                                        # un appel par pas, dans l'ordre : verifie contre la colonne du moteur
    assert len(XR['r'])==n, (len(XR['r']), n); _a=np.asarray(XR['agg']); _b=g('attention_lect_resserrement'); assert np.array_equal(_a,_b,equal_nan=True)
    XTRA=dict(xr=np.asarray(XR['r'],dtype=np.float32), xn=np.asarray(XR['n'],dtype=np.int16))
if GARDE_OFF or SAILL_F or K0_ENV or GARDE2: XTRA.update(garde_vraie=np.asarray(C['lgv'],dtype=float), garde_retiree=GARDE_OFF, saillance_forcee=(int(SAILL_F) if SAILL_F else 0), k0=float(cfg['attention']['K0']), garde2=GARDE2, frein2=np.asarray(C['lg2'],dtype=float), R_lisse=np.asarray(C['lR'],dtype=float), r_bas=R_BAS, r_haut=R_HAUT, tau_r=TAU_R)
if SAILL_F: assert C['nsf']==n, ('la saillance n est pas appelee une fois par pas', C['nsf'], n)
if NOUVEAUTE: assert C['nsp']==n, ('la saillance n est pas appelee une fois par pas', C['nsp'], n); XTRA.update(nu_geste=np.asarray(C['lnu'],dtype=np.float32), hab=np.asarray(C['lh'],dtype=np.float32), nouveaute_geste=NOUVEAUTE, tau_h=TAU_H)
if SURPRISE: XTRA.update(uA=np.asarray(C['lA'],dtype=np.float32), uf=np.asarray(C['lf'],dtype=np.float32), surprise_geste=SURPRISE)
np.savez_compressed(out+f'/res_{name}.npz', t=g('t'), A=V('An'), F=V('fn'), theta=np.asarray(C['th'],dtype=np.float64), u=np.asarray(C['u'],dtype=np.float32),
    In=np.asarray(C['In'],dtype=np.float32), rc=np.asarray(C['rc'],dtype=bool), s=V('attention_s'), ctx=V('attention_ctx'), m=V('attention_m'), m_long=V('attention_m_long'),
    soi=V('attention_soi'), act_rel=g('activite_rel'), w=g('attention_w'), effort=g('effort(t)'), fluid=g('fluidity'), err=g('mean_abs_error'), disp=g('dispersion_norm'),
    gamma=g('gamma'), garde=g('attention_garde'), m_max=g('attention_m_max'), silence=g('attention_silence'), rappel=g('attention_rappel'), porte=g('attention_porte'),
    etat=g('attention_rappel_etat'), surprise=g('surprise_mean'), eclat_etat=g('eclat_etat'), eclat_origine=g('eclat_origine'), eclat_tenue=g('eclat_tenue'), seconde_face=(os.environ.get('SECONDE_FACE')=='1'), geste_eteint=GESTE_ETEINT, lectures=LECTURES, gain=GAIN, largeur=LARGEUR, bruit=(BRUIT if cond=='epuisant' else 0.0), vitesse=(VITESSE if cond=='mobile' else 0.0), periode=(PERIODE if cond in ('clignote','saute') else 0.0), ecart=(ECART if cond=='saute' else 0.0),
    lect_n=g('attention_lect_n'), lect_ilots=g('attention_lect_ilots'), lect_coherence=g('attention_lect_coherence'), lect_accord=g('attention_lect_accord'), lect_resserrement=g('attention_lect_resserrement'), lect_rythmes=g('attention_lect_rythmes'), cout_geste=g('attention_cout_geste'), T0=T0, T1=T1, dt=float(cfg['system']['dt']), cond=cond, centre=centre, seed=seed, **XTRA)
print('DONE',name,cond,centre,seed,'pas',n)
