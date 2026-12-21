"""Temoin : gamma tenu a 0.10 du premier au dernier pas, contre la config livree (gamma libre).
Que retire-t-on a la dynamique d'aujourd'hui si gamma ne bouge plus du tout (ni balayage initial, ni episodes) ?
Foyer calme (pan attention) et trouble global (pan composantes de base), stimulus de 200 a 260.
usage: an_sS4.py [graines...]   (apres run_sS.py <cond>_s<seed> et GAMMA_FIXE=0.1 run_sS.py <cond>_g01_s<seed>)"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import scores_S, an_sS
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); seeds=[int(s) for s in sys.argv[1:]] or [12345,7,777]
N=100; ile=np.arange(44,57); hors=np.r_[np.arange(5,35),np.arange(65,95)]; sig=2*np.pi*(np.arange(N)%5)/5
f3=lambda L,fm='%.3f': ' / '.join((fm%x) if x is not None and np.isfinite(x) else '  -  ' for x in L)
def lire(cond, s):
    d=np.load(D+f'/sS_{cond}_s{s}.npz',allow_pickle=True); t=d['t']; dt=float(d['dt']); T1=260.0; A=d['A'].astype(float); F=d['F'].astype(float)
    z=np.exp(1j*(2*np.pi*np.cumsum(F*dt,0)+sig)); R=np.ones(F.shape); R[:,1:99]=np.abs(0.5*(z[:,:-2]+z[:,2:]))
    r=(t>=150)&(t<200); p=(t>=210)&(t<260); g=d['gamma']; sil=d['silence']; rap=d['rappel']
    ts=t[np.argmax((sil>0)&(t>T1))]-T1 if ((sil>0)&(t>T1)).any() else np.nan; okr=np.isfinite(rap)&(t>T1)
    x=an_sS.lire(cond,s); sc={dim:x['rap'][dim]['d' if dim!='erreur' else 'c'] for dim in scores_S.DIMS}
    return dict(g_bouge=100*np.mean(np.abs(g[t>=5]-0.1)>1e-9), g_debut=(np.nanmin(g[t<5]),np.nanmax(g[t<5])), f=F[r].mean(), amp=A[r].mean(), ond=np.mean(A[r].std(0)/A[r].mean(0)),
        cloche=np.nanmean(d['disp'][r]), act=np.nanmean(d['act_rel'][r]), fl=np.nanmean(d['fluid'][r]), err=np.nanmean(d['err'][r]), flap=np.nanmean(d['fluid'][t>=265]),
        Ri=R[p][:,ile].mean(), Rh=R[p][:,hors].mean(), m=np.nanmax(d['m_max'][(t>=T1-5)&(t<T1)]), ts=ts, lieu=(np.nanmedian(rap[okr]) if okr.any() else np.nan), rap_pas=int(okr.sum()),
        porte=(np.nanmean(d['porte'][okr]) if okr.any() else np.nan), w=np.nanmean(d['w'][p]) if np.isfinite(d['w'][p]).any() else np.nan, actp=np.nanmean(d['act_rel'][p]), clp=np.nanmean(d['disp'][p]),
        e=sc['erreur'][1], fS=sc['fluidite'][1], aS=sc['activite'][1], fSap=sc['fluidite'][2], G=dict(zip(*np.unique(d['G_arch'][t>=120],return_counts=True))))
print(f"graines : {' / '.join(map(str,seeds))}. Chaque ligne : gamma libre (livre)  ->  gamma tenu a 0.10")
L=lambda k,c,key: [lire(c+k,s)[key] for s in seeds]
for cond,titre in (('calme','FOYER CALME'),('trouble','TROUBLE GLOBAL')):
    a=[lire(cond,s) for s in seeds]; b=[lire(cond+'_g01',s) for s in seeds]; q=lambda key,fm='%.3f': f"{f3([x[key] for x in a],fm)}  ->  {f3([x[key] for x in b],fm)}"
    print(f"\n=== {titre} (200-260) ===")
    print(f"  gamma pendant les 5 premieres u.t.      : {' / '.join('%.2f-%.2f'%x['g_debut'] for x in a)}  ->  {' / '.join('%.2f-%.2f'%x['g_debut'] for x in b)}")
    print(f"  part des pas ou gamma != 0.10 ensuite   : {q('g_bouge','%.1f %%')}")
    print("  REPOS (150-200)")
    print(f"    tempo (f moyen)                       : {q('f')}")
    print(f"    amplitude moyenne                     : {q('amp','%.5f')}")
    print(f"    fremissement (cv de l'amplitude)      : {q('ond')}")
    print(f"    cloche                                : {q('cloche','%.4f')}")
    print(f"    activite (rapport au repos du moteur) : {q('act','%.2f')}")
    print(f"    fluidite du moteur                    : {q('fl')}")
    print(f"    erreur du moteur                      : {q('err','%.5f')}")
    print("  PENDANT (210-260)")
    print(f"    erreur / fluidite / activite a travers S : {q('e','x%.2f')}  |  {q('fS','x%.2f')}  |  {q('aS','x%.2f')}")
    print(f"    activite du moteur ; cloche              : {q('actp','%.2f')}  |  {q('clp','%.4f')}")
    if cond=='calme':
        print(f"    coherence de l'ilot ; dehors             : {q('Ri')}  |  {q('Rh')}")
        print(f"    bien-etre w ; m appris                   : {q('w','%.2f')}  |  {q('m','%.2f')}")
        print("  APRES")
        print(f"    silence au bout de (u.t.)                : {q('ts','%.1f')}")
        print(f"    lieu rappele ; pas de rappel ; porte     : {q('lieu','%.0f')}  |  {q('rap_pas','%d')}  |  {q('porte','%.2f')}")
    print(f"    fluidite par voix apres (275-300)        : {q('fSap','x%.2f')}  ; fluidite du moteur apres 265 : {q('flap')}")
    print(f"    archetypes de G apres t = 120 (pas)      : {' / '.join(str({str(k):int(v) for k,v in x['G'].items()}) for x in a)}\n{'':46s}->  {' / '.join(str({str(k):int(v) for k,v in x['G'].items()}) for x in b)}")

# --- long silence : le rappel se juge sur 120 u.t. apres le foyer (T_RUN=380 run_sS.py calmeL[_g01]_s<seed> calme <seed>)
ET={1:'ext. parle',2:'pas de silence',3:'rien de cheri',4:'refractaire',5:'porte',6:'rappel monde',8:'tour substrat',9:'lieu a soi'}
def long(k):
    d=np.load(D+f'/sS_{k}.npz',allow_pickle=True); t=d['t']; F=d['F'].astype(float); g=d['gamma']; sil=d['silence']; rap=d['rappel']; T1=260.0
    z=np.exp(1j*(2*np.pi*np.cumsum(F*0.1,0)+sig)); R=np.ones(F.shape); R[:,1:99]=np.abs(0.5*(z[:,:-2]+z[:,2:]))
    p=(t>=210)&(t<260); ap=t>T1; okr=np.isfinite(rap)&ap; e=d['etat'][ap]; u,c=np.unique(e[np.isfinite(e)],return_counts=True)
    return dict(Ri=R[p][:,ile].mean(), m=np.nanmax(d['m_max'][(t>=T1-5)&(t<T1)]), ts=(t[np.argmax((sil>0)&ap)]-T1 if ((sil>0)&ap).any() else np.nan), sil=100*np.nanmean(sil[ap]),
        rap=int(okr.sum()), lieu=(np.nanmedian(rap[okr]) if okr.any() else np.nan), Rr=(R[okr][:,ile].mean() if okr.any() else np.nan), porte=(np.nanmean(d['porte'][okr]) if okr.any() else np.nan),
        mfin=np.nanmax(d['m_max'][t>=370]), gb=100*np.mean(np.abs(g[t>=5]-0.1)>1e-9), fl=np.nanmean(d['fluid'][ap]), flmin=np.nanmin(d['fluid'][ap]), act=np.nanmean(d['act_rel'][ap]),
        et={ET.get(int(x),x):int(y) for x,y in zip(u,c)})
if all(os.path.exists(D+f'/sS_calmeL{k}_s{s}.npz') for k in ('','_g01') for s in seeds):
    a=[long(f'calmeL_s{s}') for s in seeds]; b=[long(f'calmeL_g01_s{s}') for s in seeds]; q=lambda k,fm='%.2f': f"{f3([x[k] for x in a],fm)}  ->  {f3([x[k] for x in b],fm)}"
    print("\n=== FOYER CALME (200-260) PUIS 120 u.t. DE SILENCE (T = 380) ===")
    print(f"  part des pas ou gamma != 0.10 (apres t = 5)  : {q('gb','%.1f %%')}")
    print(f"  coherence de l'ilot pendant ; m appris        : {q('Ri','%.3f')}  |  {q('m')}")
    print(f"  silence au bout de (u.t.) ; part du temps     : {q('ts','%.1f')}  |  {q('sil','%.0f %%')}")
    print(f"  pas de rappel ; lieu rappele                  : {q('rap','%d')}  |  {q('lieu','%.0f')}")
    print(f"  coherence de l'ilot au rappel ; porte         : {q('Rr','%.3f')}  |  {q('porte')}")
    print(f"  m a la fin (t >= 370)                         : {q('mfin')}")
    print(f"  fluidite du moteur apres (moyenne ; minimum)  : {q('fl','%.3f')}  |  {q('flmin','%.3f')}")
    print(f"  activite du moteur apres                      : {q('act')}")
    for lab,L_ in (('libre',a),('tenu ',b)): print(f"  etats du rappel apres 260, gamma {lab} : "+' / '.join(str(x['et']) for x in L_))
