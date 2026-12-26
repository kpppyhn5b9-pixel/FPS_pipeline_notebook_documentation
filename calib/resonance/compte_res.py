"""Le compte de l'activite, hors moteur, sur des runs deja enregistres (run_res.py) : plusieurs facons d'additionner les voix.
L'activite du moteur : effort(t) = somme_n |dA_n| / eps + somme_n |df_n| / moyenne(f) (+ gamma), par unite de temps ; niveau = MEDIANE
sur une respiration (200 pas) ; activite relative = niveau / repos de reference (mediane sur la fenetre 40-60). Une seule reference
pour tout le corps : une voix rapide y pese plus (note ATTENTION_resonance_du_corps.md, section 5).
Lectures comparees, toutes sur le meme effort par voix x_n(t) = (|dA_n| / eps + |df_n| / moyenne(f)) / dt :
  moteur     la colonne activite_rel du run (reference)
  somme      la meme chose recomposee ici (sans la part de gamma) : niveau de la somme / son repos
  voix_moy   chaque voix relative a ELLE-MEME (son niveau sur une respiration / son propre repos), puis MOYENNE sur les voix
  voix_geo   idem, moyenne GEOMETRIQUE sur les voix
  voix_med   idem, MEDIANE sur les voix
  tour_a     la somme du moteur, mais chaque voix comptee divisee par f_n^a : a = 0 est le moteur (changement par pas de temps),
             a = 1 le changement par TOUR de la voix ; a = 0.25, 0.5, 0.75 entre les deux. Meme structure (niveau de la somme / son repos 40-60)
  poids_soi  la somme du moteur, mais chaque voix pesee par l'inverse de SON PROPRE repos (poids figes a la capture de la reference) :
             au repos chaque voix compte autant ; c'est « chaque voix relative a elle-meme » sans perdre de vue un foyer local
  surprise   ce qu'elle a deja : la surprise de sa memoire de soi, par voix (chaque voix contre SA PROPRE habitude lente, tau = 40),
             moyennee sur les voix ; niveau sur une respiration / son repos (meme fenetre que les voix)
Pour chacune : tenue au repos (temoins), penchant selon le rythme du lieu (balayage), calme contre epuisant, et le bien-etre
w = clip(2 - activite) qui en decoulerait A DYNAMIQUE INCHANGEE (ce n'est pas un run : dans la boucle, w changerait m, donc la suite).
usage: compte_res.py <dossier> [fenetre de repos des voix : debut fin, par defaut 40 60]"""
import sys, glob, os, numpy as np
from scipy.stats import spearmanr
D=sys.argv[1]; R0,R1=(float(sys.argv[2]),float(sys.argv[3])) if len(sys.argv)>3 else (40.0,60.0); WIN=200
def med_glissante(x, w=WIN):      # mediane des w derniers pas, colonne par colonne (NaN tant que l'historique est trop court)
    from numpy.lib.stride_tricks import sliding_window_view
    v=sliding_window_view(x, w, axis=0); out=np.full(x.shape, np.nan); out[w-1:]=np.median(v, axis=-1); return out
def lectures(f):
    d=np.load(f); t=d['t']; dt=float(d['dt']); A=d['A'].astype(float); F=d['F'].astype(float); g=np.nan_to_num(d['gamma'])
    mA=A.mean(1); mF=F.mean(1); eps=np.maximum(0.001,0.01*np.maximum(np.maximum(mA,mF),g)); denA=np.maximum(mA,eps); denF=np.maximum(mF,eps)
    x=np.zeros_like(A); x[1:]=(np.abs(np.diff(A,axis=0))/denA[1:,None]+np.abs(np.diff(F,axis=0))/denF[1:,None])/dt
    tot=np.minimum(x.sum(1)*dt,100.0)/dt; niv=med_glissante(tot[:,None])[:,0]; ref=(t>=40.0)&(t<60.0); somme=niv/np.median(tot[ref])
    rv=(t>=R0)&(t<R1); tours={}
    for al in (0.25,0.5,0.75,1.0):
        ta=(x/np.maximum(F,1e-9)**al).sum(1); na=med_glissante(ta[:,None])[:,0]; tours[f'tour_{al:g}']=na/np.median(ta[ref])
    ps=(x/np.maximum(np.median(x[rv],axis=0),1e-12)).sum(1); nps=med_glissante(ps[:,None])[:,0]; tours['poids_soi']=nps/np.median(ps[rv])
    nv=med_glissante(x); repos=np.median(x[rv],axis=0); r=nv/np.maximum(repos,1e-12)
    um=np.nanmean(np.nan_to_num(d['u'].astype(float)),axis=1); nu=med_glissante(um[:,None])[:,0]; sur=nu/max(np.median(um[rv]),1e-12)
    return dict(tours, t=t, moteur=d['act_rel'], somme=somme, surprise=sur, voix_moy=r.mean(1), voix_geo=np.exp(np.log(np.maximum(r,1e-12)).mean(1)), voix_med=np.median(r,1), r=r, F=F, x=x,
                T0=float(d['T0']), T1=float(d['T1']), centre=float(d['centre']), seed=int(d['seed']), cond=str(d['cond']))
NOMS=('moteur','somme','tour_0.25','tour_0.5','tour_0.75','tour_1','poids_soi','voix_moy','voix_geo','voix_med','surprise'); K=len(NOMS); w=lambda a: np.clip(2.0-a,0.0,1.0)
print(f"repos de reference des voix : fenetre {R0:g}-{R1:g} (le moteur prend 40-60 pour la somme)\n")
print("0. AU REPOS, L'EFFORT D'UNE VOIX SUIT-IL SON RYTHME ? (temoins ; pente de log effort ~ log rythme entre les voix, et Spearman, sur trois fenetres)")
for g in (12345,7,777):
    L=lectures(f'{D}/res_tem_s{g}.npz'); o=[]
    for a0,a1 in ((40,60),(100,200),(200,340)):
        mm=(L['t']>=a0)&(L['t']<a1); rr=np.median(L['x'][mm],axis=0); ff=np.median(L['F'][mm],axis=0); pp=np.polyfit(np.log(ff),np.log(rr),1)
        o.append(f"{a0}-{a1} : pente {pp[0]:+.2f}, Spearman {spearmanr(ff,rr)[0]:+.2f}, part de l'effort portee par la moitie rapide du choeur {100*rr[ff>np.median(ff)].sum()/rr.sum():.0f} %")
    print(f"  graine {g:5d} | "+" | ".join(o))
T_REPOS=max(100.0,R1)
print(f"\n1. TENUE AU REPOS (temoins sans entree, t de {T_REPOS:g} a 340, donc APRES la fenetre de reference des voix) : moyenne · min · max de chaque lecture ; une lecture saine reste pres de 1")
for g in (12345,7,777):
    L=lectures(f'{D}/res_tem_s{g}.npz'); m=(L['t']>=T_REPOS)
    print(f"  graine {g:5d} | "+" | ".join(f"{n} {np.nanmean(L[n][m]):.3f} · {np.nanmin(L[n][m]):.3f} · {np.nanmax(L[n][m]):.3f}" for n in NOMS)+f" | dispersion entre voix du rapport a soi (ecart-type, moyenne dans le temps) {np.nanmean(L['r'][m].std(1)):.2f}")
print("\n2. LE MEME FOYER CALME A HUIT LIEUX (graine 12345), moyenne sur 205-260, du plus lent au plus rapide")
lieux=[('res_bal_c14_s12345.npz',14),('res_bal_c26_s12345.npz',26),('res_bal_c38_s12345.npz',38),('res_bal_c44_s12345.npz',44),('res_bal_c50_s12345.npz',50),('res_l6_tenu_s12345.npz',61),('res_bal_c72_s12345.npz',72),('res_l6_disp_s12345.npz',83)]
T=lectures(f'{D}/res_tem_s12345.npz'); rows=[]
for f,c in lieux:
    L=lectures(f'{D}/{f}'); m=(L['t']>=205)&(L['t']<260); zz=np.exp(-0.5*((np.arange(100)-c)/6.0)**2)>0.5; rest=(T['t']>=150)&(T['t']<200)
    rows.append((c, T['F'][rest][:,zz].mean())+tuple(np.nanmean(L[n][m]) for n in NOMS)+tuple(np.nanmean(T[n][m]) for n in NOMS))
print("  centre | rythme f | "+" | ".join(NOMS)+"   (entre parentheses : le temoin sur la meme fenetre)")
for r in rows: print(f"  {r[0]:4.0f} | {r[1]:.2f} | "+" | ".join(f"{r[2+i]:.3f} ({r[2+K+i]:.3f})" for i in range(K)))
X=np.array(rows); print("  penchant, Spearman rythme ~ lecture : "+" · ".join(f"{n} {spearmanr(X[:,1],X[:,2+i])[0]:+.2f}" for i,n in enumerate(NOMS))+"\n  etendue (max / min) : "+" · ".join(f"{n} {X[:,2+i].max()/X[:,2+i].min():.2f}" for i,n in enumerate(NOMS)))
print("  bien-etre w = clip(2 - lecture) qui en decoulerait, du lieu le plus lent au plus rapide : "+" · ".join(f"{n} {w(X[0,2+i]):.2f} → {w(X[-1,2+i]):.2f}" for i,n in enumerate(NOMS)))
print("\n3. CALME CONTRE EPUISANT (centre 50 ; le calme de la graine 12345 est celui du balayage, les autres graines n'ont l'epuisant qu'a 50 et le calme ailleurs)")
for g in (12345,7,777):
    E=lectures(f'{D}/res_ep_c50_s{g}.npz'); m=(E['t']>=205)&(E['t']<260); ligne=f"  graine {g:5d} | epuisant : "+" · ".join(f"{n} {np.nanmean(E[n][m]):.3f}" for n in NOMS)
    cal=[f for f in (f'{D}/res_bal_c50_s{g}.npz',) if os.path.exists(f)]
    if cal:
        C=lectures(cal[0]); ligne+=" | calme au meme lieu : "+" · ".join(f"{n} {np.nanmean(C[n][m]):.3f}" for n in NOMS)+" | epuisant / calme : "+" · ".join(f"{n} {np.nanmean(E[n][m])/np.nanmean(C[n][m]):.2f}" for n in NOMS)
    print(ligne); print("        part du foyer au-dessus du seuil des eclats (1.3) : "+" · ".join(f"{n} {100*np.nanmean(E[n][m]>1.3):.0f} %" for n in NOMS)+" | w : "+" · ".join(f"{n} {np.nanmean(w(E[n][m])):.2f}" for n in NOMS))
print("\n4. LES SIX FOYERS CALMES DES TROIS GRAINES (lieu tenu / lieu disperse), ranges par rythme")
six=[]
for g,ct,cd in ((12345,61,83),(7,14,32),(777,80,58)):
    Tg=lectures(f'{D}/res_tem_s{g}.npz'); rest=(Tg['t']>=150)&(Tg['t']<200)
    for nom,c in (('tenu',ct),('disp',cd)):
        L=lectures(f'{D}/res_l6_{nom}_s{g}.npz'); m=(L['t']>=205)&(L['t']<260); zz=np.exp(-0.5*((np.arange(100)-c)/6.0)**2)>0.5
        six.append((g,c,Tg['F'][rest][:,zz].mean())+tuple(np.nanmean(L[n][m]) for n in NOMS))
for r in sorted(six,key=lambda r:r[2]): print(f"  graine {r[0]:5d} centre {r[1]:2d} rythme {r[2]:.2f} | "+" · ".join(f"{n} {r[3+i]:.3f}" for i,n in enumerate(NOMS)))
S=np.array(six); print("  Spearman rythme ~ lecture sur les six : "+" · ".join(f"{n} {spearmanr(S[:,2],S[:,3+i])[0]:+.2f}" for i,n in enumerate(NOMS)))
