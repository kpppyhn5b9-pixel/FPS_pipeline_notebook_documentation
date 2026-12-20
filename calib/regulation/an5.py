import numpy as np
def L(k): 
    d=np.load(k+'.npz',allow_pickle=True); n=min(len(d['t']),len(d['A'])); return d,n
def row(lab,d,n,a,b):
    t=d['t'][:n]; m=(t>=a)&(t<b); g=lambda k: np.nanmean(d[k][:n][m])
    w=np.clip(2-d['activite_rel'][:n][m],0,1)
    return f"{lab:34s} | {g('dispersion_norm'):.4f} | {g('activite_rel'):.2f} | {np.nanmean(w):.2f} | {g('fluidity'):.3f} | {g('mean_abs_error'):.4f} | {g('resilience_score'):.2f} | {np.nanmax(d['attention_m_max'][:n][m]):.2f} | {d['attention_garde'][:n][m].min():.2f}"
print("condition (fenetre)                | cloche | activite/repos | bien-etre w | fluidite | erreur | resilience | m max | garde min")
for sd,suf in (('12345',''),('7','_s7')):
    d,n=L('f_ref'+suf); print(row(f"g{sd} repos avant foyer (30-60)",d,n,30,60)); print(row(f"g{sd} FOYER CALME (70-130)",d,n,70,130)); print(row(f"g{sd} apres depart (140-170)",d,n,140,170)); print(row(f"g{sd} RAPPEL en silence (180-230)",d,n,180,230))
    d,n=L('f_ep'+suf); print(row(f"g{sd} FOYER EPUISANT (70-130)",d,n,70,130)); print(row(f"g{sd} apres epuisant (140-170)",d,n,140,170))
    d,n=L('t_ref'+suf); print(row(f"g{sd} TROUBLE GLOBAL (85-110)",d,n,85,110)); print()
# la cloche revient-elle seule ? temps de retour dans la bande apres le depart du foyer
for k in ['f_ref','f_ref_s7','f_ep','f_ep_s7']:
    d,n=L(k); t=d['t'][:n]; x=d['dispersion_norm'][:n]; i=np.where((t>=130)&(x<=0.0197))[0]
    print(k,'retour de la cloche dans sa bande apres t=130 :', round(float(t[i[0]]-130),1) if len(i) else None,'u.t.')
