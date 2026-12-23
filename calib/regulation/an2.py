import numpy as np
names=['repos_ref','repos_G0','trouble_ref','trouble_G0','trouble_ref_s7','trouble_G0_s7']
L={k:np.load(k+'.npz',allow_pickle=True) for k in names}
def w(x,t,a,b): m=(t>=a)&(t<b); return np.nanmean(x[m])
print("run            | fenetre  | A moyen  | |E-O|    | dispersion | activite | gamma | G dominant")
for k,d in L.items():
    t=d['t']; A=d['A']; n=min(len(t),len(A))
    for a,b in [(40,80),(80,110),(110,125),(125,170)]:
        m=(t[:n]>=a)&(t[:n]<b); g=d['G'][:n][m]; u,c=np.unique(g,return_counts=True)
        print(f"{k:14s} | {a:3d}-{b:<3d}  | {A[:n][m].mean():.5f} | {w(d['err'],t,a,b):.5f} | {w(d['disp'],t,a,b):.4f}     | {w(d['act'],t,a,b):.3f}    | {w(d['gamma'],t,a,b):.3f} | {u[c.argmax()]} {100*c.max()/c.sum():.0f}%")
for ra,rb in [('repos_ref','repos_G0'),('trouble_ref','trouble_G0'),('trouble_ref_s7','trouble_G0_s7')]:
    a=L[ra]; b=L[rb]; n=min(len(a['A']),len(b['A'])); t=a['t'][:n]
    dA=np.abs(a['A'][:n]-b['A'][:n])/np.maximum(np.maximum(a['A'][:n],b['A'][:n]),1e-9)
    dF=np.abs(a['F'][:n]-b['F'][:n])/np.maximum(a['F'][:n],1e-9)
    first=t[np.argmax(dA.max(1)>0)]
    print(f"[{ra} vs {rb}] premier ecart t={first} ; ecart relatif d'amplitude : mediane {np.median(dA):.3f}, de frequence : mediane {np.median(dF):.4f} ; gamma moyen {a['gamma'].mean():.3f} vs {b['gamma'].mean():.3f}")
    # retour apres le trouble : temps pour que |E-O| lisse repasse sous 1.2 x son niveau 40-80
    if 'trouble' in ra:
        for nm,d in ((ra,a),(rb,b)):
            e=d['err']; tt=d['t']; base=np.nanmean(e[(tt>=40)&(tt<80)])
            k=np.convolve(np.nan_to_num(e),np.ones(20)/20,mode='same'); i=np.where((tt>=110)&(k<1.2*base))[0]
            Am=d['A'][:n].mean(1); baseA=Am[(t>=40)&(t<80)].mean(); kA=np.convolve(Am,np.ones(20)/20,mode='same'); j=np.where((t>=110)&(np.abs(kA-baseA)<0.02*baseA))[0]
            print(f"     {nm}: retour de l'erreur sous 1.2x base a t={tt[i[0]] if len(i) else None} ; retour de l'amplitude a 2% de sa base a t={t[j[0]] if len(j) else None}")
d=L['trouble_ref']; e=(d['E']-d['O']); n=min(len(d['t']),len(e)); t=d['t'][:n]
for (x,y) in [(40,80),(80,110)]:
    m=(t>=x)&(t<y); print(f"erreur signee {x}-{y}: moyenne {e[:n][m].mean():+.1e} contre |.| moyen {np.abs(e[:n][m]).mean():.1e} ; changement de signe d'un pas au suivant : {100*np.mean(np.sign(e[:n][m][1:])!=np.sign(e[:n][m][:-1])):.0f} %")
