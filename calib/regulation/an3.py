import numpy as np
dt=0.1
def xenv(A,F,t,birth=20.0,tau_s=2.0,tau_l=40.0):
    X=np.full(A.shape,np.nan); born=False
    for i in range(len(A)):
        if t[i]<birth: continue
        a=A[i]/max(A[i].mean(),1e-12)
        if not born: ap=a.copy(); As=a.copy(); Al=a.copy(); born=True
        kp=np.clip(dt*np.abs(F[i]),0,1); ap=ap+kp*(a-ap); As=As+(dt/tau_s)*(ap-As); Al=Al+(dt/tau_l)*(As-Al)
        X[i]=Al/np.maximum(ap,1e-9)-1
    return X
def load(k):
    d=np.load(k+'.npz',allow_pickle=True); n=min(len(d['t']),len(d['A'])); return d,n
print("TROUBLE (bruit d'entree 80-110)")
print("bras        | |x| moyen : 40-80  80-110  110-125  125-170 | retour |x| | A moyen 80-110 | dispersion 40-80 / 80-110 / 125-170 | fluidite 40-80 / 80-110 / 125-170 | activite 80-110")
for k in ['t_ref','trouble_G0','t_Gx','t_Gx3','t_ref_s7','trouble_G0_s7','t_Gx_s7','t_Gx3_s7']:
    d,n=load(k); t=d['t'][:n]; A=d['A'][:n]; F=d['F'][:n]; X=np.abs(xenv(A,F,t)); mx=np.nanmean(X,1)
    w=lambda a,b: np.nanmean(mx[(t>=a)&(t<b)])
    base=w(40,80); sm=np.convolve(np.nan_to_num(mx),np.ones(20)/20,mode='same'); i=np.where((t>=110)&(sm<1.2*base))[0]
    def cw(key,a,b):
        if key not in d.files: return float('nan')
        return np.nanmean(d[key][:n][(t>=a)&(t<b)])
    dk='dispersion_norm' if 'dispersion_norm' in d.files else 'disp'; ak='activite_rel' if 'activite_rel' in d.files else 'act'
    print(f"{k:13s}|            {w(40,80):.4f}  {w(80,110):.4f}  {w(110,125):.4f}   {w(125,170):.4f} |  t={t[i[0]] if len(i) else None}  | {A[(t>=80)&(t<110)].mean():.5f}      | {cw(dk,40,80):.4f} / {cw(dk,80,110):.4f} / {cw(dk,125,170):.4f}            | {cw('fluidity',40,80):.3f} / {cw('fluidity',80,110):.3f} / {cw('fluidity',125,170):.3f}             | {cw(ak,80,110):.2f}")
