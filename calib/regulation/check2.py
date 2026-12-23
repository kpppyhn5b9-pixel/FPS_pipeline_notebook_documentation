import glob, numpy as np, pandas as pd
N=100; dt=0.1
import sys; run=sys.argv[1]  # identifiant du run, ex. run_AAAAMMJJ-HHMMSS_FPS_seed12345
F=[]
for n in range(N):
    d=pd.read_csv(f'{sys.argv[2]}/f_n_{n}_{run}.csv')
    F.append(d.iloc[:,-1].values)
F=np.array(F).T   # (T, N)
print("fn shape",F.shape, " f moyen par strate (0..9):", np.round(F[2000:].mean(0)[:10],3), " ...(90..99):", np.round(F[2000:].mean(0)[90:],3))
sig=2*np.pi*(np.arange(N)%5)/5
def rloc(theta):
    z=np.exp(1j*theta); R=np.ones(theta.shape)
    # voisins : n-1 et n+1 (strate 0 : 1 et 99 ; strate 99 : aucun -> 1.0)
    for n in range(N-1):
        R[...,n]=np.abs(0.5*(z[...,(n-1)%N]+z[...,n+1]))
    return R
theta=2*np.pi*np.cumsum(F*dt,axis=0)+sig
R=rloc(theta)[2000:]
print("REEL (fn logguees, sans le petit terme phi_n(t)) : mu_Rloc=%.4f  sigma_Rloc inst. moyen=%.4f"%(R.mean(), R.std(1).mean()))
print("   2/pi = %.4f ; ecart-type theorique de |cos| pour phases independantes = %.4f"%(2/np.pi, np.sqrt(0.5-4/np.pi**2)))
Rm=R[:, :99].mean(0)
print("   Rloc moyen par strate : min %.3f  max %.3f  std %.3f ; strates >0.8 : %d ; <0.5 : %d"%(Rm.min(),Rm.max(),Rm.std(),(Rm>0.8).sum(),(Rm<0.5).sum()))
# temoin nul : oscillateurs NON couples, frequence constante = moyenne de la strate
fbar=F[2000:].mean(0)
t=np.arange(F.shape[0])*dt
th0=2*np.pi*np.outer(t,fbar)+sig
R0=rloc(th0)[2000:]
print("NUL (aucun couplage, freq. constantes = moyennes) : mu_Rloc=%.4f  sigma_Rloc=%.4f"%(R0.mean(), R0.std(1).mean()))
# temoin nul 2 : phases tirees au hasard
rng=np.random.default_rng(0)
R1=rloc(rng.uniform(0,2*np.pi,size=(3000,N)))
print("HASARD (phases uniformes independantes)           : mu_Rloc=%.4f  sigma_Rloc=%.4f"%(R1.mean(), R1.std(1).mean()))
# ordre global
print("Ordre global |<e^{i theta}>| : reel %.3f ; nul %.3f ; hasard attendu ~%.3f"%(np.abs(np.exp(1j*theta[2000:]).mean(1)).mean(), np.abs(np.exp(1j*th0[2000:]).mean(1)).mean(), np.sqrt(np.pi)/2/np.sqrt(N)))
# ecart de frequence entre les deux voisines de chaque strate
df=np.abs(fbar[2:]-fbar[:-2])
print("Ecart de frequence moyen entre voisines n-1 et n+1 : mediane %.3f Hz, min %.4f"%(np.median(df), df.min()))
