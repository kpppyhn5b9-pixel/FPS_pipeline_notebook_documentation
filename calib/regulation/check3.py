import numpy as np, pandas as pd
N=100; dt=0.1; import sys; run=sys.argv[1]; L=sys.argv[2].rstrip('/')+'/'  # identifiant du run, dossier logs
F=np.array([pd.read_csv(f'{L}f_n_{n}_{run}.csv').iloc[:,-1].values for n in range(N)]).T
sig=2*np.pi*(np.arange(N)%5)/5
theta=2*np.pi*np.cumsum(F*dt,axis=0)+sig
z=np.exp(1j*theta); R=np.ones(theta.shape)
for n in range(N-1): R[:,n]=np.abs(0.5*(z[:,(n-1)%N]+z[:,n+1]))
t=np.arange(F.shape[0])*dt
ile=np.arange(44,57); dehors=np.r_[np.arange(5,35),np.arange(65,95)]
d=pd.read_csv(f'{L}{run}.csv')
print("fenetre      | Rloc ilot(44-56) | Rloc dehors | ordre ilot |R_13| | sigma_Rloc | garde | part saillante | m_max | silence | rappel | dispersion")
for a,b in [(30,60),(60,70),(70,100),(100,130),(130,140),(140,170),(170,200),(200,230)]:
    m=(t>=a)&(t<b); dm=(d.t>=a)&(d.t<b)
    oi=np.abs(z[m][:,ile].mean(1)).mean()
    print(f"{a:3d}-{b:<3d}      |      {R[m][:,ile].mean():.3f}       |    {R[m][:,dehors].mean():.3f}    |   {oi:.3f}         |   {R[m][:,:99].std(1).mean():.3f}    | {d.attention_garde[dm].mean():.2f}  |     {d.attention_salient_share[dm].mean():.3f}      | {d.attention_m_max[dm].max():.2f}  |  {d.attention_silence[dm].mean():.2f}   |  {d.attention_rappel[dm].mean():.2f}  | {d.dispersion_norm[dm].mean():.4f}")
print("ordre attendu pour 13 phases au hasard :", round(np.sqrt(np.pi)/2/np.sqrt(13),3))
print("frequences ilot, pendant (100-130):", np.round(F[(t>=100)&(t<130)][:,ile].mean(0),2))
print("frequences ilot, avant  (30-60)   :", np.round(F[(t>=30)&(t<60)][:,ile].mean(0),2))
print(d[['t','attention_rappel','attention_rappel_etat','attention_porte','attention_m_max','attention_silence']].iloc[1300:2300:100].to_string())
