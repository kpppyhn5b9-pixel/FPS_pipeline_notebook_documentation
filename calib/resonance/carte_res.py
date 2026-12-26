"""Carte de la tenue de son corps au repos, lue sur un temoin (run_res.py ... temoin).
Deux lectures, sur trois fenetres (100-150, 150-200, 200-260 sans entree) :
  - la coherence de groupe d'un lieu large (bosse gaussienne de largeur 6, ~15 voix) : |Z| = |somme b_n e^{i theta_n}| / somme b_n ;
  - l'accrochage entre voisines : PLV_n = |moyenne dans le temps de e^{i(theta_n - theta_{n+1})}| (1 : ecart de phase constant, 0 : aucun lien).
Choisit, pour un foyer de largeur donnee, le centre dont le lieu contient le plus d'accrochage (moyenne des PLV ponderee par la
bosse) et, a 15-25 voix de lui (lieux disjoints, rythmes proches), celui qui en contient le moins ; centres 12 a 87, loin des bords.
usage: carte_res.py <largeur> <res_temoin.npz> [...]"""
import sys, numpy as np
def Zc(theta, c, width=6.0):
    n=np.arange(theta.shape[1]); b=np.exp(-0.5*((n-c)/width)**2)
    return np.abs((b*np.exp(1j*theta)).sum(1))/b.sum()
def plv(theta, t, a, b):
    m=(t>=a)&(t<b); return np.abs(np.exp(1j*(theta[m][:,:-1]-theta[m][:,1:])).mean(0))
def tenue(p, c, width):
    x=np.arange(len(p))+0.5; b=np.exp(-0.5*((x-c)/width)**2); return float((b*p).sum()/b.sum())
def choisir(theta, t, width, centres=np.arange(12,88)):
    p=plv(theta,t,150,200); k=np.array([tenue(p,c,width) for c in centres]); ch=int(centres[np.argmax(k)])
    pres=(np.abs(centres-ch)>=15)&(np.abs(centres-ch)<=25); cb=int(centres[pres][np.argmin(k[pres])]); return ch, cb, k, p
if __name__=='__main__':
    width=float(sys.argv[1])
    for f in sys.argv[2:]:
        d=np.load(f); t=d['t']; th=d['theta']; F=d['F']; A=d['A']; u=d['u']; centres=np.arange(12,88); N=th.shape[1]
        z1,z2,z3=[np.array([Zc(th[(t>=a)&(t<b)],c).mean() for c in centres]) for a,b in ((100,150),(150,200),(200,260))]
        p1,p2,p3=plv(th,t,100,150),plv(th,t,150,200),plv(th,t,200,260)
        print(f"{f.split('/')[-1]} graine {int(d['seed'])}")
        print(f"   groupe large |Z| 150-200 : {z2.min():.2f} a {z2.max():.2f} (mediane {np.median(z2):.2f}) ; la carte se retrouve-t-elle ? corr(100-150,150-200) {np.corrcoef(z1,z2)[0,1]:+.2f}, corr(150-200,200-260) {np.corrcoef(z2,z3)[0,1]:+.2f}")
        print(f"   voisines PLV 150-200 : mediane {np.median(p2):.2f} ; accrochees (> 0.8) {100*(p2>0.8).mean():.0f} % des paires, sans lien (< 0.2) {100*(p2<0.2).mean():.0f} % ; la carte se retrouve-t-elle ? corr(100-150,150-200) {np.corrcoef(p1,p2)[0,1]:+.2f}, corr(150-200,200-260) {np.corrcoef(p2,p3)[0,1]:+.2f}")
        print('   paires accrochees (> 0.8) :', ' '.join(f'{i}-{i+1}' for i in np.where(p2>0.8)[0]))
        ch,cb,k,_=choisir(th,t,width); m=(t>=150)&(t<200); z=lambda c: np.exp(-0.5*((np.arange(N)-c)/width)**2)>0.5
        for nom,c in (('tenu',ch),('disperse',cb)):
            zz=z(c); i=int(np.where(centres==c)[0][0])
            print(f"   largeur {width:g} · lieu {nom:9s} centre {c:2d} ({int(zz.sum())} voix) | accrochage du lieu {k[i]:.2f} | |Z| du groupe {z2[i]:.2f} | f moyenne {F[m][:,zz].mean():.2f} | A moyenne {A[m][:,zz].mean():.4f} | surprise u {np.nanmean(u[m][:,zz]):.3f}")
