import sys, numpy as np
import os; sys.path.insert(0, os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))); import metrics, dynamics
W=50; STEP=10; N=100; ile=np.arange(44,57)
def analyse(k):
    d=np.load(f's1_{k}.npz',allow_pickle=True); A,O,E,F,t,filt=d['A'],d['O'],d['E'],d['F'],d['t'],d['filt']
    n=min(len(A),len(O),len(E),len(F),len(t)); rows=[]
    for i in range(W, n, STEP):
        a,o,e,f=A[i-W:i],O[i-W:i],E[i-W:i],F[i-W:i]
        m_err=(np.abs(e-o)/np.maximum(np.abs(a),1e-9)).mean(0)
        m_eff=dynamics.compute_perception_deficit('effort',o,a,f,0.1)
        m_flu=np.array([metrics.compute_fluidity(f[:,j]) for j in range(N)])
        w={'erreur':dynamics._echelle_attention(m_err),'effort':dynamics._echelle_attention(m_eff),'fluidite':dynamics._echelle_attention(1-m_flu)}
        ws=w.get(filt[i-1],np.ones(N))
        rows.append((t[i-1],filt[i-1], m_err.mean(),(w['erreur']*m_err).mean(),(ws*m_err).mean(), m_eff.mean(),(w['effort']*m_eff).mean(),(ws*m_eff).mean(),
                     m_flu.mean(),(w['fluidite']*m_flu).mean(),(ws*m_flu).mean(), m_err[ile].mean()/m_err.mean(), m_eff[ile].mean()/m_eff.mean(), w['effort'][ile].mean(), w['erreur'][ile].mean()))
    return rows
names=['erreur simple','erreur ponderee (ses poids)','erreur via filtre du switch','activite simple','activite ponderee','activite via switch','fluidite simple','fluidite ponderee','fluidite via switch']
for k,lab in [('calme','FOYER CALME'),('epuisant','FOYER EPUISANT g12345'),('epuisant_s7','FOYER EPUISANT g7'),('trouble','TROUBLE GLOBAL')]:
    R=analyse(k); T=np.array([r[0] for r in R]); X=np.array([[r[j] for j in range(2,11)] for r in R]); fl=np.array([r[1] for r in R])
    rest=(T>=35)&(T<60); tr=(T>=65)&(T<130); ap=(T>=140)&(T<170)
    print(f"\n=== {lab} (present de t=60 a 130) ===")
    on=T[(fl!='neutre')&(T>=60)]; print("filtre du switch engage :", {f:(round(float(T[(fl==f)&(T>=60)].min()),1),round(float(T[(fl==f)&(T>=60)].max()),1)) for f in set(fl[(T>=60)])-{'neutre'}} or 'jamais apres t=60')
    print(f"{'mesure':30s} | repos  | pendant | rapport | delai de detection (u.t. apres t=60)")
    for j,nm in enumerate(names):
        x=X[:,j]; mu,sdv=x[rest].mean(),x[rest].std(); sign=-1 if 'fluid' in nm else 1
        idx=np.where((T>=60)&(sign*(x-mu)>3*sdv))[0]
        print(f"{nm:30s} | {mu:.4f} | {x[tr].mean():.4f}  | x{x[tr].mean()/mu:.2f}   | {round(float(T[idx[0]]-60),1) if len(idx) else 'non detecte'}")
    Z=np.array([[r[11],r[12],r[13],r[14]] for r in R])
    print(f"zone du foyer (44-56) / choeur : erreur x{Z[tr,0].mean():.2f}, activite x{Z[tr,1].mean():.2f} ; poids moyen de la zone : filtre effort {Z[tr,2].mean():.2f}, filtre erreur {Z[tr,3].mean():.2f}  (1 = aucun accent)")
