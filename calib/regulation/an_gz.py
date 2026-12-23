import sys, os; sys.argv=[sys.argv[0]]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'an_g2.py')).read().split("if __name__=='__main__':")[0])
def exces(k, zone):
    """part des pas ou G recoit un exces non nul, au repos et pendant (recalcul hors pipeline, memes formules)."""
    d,n=L(k); A,F,t=d['A'][:n],d['F'][:n],d['t'][:n]; X=xs(A,F,t); Xa=np.abs(X); i0=np.argmax(t>=20.0); i1=np.argmax(t>=40.0)
    h=np.nanmean(Xa[i0:i1],0); act=np.zeros(Xa.shape,bool)
    for i in range(i1,n):
        act[i]=Xa[i]>zone*h; h=h+(dt/40.0)*(np.minimum(Xa[i],3*h)-h)
    r=(t>=110)&(t<T0); p=(t>=155)&(t<T1); return 100*act[r].mean(), 100*act[p].mean()
SEEDS=[('','12345'),('_s7','7'),('_s777','777')]
def dispo(k): return os.path.exists(D+f'/g2_{k}.npz')
print("PAN COMPOSANTES DE BASE. Chaque case : graines 12345 / 7 / 777 (vide si le bras n'a pas tourne).")
for cond,titre in (('trouble','TROUBLE GLOBAL'),('epuisant','FOYER EPUISANT')):
    print(f"\n=== {titre} ===")
    print(f"{'bras':8s} | ondulation au repos        | surprise au repos          | surprise pendant           | erreur relative pendant    | cloche pendant                | amplitude pendant")
    for b in ('ref','Gs3','Gz1','Gz2'):
        R=[base(f'{cond}_{b}{s}') if dispo(f'{cond}_{b}{s}') else None for s,_ in SEEDS]
        f=lambda key,fmt: ' / '.join((fmt.format(r[key]) if r else '  -  ') for r in R)
        print(f"{b:8s} | {f('ond','{:.3f}'):26s} | {f('xr','{:.3f}'):26s} | {f('xp','{:.3f}'):26s} | {f('ep','{:.3f}'):26s} | {f('cl_p','{:.4f}'):29s} | {f('Ap','{:.4f}')}")
print("\nPAN ATTENTION (foyer calme puis silence)")
print(f"{'bras':8s} | coherence de l'ilot        | cloche pendant                | m appris            | bien-etre           | silence apres (u.t.)   | ilot au rappel       | porte               | lieu")
for b in ('ref','Gs3','Gz1','Gz2'):
    R=[attention(f'calme_{b}{s}') if dispo(f'calme_{b}{s}') else None for s,_ in SEEDS]
    f=lambda key,fmt: ' / '.join((fmt.format(r[key]) if (r and r[key] is not None) else '  -  ') for r in R)
    print(f"{b:8s} | {f('Ri','{:.3f}'):26s} | {f('cl','{:.4f}'):29s} | {f('m','{:.2f}'):19s} | {f('w','{:.2f}'):19s} | {f('ts','{}'):22s} | {f('Rr','{:.3f}'):20s} | {f('porte','{:.2f}'):19s} | {f('lieu','{:.0f}')}")
print("\nPart des pas ou G recoit un exces non nul (repos > pendant), graine 12345 :")
for cond in ('trouble','epuisant'):
    for b,zv in (('Gz1',1.0),('Gz2',2.0)):
        if dispo(f'{cond}_{b}'): r,p=exces(f'{cond}_{b}',zv); print(f"   {cond:9s} {b} : {r:.0f} % > {p:.0f} %")
