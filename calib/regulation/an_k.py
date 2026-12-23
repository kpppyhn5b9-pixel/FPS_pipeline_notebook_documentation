"""Lecture du banc run_k.py : le meme texte (entree d'une ecoute enregistree, source modele) a plusieurs k,
a duree egale (240 u.t. de texte a chaque tempo, donc 2400/k tokens), puis 60 u.t. de silence.
usage: an_k.py [graines...]   (fichiers k_k<k>d_s<seed>.npz)"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import scores_S
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); seeds=[int(s) for s in sys.argv[1:]] or [12345,7]
KS=(2,4,8,12,20,32); TAU_C=5.0; TAU_L=40.0; W=50; PAS=10
def lire(k, s):
    f=D+f'/k_k{k}d_s{s}.npz'
    if not os.path.exists(f): return None
    d=np.load(f,allow_pickle=True); t=d['t']; tok=d['tok']; dt=float(d['dt']); T0=float(d['T_DEB']); A=d['A'].astype(float); F=d['F'].astype(float)
    T1=T0+240.0; rp=(t>=60)&(t<T0); tx=(t>=T0+40)&(t<T1); tx0=(t>=T0)&(t<T1); ap=(t>=T1)&(t<T1+60)
    XS=scores_S.lecture_propre(A,F,d['Al'].astype(float),dt); idx,pv=scores_S.par_voix(A,F,XS,W,PAS); tw=t[idx-1]
    moy=lambda X: np.array([np.nanmean(X[i-W:i],axis=0) for i in idx]); Wt=moy(d['W'].astype(float)); ctx=np.nan_to_num(d['ctx'].astype(float))
    ilot=(moy(ctx)>0.5)|(moy(d['rc'].astype(float))>0.5); wr=(tw>60)&(tw<=T0); wp=(tw>=T0+40)&(tw<T1); sc={}
    for dim in scores_S.DIMS:
        X=pv[dim]; ref=np.nanmean(X[wr],axis=0); ser=scores_S.agreger(X,ref,Wt,None if dim=='erreur' else ilot); sc[dim]=float(np.nanmean(ser[wp]))
    sil=d['silence']; rap=d['rappel']; nvoix=ctx.sum(1)
    ts=(t[ap][np.argmax(sil[ap]>0)]-T1) if (sil[ap]>0).any() else np.nan; okr=np.isfinite(rap)&ap
    # profil dans un token : variation relative de la surprise du choeur selon le pas depuis l'arrivee
    prof=np.nan
    if k>=4:
        pos=(np.round((t-T0)/dt).astype(int))%k; x=d['surprise']; pr=np.array([np.nanmean(x[tx&(pos==j)]) for j in range(k)]); prof=100*(pr.max()-pr.min())/pr.mean()
    return dict(ntok=int(tok[tx0].max()+1), sil=100*np.nanmean(sil[tx]>0), ilot_t=100*np.mean(nvoix[tx]>0), ilot_n=float(nvoix[tx].mean()), m=float(np.nanmax(d['m_max'][tx0])), mfin=float(np.nanmean(d['m_max'][(t>=T1-10)&(t<T1)])),
        act=float(np.nanmean(d['act_rel'][tx])), sur=float(np.nanmean(d['surprise'][tx])/np.nanmean(d['surprise'][rp])), cl=float(np.nanmean(d['disp'][tx])), w=float(np.nanmean(d['w'][tx])),
        e=sc['erreur'], f=sc['fluidite'], a=sc['activite'], ts=float(ts), rap=100*float(np.mean(np.isfinite(rap[ap]))), lieu=(float(np.nanmedian(rap[okr])) if okr.any() else np.nan), prof=float(prof),
        rapt=100*float(np.mean(np.isfinite(rap[tx]))), gam=100*float(np.mean(np.abs(d['gamma'][tx0]-0.1)>1e-9)), repos_act=float(np.nanmean(d['act_rel'][rp])))
if __name__=='__main__':
    f3=lambda L,fm: ' / '.join((fm%x) if x is not None and np.isfinite(x) else '  -  ' for x in L)
    print(f"graines : {' / '.join(map(str,seeds))}. Texte de t = 100 a 340 (240 u.t.) a chaque tempo ; lectures sur 140-340 ; silence final 340-400.")
    lignes=(("tokens lus ; ce qui compte comme present (tau_c = 5 u.t.) ; portee de la memoire longue", lambda k,L: f"{L[0]['ntok'] if L[0] else '-'} tokens ; tenu {TAU_C*10/k:.1f} tokens ; {TAU_L*10/k:.0f} tokens"),
        ("silence entendu pendant le texte (% du temps)", lambda k,L: f3([x['sil'] if x else None for x in L],'%.0f %%')),
        ("un ilot designe par l'entree (% du temps ; voix)", lambda k,L: f3([x['ilot_t'] if x else None for x in L],'%.0f %%')+' ; '+f3([x['ilot_n'] if x else None for x in L],'%.1f')),
        ("m max atteint ; m a la fin du texte", lambda k,L: f3([x['m'] if x else None for x in L],'%.2f')+' ; '+f3([x['mfin'] if x else None for x in L],'%.2f')),
        ("bien-etre w", lambda k,L: f3([x['w'] if x else None for x in L],'%.2f')),
        ("activite du moteur (repos = "+"1) ; surprise du choeur (rapport au repos)", lambda k,L: f3([x['act'] if x else None for x in L],'%.2f')+' ; '+f3([x['sur'] if x else None for x in L],'x%.2f')),
        ("a travers S : erreur ; fluidite ; activite", lambda k,L: f3([x['e'] if x else None for x in L],'x%.2f')+' ; '+f3([x['f'] if x else None for x in L],'x%.2f')+' ; '+f3([x['a'] if x else None for x in L],'x%.2f')),
        ("cloche", lambda k,L: f3([x['cl'] if x else None for x in L],'%.4f')),
        ("surprise a l'interieur d'un token : variation (max - min) / moyenne", lambda k,L: f3([x['prof'] if x else None for x in L],'%.1f %%')),
        ("rappel pendant le texte ; gamma != 0.10 (% des pas)", lambda k,L: f3([x['rapt'] if x else None for x in L],'%.0f %%')+' ; '+f3([x['gam'] if x else None for x in L],'%.0f %%')),
        ("APRES : silence au bout de (u.t.) ; rappel (% des 60 u.t. de silence) ; lieu", lambda k,L: f3([x['ts'] if x else None for x in L],'%.1f')+' ; '+f3([x['rap'] if x else None for x in L],'%.0f %%')+' ; '+f3([x['lieu'] if x else None for x in L],'%.0f')))
    for k in KS:
        L=[lire(k,s) for s in seeds]
        if not any(L): continue
        print(f"\n=== k = {k} : {k/10:.1f} u.t. par token ===")
        for lab,fn in lignes: print(f"  {lab:86s}: {fn(k,L)}")
    print("\n=== CE QUI EST CHERI A LA FIN DU TEXTE (m par voix, moyenne sur t = 330-340) ===")
    print("   k  | voix avec m > 0.1 | voix avec m > 0.3 | somme des m | m max")
    for k in KS:
        L=[]
        for s in seeds:
            f=D+f'/k_k{k}d_s{s}.npz'
            if not os.path.exists(f): L.append(None); continue
            d=np.load(f,allow_pickle=True); t=d['t']; m=np.nan_to_num(d['m'][(t>=330)&(t<340)].astype(float)).mean(0); L.append((float((m>0.1).sum()),float((m>0.3).sum()),float(m.sum()),float(m.max())))
        print(f"  {k:3d} | {f3([x[0] if x else None for x in L],'%.0f'):17s} | {f3([x[1] if x else None for x in L],'%.0f'):17s} | {f3([x[2] if x else None for x in L],'%.2f'):13s} | {f3([x[3] if x else None for x in L],'%.2f')}")
