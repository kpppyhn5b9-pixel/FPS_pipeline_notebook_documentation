"""Le carrefour du tempo se deplace-t-il avec le substrat ? Meme banc que an_k.py (240 u.t. de texte a chaque tempo),
quatre sources rejouees depuis les ecoutes enregistrees du depot : modele, tenu (memes durees, sans les mots),
vierge (transformer aux poids aleatoires), temoin (ne tient rien d'un token au suivant). Graine 12345.
usage: an_k2.py   (fichiers k_k<k>d_s12345.npz pour le modele, k_k<k>d_<source>_s12345.npz pour les autres)"""
import os, sys, numpy as np
D=os.environ.get('FPS_OUT', os.path.dirname(os.path.abspath(__file__))); ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
KS=(2,4,8,12,20,32); SRC=('vierge','modele','tenu','temoin'); S=os.path.join(ROOT,'calib','attention_sources')
FICH={'modele':'ecoute_modele_ATTENTION_soutien_k12_d0_12345','temoin':'ecoute_temoin_ATTENTION_soutien_k12_d0_12345','vierge':'ecoute_vierge_ATTENTION_soutien_k4_d0_12345','tenu':'ecoute_tenu_ATTENTION_soutien_k12_d0_12345'}
def lire(src, k, s=12345):
    f=D+(f'/k_k{k}d_s{s}.npz' if src=='modele' else f'/k_k{k}d_{src}_s{s}.npz')
    if not os.path.exists(f): return None
    d=np.load(f,allow_pickle=True); t=d['t']; T0=float(d['T_DEB']); T1=T0+240.0; rp=(t>=60)&(t<T0); tx=(t>=T0+40)&(t<T1); ap=(t>=T1)&(t<T1+60)
    ctx=np.nan_to_num(d['ctx'].astype(float)); m=np.nan_to_num(d['m'][(t>=T1-10)&(t<T1)].astype(float)).mean(0); rap=d['rappel']
    return dict(ilot=100*float(np.mean(ctx[tx].sum(1)>0)), v1=float((m>0.1).sum()), v3=float((m>0.3).sum()), m=float(m.max()), w=float(np.nanmean(d['w'][tx])),
        act=float(np.nanmean(d['act_rel'][tx])), sur=float(np.nanmean(d['surprise'][tx])/np.nanmean(d['surprise'][rp])), rap=100*float(np.mean(np.isfinite(rap[ap]))))
if __name__=='__main__':
    print("CE QUE CHAQUE SOURCE TIENT : ressemblance d'une voix a elle-meme, L tokens plus tard (moyenne des 100 voix, 600 premiers tokens)")
    print("  source  |  +1     +2     +4     +8     +16    +32")
    for n in SRC:
        I=np.load(os.path.join(S,FICH[n]+'.npz'),allow_pickle=True)['I_tok'][:600].astype(float); I=I-I.mean(0); v=(I**2).mean(0)
        print(f"  {n:7s} | "+'  '.join(f"{float(np.mean((I[:-L]*I[L:]).mean(0)/v)):+.2f}" for L in (1,2,4,8,16,32)))
    f=lambda x,fm: (fm%x) if x is not None else '  -  '
    for key,titre,fm in (('ilot',"L'ENTREE DESIGNE QUELQUE CHOSE (% du temps, t = 140-340)",'%4.0f %%'),('v1',"VOIX CHERIES A LA FIN DU TEXTE (m > 0.1)",'%4.0f  '),('v3',"VOIX CHERIES A LA FIN DU TEXTE (m > 0.3)",'%4.0f  '),
                         ('m',"m MAX A LA FIN DU TEXTE",'%5.2f '),('w',"BIEN-ETRE w PENDANT LE TEXTE",'%5.2f '),('act',"ACTIVITE DU MOTEUR PENDANT LE TEXTE (repos = 1)",'%5.2f '),('sur',"SURPRISE DU CHOEUR (rapport au repos)",'x%4.2f '),('rap',"RAPPEL DANS LES 60 u.t. DE SILENCE (% du temps)",'%4.0f %%')):
        print(f"\n{titre}\n  source  | "+' | '.join(f"k={k:<4d}" for k in KS))
        for n in SRC:
            L=[lire(n,k) for k in KS]
            if not any(L): continue
            print(f"  {n:7s} | "+' | '.join(f"{f(x[key] if x else None,fm):6s}" for x in L))
    print("\nLE CARREFOUR DE CHAQUE SOURCE : le tempo ou l'entree designe quelque chose 28 % du temps (la valeur de la source modele a k = 12, le reglage fait a la main)")
    for n in SRC:
        pts=[(k,lire(n,k)) for k in KS]; pts=[(k,x['ilot'],x['v1'],x['v3'],x['m']) for k,x in pts if x]
        if len(pts)<2: continue
        kc=None
        for (k0,a0,*_),(k1,a1,*_) in zip(pts[:-1],pts[1:]):
            if (a0-28)*(a1-28)<=0 and a0!=a1: kc=float(np.exp(np.log(k0)+(28-a0)/(a1-a0)*(np.log(k1)-np.log(k0)))); break
        lo,hi=pts[0],pts[-1]
        print(f"  {n:7s} : "+(f"k = {kc:.0f} environ" if kc else (f"au-dessus de 28 % des k = {lo[0]} ({lo[1]:.0f} %)" if lo[1]>28 else f"pas atteint a k = {hi[0]} ({hi[1]:.0f} %)")))
    # --- une cible moins arbitraire que 28 % ? (question d'Andrea) : la cloche, l'activite, le contraste de l'attachement, le rappel
    def autres(src, k, s=12345):
        f=D+(f'/k_k{k}d_s{s}.npz' if src=='modele' else f'/k_k{k}d_{src}_s{s}.npz')
        if not os.path.exists(f): return None
        d=np.load(f,allow_pickle=True); t=d['t']; rp=(t>=60)&(t<100); tx=(t>=140)&(t<340)
        m=np.nan_to_num(d['m'][(t>=330)&(t<340)].astype(float)).mean(0); p=m/m.sum() if m.sum()>0 else None
        return dict(cl=float(np.nanmean(d['disp'][tx])), clr=float(np.nanmean(d['disp'][tx])/np.nanmean(d['disp'][rp])), contr=float(np.sort(m)[-5:].mean()-np.median(m)),
                    neff=(float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))) if p is not None else None))
    for key,titre,fm in (('cl',"CLOCHE PENDANT LE TEXTE (bande 0.0126-0.0197)",'%.4f'),('clr',"CLOCHE PENDANT LE TEXTE / CLOCHE AU REPOS",'x%.2f '),
                         ('contr',"CONTRASTE DE L'ATTACHEMENT (moyenne des 5 voix les plus cheries - mediane)",'%.2f  '),('neff',"NOMBRE EFFECTIF DE VOIX CHERIES (exp de l'entropie de m)",'%4.0f  ')):
        print(f"\n{titre}\n  source  | "+' | '.join(f"k={k:<4d}" for k in KS))
        for n in SRC:
            L=[autres(n,k) for k in KS]
            if any(L): print(f"  {n:7s} | "+' | '.join(f"{f(x[key] if x else None,fm):6s}" for x in L))
    print("\nLE TEMPO OU LE RAPPEL DEVIENT PLEIN (premier k teste ou le rappel couvre au moins 90 % du silence final), a cote du carrefour a 28 %")
    for n in SRC:
        L=[(k,lire(n,k)) for k in KS]; kp=next((k for k,x in L if x and x['rap']>=90), None); print(f"  {n:7s} : rappel plein a partir de k = {kp}")
