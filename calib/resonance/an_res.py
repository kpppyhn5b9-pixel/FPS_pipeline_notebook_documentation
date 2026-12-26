"""Lecture du banc de resonance : pour chaque graine, le meme foyer pose sur le lieu tenu et sur le lieu disperse, chacun compare
au MEME lieu dans le temoin sans entree (meme graine).
  0. temoin de neutralite : avant le foyer (t < 200), le run est-il identique au temoin au bit pres ?
  1. ce que le geste fait au lieu (200-260) : coherence du groupe |Z|, delai pour atteindre 0.5, accrochage des voisines,
     resserrement des rythmes, deplacement des rythmes (le cout du geste), amplitude, saillance, surprise ;
  2. ce que ca fait a son corps entier : activite relative, bien-etre w, fluidite, cloche ;
  3. ce qu'elle en retient : voix designees (porte), m et m_long sur le lieu a t = 260 ;
  4. apres (260-fin) : delai du silence, part du silence en rappel, le lieu rappele recouvre-t-il le foyer, m a la fin.
usage: an_res.py <dossier> <largeur> <graine:centre_tenu:centre_disperse> [...]      (fichiers res_tem_s<g>.npz, res_l<largeur>_tenu_s<g>.npz, ..._disp_...)"""
import sys, numpy as np
D=sys.argv[1]; W=float(sys.argv[2]); L=('%g'%W)
def bosse(N,c): return np.exp(-0.5*((np.arange(N)-c)/W)**2)
def Zt(th,b): return np.abs((b*np.exp(1j*th)).sum(1))/b.sum()
def plv(th): return np.abs(np.exp(1j*(th[:,:-1]-th[:,1:])).mean(0))
def lis(x,k=10): return np.convolve(x,np.ones(k)/k,mode='same')
def lire(d,T,c):
    t=d['t']; N=d['A'].shape[1]; b=bosse(N,c); zz=b>0.5; T0,T1=float(d['T0']),float(d['T1']); pres=(t>=T0)&(t<T1); fin=(t>=T1-20)&(t<T1); tard=(t>=T0+30)&(t<T1); apres=t>=T1
    r={}; Z=Zt(d['theta'],b); ZT=Zt(T['theta'],b); r['Z']=Z[pres].mean(); r['Z_tem']=ZT[pres].mean(); r['Z_fin']=Z[fin].mean(); r['Z_max']=lis(Z)[pres].max()
    i=np.where(pres&(lis(Z)>=0.5))[0]; r['delai05']=(t[i[0]]-T0) if len(i) else np.nan
    pz=zz[:-1]&zz[1:]; p=plv(d['theta'][tard])[pz]; pT=plv(T['theta'][tard])[pz]; r['plv']=p.mean(); r['plv_tem']=pT.mean(); r['acc']=100*(p>0.8).mean(); r['acc_tem']=100*(pT>0.8).mean()
    r['resser']=d['F'][fin][:,zz].mean(0).std()/max(T['F'][fin][:,zz].mean(0).std(),1e-12)
    r['cout']=100*np.mean(np.abs(d['F'][pres][:,zz]-T['F'][pres][:,zz])/T['F'][pres][:,zz])
    r['A']=d['A'][pres][:,zz].mean()/T['A'][pres][:,zz].mean(); r['s']=np.nanmean(d['s'][pres][:,zz]); r['u']=np.nanmean(d['u'][pres][:,zz])/np.nanmean(T['u'][pres][:,zz])
    m5=(t>=T0+5)&(t<T1)
    r['act']=np.nanmean(d['act_rel'][m5]); r['act_tem']=np.nanmean(T['act_rel'][m5]); r['w']=np.nanmean(d['w'][m5]); r['w_tem']=np.nanmean(T['w'][m5])
    r['fl_min']=np.nanmin(d['fluid'][pres]); r['disp']=np.nanmean(d['disp'][pres])/np.nanmean(T['disp'][pres]); r['garde']=np.nanmean(d['garde'][pres])
    cx=np.nan_to_num(d['ctx'])>0.5; r['ctx_n']=cx[pres].sum(1).mean(); r['ctx_part']=100*cx[pres].any(1).mean()
    k=np.where(t<T1)[0][-1]; r['m']=float(np.nanmean(d['m'][k][zz])); r['m_max']=float(np.nanmax(d['m'][k])); r['ml']=float(np.nanmean(d['m_long'][k][zz])); r['n01']=int((np.nan_to_num(d['m'][k])>0.1).sum())
    sil=np.nan_to_num(d['silence'])>0.5; j=np.where(apres&sil)[0]; r['sil']=(t[j[0]]-T1) if len(j) else np.nan
    rap=np.nan_to_num(d['rappel'])>0.5; r['rappel']=100*rap[apres&sil].mean() if (apres&sil).any() else np.nan
    rc=d['rc'][apres]; r['rc_lieu']=100*np.mean([row[zz].any() for row in rc[rc.any(1)]]) if rc.any() else np.nan
    r['m_fin']=float(np.nanmean(d['m'][-1][zz])); r['ml_fin']=float(np.nanmean(d['m_long'][-1][zz]))
    av=t<T0; r['neutre']=all(np.array_equal(np.nan_to_num(d[key][av]),np.nan_to_num(T[key][av])) for key in ('theta','A','F','u','s','m','act_rel','fluid'))
    return r
LIG=[('Z',"coherence du groupe |Z| pendant (temoin : %(Z_tem).2f)",'%.2f'),('Z_fin',"   les 20 dernieres u.t.",'%.2f'),('delai05',"   delai pour atteindre 0.5 (u.t.)",'%.1f'),
     ('plv',"accrochage moyen des voisines, 230-260 (temoin : %(plv_tem).2f)",'%.2f'),('acc',"   paires accrochees > 0.8, en %% (temoin : %(acc_tem).0f)",'%.0f'),
     ('resser',"ecart des rythmes dans le lieu, x temoin",'%.2f'),('cout',"deplacement des rythmes, %% (le cout du geste)",'%.1f'),('A',"amplitude du lieu, x temoin",'%.2f'),
     ('s',"saillance moyenne du lieu",'%.2f'),('u',"surprise du lieu, x temoin",'%.2f'),('garde',"garde (frein de l'attention)",'%.2f'),
     ('act',"activite relative du corps (temoin : %(act_tem).3f)",'%.3f'),('w',"bien-etre w (temoin : %(w_tem).3f)",'%.3f'),('fl_min',"fluidite au plus bas",'%.3f'),('disp',"cloche, x temoin",'%.2f'),
     ('ctx_n',"voix designees par la porte (moyenne)",'%.1f'),('ctx_part',"   part du temps ou la porte designe, %%",'%.0f'),('m',"m moyen sur le lieu a t = 260",'%.3f'),('ml',"m_long moyen sur le lieu a t = 260",'%.3f'),
     ('n01',"voix a m > 0.1 a t = 260",'%d'),('sil',"delai du silence apres le foyer (u.t.)",'%.1f'),('rappel',"part du silence en rappel, %%",'%.0f'),('rc_lieu',"   le lieu rappele recouvre le foyer, %% des pas de rappel",'%.0f'),
     ('m_fin',"m moyen sur le lieu a la fin",'%.3f'),('ml_fin',"m_long moyen sur le lieu a la fin",'%.3f')]
tout=[]
for spec in sys.argv[3:]:
    g,ct,cd=spec.split(':'); T=np.load(f'{D}/res_tem_s{g}.npz'); a=lire(np.load(f'{D}/res_l{L}_tenu_s{g}.npz'),T,float(ct)); b=lire(np.load(f'{D}/res_l{L}_disp_s{g}.npz'),T,float(cd)); tout.append((a,b))
    print(f"\n=== graine {g} · largeur {L} · lieu tenu (centre {ct}) | lieu disperse (centre {cd}) · identique au temoin avant t = 200 : {'oui' if a['neutre'] else 'NON'} | {'oui' if b['neutre'] else 'NON'}")
    for key,lab,fmt in LIG:
        l1=lab%a if '%(' in lab else lab.replace('%%','%'); print(f"  {l1:68s} {fmt%a[key]:>8s} | {fmt%b[key]:>8s}" + (f"   (lieu disperse, {(lab[lab.index('(temoin')+1:]%b)}" if '%(' in lab else ''))
print(f"\n=== les {len(tout)} graines : tenu | disperse (moyenne, et le sens dans chaque graine : > tenu au-dessus, < en dessous, = a moins de 1 %)")
for key,lab,fmt in LIG:
    A=np.array([a[key] for a,b in tout],float); B=np.array([b[key] for a,b in tout],float); sens=''.join('?' if not (np.isfinite(x) and np.isfinite(y)) else ('=' if abs(x-y)<=0.01*max(abs(x),abs(y),1e-12) else ('>' if x>y else '<')) for x,y in zip(A,B))
    lab2=lab.split(' (temoin')[0].replace('%%','%'); print(f"  {lab2:62s} {fmt%np.nanmean(A):>8s} | {fmt%np.nanmean(B):>8s}   {sens}")
