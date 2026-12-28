"""(28/12/2026) Le signal « ce que je tiens se laisse-t-il tenir ? » rendu a chaque voix, pour la sonde x (hors moteur).
Le moteur (dynamics.attention_lectures, observation du 27/12) rend UN resserrement par pas, tous ilots confondus. Ici la meme lecture est
faite ilot par ilot, et chaque voix recoit celle de son ilot : dispersion des rythmes de l'ilot apres le geste / avant le geste, ponderee
par la saillance (< 1 : le geste rassemble ; > 1 : il ecarte). Une voix seule, ou hors de tout ilot, n'a pas de lecture (NaN).
Rien n'est change dans le moteur : les bancs enveloppent `dynamics.attention_lectures` en memoire et l'appellent telle quelle."""
import numpy as np

def par_voix(fn_avant, fn_apres, s, threshold, ilots):
    Fa=np.asarray(fn_avant,dtype=float); Fb=np.asarray(fn_apres,dtype=float); s=np.asarray(s,dtype=float)
    r=np.full(len(s),np.nan); taille=np.zeros(len(s),dtype=np.int16)
    for comp in ilots(s, threshold):
        comp=np.asarray(comp); taille[comp]=len(comp)
        if len(comp)<2: continue
        sc=s[comp]; w=max(float(np.sum(sc)),1e-12)
        va=float(np.sum(sc*(Fa[comp]-np.sum(sc*Fa[comp])/w)**2)); vb=float(np.sum(sc*(Fb[comp]-np.sum(sc*Fb[comp])/w)**2))
        if va>1e-18: r[comp]=np.sqrt(vb/va)
    return r, taille

def envelopper(dynamics, X):
    """Enveloppe dynamics.attention_lectures : meme appel, meme retour ; range dans X la lecture par voix de chaque pas."""
    _al=dynamics.attention_lectures
    def al(fn_avant, fn_apres, f_nat, theta, s, threshold=0.05):
        out=_al(fn_avant, fn_apres, f_nat, theta, s, threshold)
        r,t=par_voix(fn_avant, fn_apres, s, threshold, dynamics.attention_islands); X['r'].append(r); X['n'].append(t); X['agg'].append(float(out['resserrement'])); return out
    dynamics.attention_lectures=al
