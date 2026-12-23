"""« Ce qui reste » hors boucle : la fonction du moteur dynamics.cherished_context ne lit que l'entree et son propre
etat. On peut donc la faire tourner seule sur un flux de tokens, a n'importe quel tempo, sans le reste du moteur."""
import os, sys, json, numpy as np
ROOT=os.environ.get('FPS_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, ROOT)
import dynamics
CFG=json.load(open(os.path.join(ROOT,'config.json'))); A=CFG['attention']; AT=A.get('attachement',{})
P=dict(tau_c=float(AT.get('tau_c',5.0)), saliency_scale=float(A.get('saliency_scale',0.5)), seuil=float(AT.get('seuil_contexte',0.5)), seuil_relatif=float(AT.get('seuil_relatif',0.0)))
DT=float(CFG['system']['dt']); SRC=os.path.join(ROOT,'calib','attention_sources')
def source(*noms):
    return np.concatenate([np.load(os.path.join(SRC,n+'.npz'),allow_pickle=True)['I_tok'].astype(float) for n in noms],axis=0)
SOURCES={'modele':('ecoute_modele_ATTENTION_soutien_k12_d0_12345','ecoute_modele_ATTENTION_enquetes_gepetto_k12_d0_12345'),
         'tenu':('ecoute_tenu_ATTENTION_soutien_k12_d0_12345',), 'vierge':('ecoute_vierge_ATTENTION_soutien_k4_d0_12345',),
         'temoin':('ecoute_temoin_ATTENTION_soutien_k12_d0_12345','ecoute_temoin_melange_ATTENTION_soutien_k4_d0_12345')}
class Ecoute:
    """L'etat de cherished_context, nourri pas a pas. repos(n) : n pas sans texte ; lire(I, ptr, k, duree) : un passage."""
    def __init__(self, N=100): self.st={'I_bar':None,'ctx':np.zeros(N,bool),'ctx_run':np.zeros(N),'ctx_now':np.zeros(N,bool)}; self.N=N
    def pas(self, In): return dynamics.cherished_context(self.st, In, DT, P['tau_c'], P['saliency_scale'], P['seuil'], P['seuil_relatif'])
    def repos(self, n):
        for _ in range(int(n)): self.pas(np.zeros(self.N))
    def lire(self, I, ptr, k, duree):
        """Lit a partir du token ptr, k pas par token, pendant `duree` u.t. Renvoie (ctx par pas, prochain token). S'arrete si le texte manque."""
        n=int(round(duree/DT)); out=[]
        for j in range(n):
            i=ptr+j//k
            if i>=len(I): break
            out.append(self.pas(I[i]).copy())
        return np.array(out,dtype=bool), ptr+(len(out)+k-1)//k
