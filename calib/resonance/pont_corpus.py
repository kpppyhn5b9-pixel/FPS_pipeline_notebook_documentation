"""(28/12/2026) Un CORPUS A PART pour la sonde « la scene dans le pont » (idee d'Andrea) : la prose des notes du depot, lue par le meme
transformer et la meme couche que les textes temoins (calib/textes_sens : Qwen/Qwen2.5-0.5B, couche 12), par passages d'environ 170 mots,
chacun lu seul comme un texte temoin. Sert a apprendre les directions du pont sur autre chose que les textes sur lesquels on les essaie.
TEMOIN : le meme lecteur, applique a A_base.txt, doit redonner les activations rangees dans A_base.npz.
Rien n'est ecrit dans le depot : la sortie (les activations du corpus) va dans le dossier donne. Aucun telechargement (modele en cache).
usage : python pont_corpus.py <dossier de sortie> [nombre de passages, 160 par defaut]"""
import os, sys, re, glob, numpy as np
os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); TS=os.path.join(ROOT,'calib','textes_sens')
MODELE='Qwen/Qwen2.5-0.5B'; COUCHE=12

def passages(n_max, graine=2026, mots_par=170):
    """La prose des notes : paragraphes sans tableaux, titres ni code ; passages d'environ `mots_par` mots, repartis sur les notes."""
    temoins=' '.join(open(f,encoding='utf-8').read() for f in glob.glob(os.path.join(TS,'*.txt'))); tw=re.findall(r"\w+",temoins.lower()); six={' '.join(tw[i:i+6]) for i in range(len(tw)-5)}
    par_note={}
    for f in sorted(glob.glob(os.path.join(ROOT,'docs','*.md'))):
        if os.path.basename(f).startswith('REFERENCES'): continue
        blocs=re.split(r"\n\s*\n", open(f,encoding='utf-8').read()); gardes=[]; code=False
        for b in blocs:
            if b.count('```')%2==1: code=not code; continue
            if code or '```' in b: continue
            lignes=[l for l in b.split('\n') if l.strip() and not l.lstrip().startswith(('|','#','    ','\t'))]
            t=' '.join(re.sub(r"^\s*(?:[-*>]|\d+\.)\s+","",l) for l in lignes); t=re.sub(r"[*`_]","",t); t=re.sub(r"\s+"," ",t).strip()
            w=t.split()
            if len(w)<30 or sum(c.isalpha() or c.isspace() for c in t)/max(len(t),1)<0.80: continue
            lw=re.findall(r"\w+",t.lower())
            if any(' '.join(lw[i:i+6]) in six for i in range(len(lw)-5)): continue          # rien qui cite un texte temoin
            gardes.append(t)
        ps=[]; cur=[]
        for t in gardes:
            cur+=t.split()
            while len(cur)>=mots_par: ps.append(' '.join(cur[:mots_par])); cur=cur[mots_par:]
        if ps: par_note[os.path.basename(f)]=ps
    rng=np.random.default_rng(graine); tout=[]; notes=sorted(par_note); i=0
    for f in notes: rng.shuffle(par_note[f])
    while len(tout)<n_max and any(par_note[f] for f in notes):                               # un passage par note, a tour de role
        f=notes[i%len(notes)]; i+=1
        if par_note[f]: tout.append((f,par_note[f].pop()))
    return tout

def lecteur():
    import torch; from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(2); tok=AutoTokenizer.from_pretrained(MODELE); mdl=AutoModel.from_pretrained(MODELE, torch_dtype=torch.float32); mdl.eval()
    def lire(text):                                                                          # les memes gestes que run_ecoute_texte.plongement_modele
        ids=tok(text, return_tensors='pt', add_special_tokens=False)['input_ids'][0]; outs=[]
        with torch.no_grad():
            for a in range(0,len(ids),512): outs.append(mdl(input_ids=ids[a:a+512][None], output_hidden_states=True).hidden_states[COUCHE][0].numpy())
        return np.concatenate(outs,0)
    return lire

if __name__=='__main__':
    out=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 160; os.makedirs(out,exist_ok=True); lire=lecteur()
    A=np.load(os.path.join(TS,'A_base.npz'),allow_pickle=True); E=lire(open(os.path.join(TS,'A_base.txt'),encoding='utf-8').read().strip())   # sans les blancs de fin de fichier, comme les activations rangees (sinon le dernier mot differe)
    print('TEMOIN A_base :', E.shape, tuple(A['E'].shape), 'ecart max', (float(np.abs(E-A['E']).max()) if E.shape==A['E'].shape else 'formes differentes'), flush=True)
    ps=passages(n); print(len(ps),'passages ·', len({f for f,_ in ps}),'notes', flush=True)
    Es=[]; bornes=[0]
    for j,(f,t) in enumerate(ps):
        e=lire(t); Es.append(e.astype(np.float32)); bornes.append(bornes[-1]+len(e))
        if j%20==0: print(j, f, len(e), flush=True)
    np.savez_compressed(os.path.join(out,'corpus.npz'), E=np.concatenate(Es,0), bornes=np.array(bornes), notes=np.array([f for f,_ in ps]))
    print('FINI', bornes[-1], 'tokens', flush=True)
