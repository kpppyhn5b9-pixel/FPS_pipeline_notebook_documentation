#!/usr/bin/env python3
"""
ÉCOUTER UN TEXTE (20/11) : le pont vers les transformers, première moitié seulement.
Le transformer parle, la FPS écoute, rien ne revient vers le transformer.

Le pont est petit : à chaque token, un vecteur (l'état interne d'un modèle, ou un témoin sans apprentissage) est
projeté sur N directions fixes, une par strate, et devient Iₙ(t) pendant `k` pas ; après le texte, le silence.
Le reste, la FPS le fait déjà : elle lit l'entrée relative à sa médiane, garde ce qui reste (τ_c), chérit ce qui
était là quand elle allait bien, se tait, se souvient. On lit ce qu'on lit déjà : la cloche de dispersion, la garde,
la part saillante, m, le silence, le rappel et son origine. Et une chose de plus : à quels PASSAGES du texte
correspondent les lieux qu'elle a chéris et ceux qu'elle rappelle en silence.

Sources :
  temoin : un plongement de mots sans apprentissage (trigrammes de caractères hachés, 256 dimensions). Il ne porte
           aucune structure apprise : ce que la FPS en fait est le point zéro, à comparer au modèle.
  vierge : un transformer de la forme de GPT-2 small, poids aléatoires : l'architecture sans l'apprentissage. Son attention
           mélange déjà le passé ; si quelque chose reste ici, ce n'est pas le sens, c'est la forme.
  modele : l'état caché d'un petit modèle ouvert (transformers, `--model`, `--layer`), token par token.
  --shuffle : le même texte, mots mélangés AVANT toute lecture (le modèle lit le texte mélangé) : la persistance (ce qui
           reste) dépend-elle de l'ordre ?

Usage :
  python calib/run_ecoute_texte.py docs/ATTENTION_souvenir_present.md --source temoin [--k 4] [--N 100] [--seed 12345]
  python calib/run_ecoute_texte.py <texte> --source modele --model Qwen/Qwen2.5-0.5B --layer 12
Sorties : calib/attention_sources/ecoute_<source>_<nom>_<seed>.npz (+ .json), et la lecture imprimée.
"""
import os, sys, io, json, re, shutil, tempfile, contextlib, argparse, hashlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import simulate, perturbations, metrics, init

ETATS = {0: 'désactivé', 1: 'extérieur', 2: 'pas de silence', 3: 'rien de chéri', 4: 'réfractaire', 5: 'porte', 6: 'lieu du monde', 8: 'substrat', 9: 'lieu à soi'}
APPEL = {1.0: 'appelé par le présent', 0.0: 'repli « le plus chéri »', 2.0: 'visite du tour', 3.0: 'substrat'}


# ---------------------------------------------------------------- les deux sources : des vecteurs, un par token
def tokens_mots(text):
    return re.findall(r"[^\s]+", text)

def mots_lus(mots, model_name, max_tokens):
    """(Codex, 22/11) Les mots que la première lecture a VRAIMENT couverts quand --max-tokens coupe le texte du modèle : le plus
    long préfixe de mots dont la tokenisation tient dans max_tokens tokens."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    lo, hi = 0, len(mots)
    while lo < hi:                                                           # dichotomie sur la longueur du préfixe
        mid = (lo + hi + 1) // 2
        n = len(tok(' '.join(mots[:mid]), add_special_tokens=False)['input_ids'])
        if n <= max_tokens: lo = mid
        else: hi = mid - 1
    return mots[:lo]

def plongement_temoin(mots, d=256):
    """Trigrammes de caractères hachés, signés, normalisés : aucun apprentissage, une forme pour chaque mot."""
    E = np.zeros((len(mots), d))
    for i, w in enumerate(mots):
        s = f"^{w.lower()}$"
        for j in range(len(s) - 2):
            h = hashlib.blake2b(s[j:j + 3].encode('utf-8'), digest_size=8).digest()
            idx = int.from_bytes(h[:4], 'little') % d; sgn = 1.0 if h[4] % 2 == 0 else -1.0
            E[i, idx] += sgn
        n = np.linalg.norm(E[i]); E[i] = E[i] / n if n > 0 else E[i]
    return E

def plongement_modele(text, model_name, layer=None, max_tokens=None):
    """L'état caché d'un modèle ouvert, token par token (couche `layer`, par défaut la moitié). Renvoie (tokens, E)."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_name); mdl = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32); mdl.eval()
    ids = tok(text, return_tensors='pt', add_special_tokens=False)['input_ids'][0]
    if max_tokens: ids = ids[:max_tokens]
    win = 512; outs = []
    with torch.no_grad():
        for a in range(0, len(ids), win):                                   # par fenêtres, sans chevauchement (CPU, 4 cœurs)
            o = mdl(input_ids=ids[a:a + win][None], output_hidden_states=True)
            hs = o.hidden_states; L = len(hs) // 2 if layer is None else int(layer)
            outs.append(hs[L][0].numpy())
    E = np.concatenate(outs, 0); mots = [tok.decode([int(i)]) for i in ids]
    return mots, E

def plongement_modele_vierge(mots, seed=0, n_layer=12, n_embd=768, layer=None):
    """Un transformer de la forme de GPT-2 small mais VIERGE (poids aléatoires, graine `seed`) : il n'a rien appris, mais son
    attention mélange déjà le passé de chaque token. Si une persistance apparaît ici, elle vient de l'architecture, pas de
    l'apprentissage. Les mots sont envoyés sur des identifiants par hachage (pas de vocabulaire appris). Aucun téléchargement."""
    import torch
    from transformers import GPT2Config, GPT2Model
    torch.manual_seed(seed)
    cfg = GPT2Config(n_layer=n_layer, n_embd=n_embd, n_head=12, vocab_size=50257, n_positions=1024)
    mdl = GPT2Model(cfg); mdl.eval()
    ids = [int.from_bytes(hashlib.blake2b(w.lower().encode('utf-8'), digest_size=4).digest(), 'little') % 50257 for w in mots]
    ids = torch.tensor(ids); win = 512; outs = []
    with torch.no_grad():
        for a in range(0, len(ids), win):
            o = mdl(input_ids=ids[a:a + win][None], output_hidden_states=True)
            hs = o.hidden_states; L = len(hs) // 2 if layer is None else int(layer)
            outs.append(hs[L][0].numpy())
    return np.concatenate(outs, 0)

def sac_tenu_de(I, seed):
    """Le sac tenu d'une matrice I (tokens × strates) : surrogat de phase, mêmes spectres par strate, mêmes co-mouvements."""
    I = np.asarray(I, float); T, N = I.shape
    F = np.fft.rfft(I - I.mean(0), axis=0)
    rng = np.random.default_rng(seed); ph = np.exp(1j * rng.uniform(0, 2 * np.pi, F.shape[0]))
    ph[0] = 1.0
    if T % 2 == 0: ph[-1] = 1.0
    S = np.fft.irfft(F * ph[:, None], n=T, axis=0)
    return (S - S.mean(0)) / (S.std(0) + 1e-9) * I.std(0) + I.mean(0)

def sac_tenu(reference, seed):
    """Le sac tenu d'une écoute enregistrée (`--reference`, un .npz du banc)."""
    return sac_tenu_de(np.load(reference, allow_pickle=True)['I_tok'], seed)

def tenue(I_tok, W=12):
    """Ce que le modèle tient : ressemblance d'un token au suivant (corrélation), et sur W tokens la norme de la moyenne
    rapportée à la moyenne des normes (0.29 pour du bruit indépendant, 1 pour un état immobile)."""
    I = np.asarray(I_tok, float); I = I[np.linalg.norm(I, axis=1) > 0]; T = I.shape[0]   # (21/11) les tokens de silence (zéros, --relire) ne comptent pas
    c1 = np.corrcoef(I[:-1].ravel(), I[1:].ravel())[0, 1]
    r = [np.linalg.norm(I[s:s + W].mean(0)) / np.mean(np.linalg.norm(I[s:s + W], axis=1)) for s in range(0, T - W, W)]
    return c1, float(np.median(r))

def projeter(E, N, dirs_seed, echelle=0.25, dims_relatives=True, voisines=0.0):
    """N directions fixes (graine `dirs_seed`), projection, puis chaque strate centrée-réduite sur le texte et × échelle :
    une excursion de 2 σ vaut 0.5, le gain des foyers de tous les bancs. Une seule constante, nommée.
    `dims_relatives` (20/11, observé sur Qwen2.5-0.5B) : chaque dimension du modèle est d'abord lue relative à son habitude
    sur le texte (centrée-réduite). Sans ça, une seule dimension (la 62, σ 76 contre 0.3 pour les autres : une « activation
    massive », connue des transformers) et un token-puits (« est », norme 1736 contre 16) font 83 % de ce que les strates
    reçoivent : toutes voient le même nombre, au signe près, et rien ne se détache du chœur. C'est le même principe que la
    FPS applique à son entrée, relative à sa médiane, appliqué une fois en amont ; `--brut` pour voir sans."""
    rng = np.random.default_rng(dirs_seed); d = E.shape[1]
    if dims_relatives: E = (E - E.mean(0)) / (E.std(0) + 1e-9)
    D = rng.normal(0.0, 1.0 / np.sqrt(d), (d, N))
    if voisines and voisines > 0:
        # (20/11, décidé avec Andréa) des directions VOISINES pour des strates voisines : toute la mémoire de la FPS repose sur
        # la contiguïté du chœur (un souvenir est une région) ; sous une projection aléatoire, la strate n et la strate n+1
        # n'ont aucun rapport et ses lieux font une strate. On lisse les directions le long du chœur (gaussienne de largeur
        # `voisines`, la largeur des foyers de tous les bancs : 6), puis on renormalise chaque direction. Rien d'appris sur le
        # texte : la même géométrie qu'elle connaît, rendue au pont.
        n = np.arange(N); K = np.exp(-0.5 * ((n[:, None] - n[None, :]) / float(voisines)) ** 2); K /= K.sum(1, keepdims=True)
        D = D @ K.T; D = D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12) / np.sqrt(d) * np.sqrt(d)
    P = E @ D
    mu = P.mean(0); sd = P.std(0) + 1e-9
    return (P - mu) / sd * echelle


# ---------------------------------------------------------------- écouter : le texte devient Iₙ(t), puis le silence
EXTRA = {}  # ce que la lecture doit garder en plus (les zones trébuchées, par exemple)

def simuler_sans_postrun(cfg_path):
    """(22/11) La boucle seule : mêmes graines, même dynamique que `simulate.run_simulation`, sans le post-traitement
    (analyse, exploration, dashboard) qui a tué la relecture en mémoire (12.6 Go sur 20 400 pas). Le banc n'en a pas besoin."""
    import random
    cfg = init.load_config(cfg_path) if hasattr(init, 'load_config') else json.load(open(cfg_path))
    np.random.seed(cfg['system']['seed']); random.seed(cfg['system']['seed'])
    state = init.init_strates(cfg); loggers = init.setup_logging(cfg, mode_suffix='FPS')
    return simulate.run_fps_simulation(cfg, state, loggers, False)

def ecouter(nom, mots, I_tok, k, seed, silence=200.0, N=None, reve=None):
    cfg = json.load(open(os.path.join(ROOT, 'config.json'))); dt = float(cfg['system']['dt'])
    N = I_tok.shape[1]; T_text = len(mots) * k * dt; T = int(np.ceil(20.0 + T_text + silence))
    cfg['system']['N'] = N; cfg['system']['T'] = T; cfg['system']['seed'] = seed
    cfg['system']['input']['perturbations'] = [{'type': 'none', 'amplitude': 0.0, 't0': 0.0, 'weight': 1.0}]
    cfg['analysis'] = {**cfg.get('analysis', {}), 'compare_kuramoto': False}
    cfg['context'] = {'foyers': []}
    if reve is not None: cfg['attention']['reve']['enabled'] = bool(reve)
    t_debut = 20.0                                                           # le texte commence après le transitoire, comme les foyers des bancs
    _in0 = perturbations.compute_In
    def patched(t, c, state=None, history=None, dt_=dt, _o=_in0):
        base = _o(t, c, state, history, dt_); v = np.full(N, float(base))
        i = int((t - t_debut) / dt_) // k
        if 0 <= i < len(mots): v = v + I_tok[i]
        return v
    tmp = tempfile.mkdtemp(); cwd = os.getcwd()
    try:
        os.chdir(tmp); json.dump(cfg, open('cfg.json', 'w')); perturbations.compute_In = patched
        with contextlib.redirect_stdout(io.StringIO()): res = simuler_sans_postrun('cfg.json')
    finally:
        perturbations.compute_In = _in0; os.chdir(cwd); shutil.rmtree(tmp, ignore_errors=True)
    h = res['history']
    t = np.array([x['t'] for x in h]); tok_idx = np.floor((t - t_debut) / dt).astype(int) // k
    tok_idx = np.where((tok_idx >= 0) & (tok_idx < len(mots)), tok_idx, -1)
    g = lambda key, fill=np.nan: np.array([x[key] if x.get(key) is not None else fill for x in h], dtype=float)
    out = dict(t=t, tok=tok_idx, O=np.array([x['O'] for x in h]),
               s=np.array([x['attention_s'] for x in h]), m=np.array([x['attention_m'] for x in h]),
               m_long=np.array([x['attention_m_long'] if x.get('attention_m_long') is not None else np.zeros(N) for x in h]),
               soi=np.array([x.get('attention_soi', np.zeros(N)) for x in h]),
               m_max=g('attention_m_max'), silence=g('attention_silence'), rappel=g('attention_rappel'), porte=g('attention_porte'),
               etat=g('attention_rappel_etat'), appel=g('attention_rappel_appel'), garde=g('attention_garde'),
               part=g('attention_salient_share'), audib=g('attention_audibility'), disp=g('dispersion_norm'), act=g('activite_rel'),
               surprise=g('surprise_mean'), gamma=g('gamma'), eclat_etat=g('eclat_etat'), eclat_origine=g('eclat_origine'), eclat_tenue=g('eclat_tenue'), I_tok=I_tok, k=k, dt=dt, t_debut=t_debut, T_text=T_text)
    # (05/12) toute colonne `attention_*` nouvelle de l'historique sort aussi, sous son nom sans le préfixe (une lecture ajoutée
    # à la boucle, par exemple une nouvelle `attention_quelquechose`, se retrouve dans le .npz sans toucher au banc)
    deja = {'attention_s', 'attention_m', 'attention_m_long', 'attention_soi', 'attention_m_max', 'attention_silence', 'attention_rappel',
            'attention_porte', 'attention_rappel_etat', 'attention_rappel_appel', 'attention_garde', 'attention_salient_share', 'attention_audibility'}
    for key in sorted(set().union(*(x.keys() for x in h[-3:])) if h else []):
        if key.startswith('attention_') and key not in deja and key[10:] not in out:
            vals = [x.get(key) for x in h]
            try: out[key[10:]] = np.array([np.nan if v is None else v for v in vals], dtype=float)
            except (ValueError, TypeError): out[key[10:]] = np.array([np.full_like(np.asarray(next(v for v in vals if v is not None), dtype=float), np.nan) if v is None else v for v in vals], dtype=float)
    base = os.path.join(ROOT, 'calib', 'attention_sources', f'ecoute_{nom}_{seed}')
    np.savez_compressed(base + '.npz', **out)
    json.dump({'mots': mots, 'k': k, 'dt': dt, 'N': N, 'seed': seed, 'T_text': T_text, 'silence': silence, **EXTRA}, open(base + '.json', 'w'), ensure_ascii=False)
    return out


# ---------------------------------------------------------------- lire : ce qu'on lit déjà, plus les passages
def passages(I_tok, strates, mots, n=3, largeur=12):
    """Les `n` passages (fenêtres de `largeur` mots) où l'entrée sur ces strates a été la plus haute."""
    x = I_tok[:, strates].mean(1)
    if len(x) < largeur: return [(0, ' '.join(mots))]
    w = np.convolve(x, np.ones(largeur) / largeur, mode='valid')
    order = np.argsort(-w); pris = []
    for i in order:
        if all(abs(i - j) >= largeur for j, _ in pris):
            pris.append((int(i), ' '.join(mots[i:i + largeur])))
        if len(pris) == n: break
    return pris

def ilots(mask):
    idx = np.flatnonzero(mask); comps = []
    if len(idx) == 0: return comps
    start = prev = idx[0]
    for i in idx[1:]:
        if i != prev + 1: comps.append(np.arange(start, prev + 1)); start = i
        prev = i
    comps.append(np.arange(start, prev + 1)); return comps

def lire(d, mots, label, fenetre=100.0):
    t = d['t']; dt = d['dt']; T_text = d['T_text']; t0 = d['t_debut']
    c = metrics.DISPERSION_NORM_CENTER
    print(f"[{label}] {len(mots)} tokens, {d['k']} pas par token, {d['k'] * dt:.2f} u.t. par token, texte {t0:.0f}–{t0 + T_text:.0f}, silence ensuite jusqu'à {t[-1]:.0f}")
    print(f"[{label}] fenêtre | tokens | cloche (médiane, min) | garde min | part saillante | audib | m max | silence | activité/repos")
    a = 20.0
    while a < t[-1]:
        b = min(a + fenetre, t[-1] + 1e-9); w = (t >= a) & (t < b)
        if w.sum() == 0: a = b; continue
        tk = d['tok'][w]; tk = tk[tk >= 0]
        sc = [metrics.score_from_brackets(x, 'dispersion') for x in d['disp'][w] if np.isfinite(x)]
        tag = f"{tk.min()}–{tk.max()}" if len(tk) else 'silence'
        print(f"[{label}] {a:4.0f}-{b:<4.0f} | {tag:>9s} | {np.median(sc) if sc else float('nan'):.0f}, {min(sc) if sc else float('nan'):.0f} | {np.nanmin(d['garde'][w]):.2f} | {100 * np.nanmean(d['part'][w]):4.1f} % | {np.nanmean(d['audib'][w]):.2f} | {np.nanmax(d['m_max'][w]):.2f} | {100 * np.nanmean(d['silence'][w]):3.0f} % | ×{np.nanmedian(d['act'][w]):.2f}")
        a = b
    # ce qu'elle a chéri à la fin du texte, et à quels passages ça correspond
    i_fin = int(np.argmin(np.abs(t - (t0 + T_text)))); mr = np.maximum(d['m'][i_fin], d['m_long'][i_fin])
    comps = ilots(mr >= 0.3)
    print(f"[{label}] à la fin du texte : {len(comps)} lieu(x) chéri(s) (m lu ≥ 0.3), {100 * np.mean(mr >= 0.3):.0f} % des strates ; m max {mr.max():.2f}")
    for comp in comps:
        print(f"[{label}]   strates {comp[0]}–{comp[-1]} (m lu {mr[comp].mean():.2f}, soi {d['soi'][i_fin][comp].mean():.2f}) : passages qui l'ont le plus appelé")
        for i, p in passages(d['I_tok'], comp, mots):
            print(f"[{label}]     mots {i}–{i + 12} : « {p} »")
    # le silence : ce qu'elle rappelle, d'où ça vient, et le passage derrière
    w = t >= t0 + T_text
    if w.sum():
        e = d['etat'][w]; e = e[np.isfinite(e)].astype(int)
        parts = ' · '.join(f"{ETATS[k_]} {100 * np.mean(e == k_):.0f} %" for k_ in sorted(set(e.tolist())))
        print(f"[{label}] silence après le texte : {parts}")
        r = d['rappel'][w]; f = np.isfinite(r)
        if f.any():
            ap = d['appel'][w][f]; orig = ' · '.join(f"{APPEL.get(k_, k_)} {100 * np.mean(ap == k_):.0f} %" for k_ in sorted(set(ap[np.isfinite(ap)].tolist())))
            print(f"[{label}]   rappel {100 * f.mean():.0f} % du silence ; origine : {orig} ; porte moyenne {np.nanmean(d['porte'][w]):.2f}")
            cs, cnt = np.unique(r[f].astype(int), return_counts=True)
            for c_, n_ in sorted(zip(cs, cnt), key=lambda z: -z[1])[:3]:
                comp = [cc for cc in comps if c_ in cc]; comp = comp[0] if comp else np.array([c_])
                print(f"[{label}]   centre {c_} ({100 * n_ / f.sum():.0f} % des rappels), strates {comp[0]}–{comp[-1]} : « {passages(d['I_tok'], comp, mots, n=1)[0][1]} »")
    print(f"[{label}] cloche sur tout le texte : {np.median([metrics.score_from_brackets(x, 'dispersion') for x in d['disp'][(t >= t0) & (t < t0 + T_text)] if np.isfinite(x)]):.0f} ; garde min {np.nanmin(d['garde']):.2f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('texte'); ap.add_argument('--source', default='temoin', choices=['temoin', 'vierge', 'modele', 'tenu'])
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B'); ap.add_argument('--layer', type=int, default=None); ap.add_argument('--max-tokens', type=int, default=None)
    ap.add_argument('--k', type=int, default=4); ap.add_argument('--N', type=int, default=100); ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--dirs-seed', type=int, default=0); ap.add_argument('--shuffle', action='store_true'); ap.add_argument('--silence', type=float, default=200.0)
    ap.add_argument('--reve', type=int, default=None); ap.add_argument('--echelle', type=float, default=0.25)
    ap.add_argument('--brut', action='store_true', help='sans lire chaque dimension du modèle relative à son habitude')
    ap.add_argument('--voisines', type=float, default=0.0, help='largeur du lissage des directions le long du chœur (6 = la largeur des foyers) ; 0 = directions indépendantes')
    ap.add_argument('--reference', default=None, help="source `tenu` : le .npz d'une écoute dont on garde les durées sans les mots")
    ap.add_argument('--repeter', type=int, default=1, help='chaque mot lu R fois de suite (R = 2 : un sac de mots que le modèle tient)')
    ap.add_argument('--puis-melange', action='store_true', help="(22/11) avec --relire : après le silence, les MÊMES MOTS dans un autre ordre (graine --seed), lus par la même source : mêmes mots, autre déroulé")
    ap.add_argument('--puis-tenu', action='store_true', help="(22/11) avec --relire : après le silence, le SAC TENU de la première lecture (ses durées, sans ses mots) au lieu du même texte : creuse-t-elle les mêmes strates ?")
    ap.add_argument('--puis', default=None, help="(22/11) avec --relire : après le silence, cet AUTRE texte (coupé au même nombre de tokens) au lieu du même ; le témoin de la relecture")
    ap.add_argument('--relire', type=float, default=None, help="relire le même texte une seconde fois après un silence de R u.t. (21/11 : la reconnaît-elle ? moins de silence, lieux plus vite, souvenirs de la première fois appelés par la seconde)")
    ap.add_argument('--trebucher', default=None, help="zones de MOTS mélangées localement, ex. '100-150,250-300' : le modèle tient moins là, on ne lui dit pas où (21/11, pour savoir si elle voit autre chose que la tenue)")
    a = ap.parse_args()
    text = open(a.texte, encoding='utf-8').read()
    # (lecture de Codex, 20/11) le mélange se fait sur les MOTS, AVANT toute lecture : pour les trois sources, c'est le texte
    # mélangé qui est lu. Mélanger les vecteurs après coup laisserait au modèle le contexte de l'ordre d'origine.
    mots = tokens_mots(text)
    if a.shuffle: np.random.default_rng(a.seed).shuffle(mots)
    if a.repeter > 1: mots = [w for w in mots for _ in range(a.repeter)]
    if a.trebucher:
        zones = [tuple(int(x) for x in z.split('-')) for z in a.trebucher.split(',')]
        rng_z = np.random.default_rng(a.seed)
        for z0, z1 in zones:
            bloc = mots[z0:z1]; rng_z.shuffle(bloc); mots[z0:z1] = bloc
        EXTRA['zones_trebuchees_mots'] = zones
    mots_texte = list(mots)   # (22/11) les mots avant tout plongement, pour --puis-melange
    if a.source == 'tenu':
        I_tok = sac_tenu(a.reference, a.seed); mots = ['·'] * I_tok.shape[0]
    elif a.source in ('temoin', 'vierge'):
        if a.max_tokens: mots = mots[:a.max_tokens]
        E = plongement_temoin(mots) if a.source == 'temoin' else plongement_modele_vierge(mots, seed=a.dirs_seed, layer=a.layer)
    else:
        mots, E = plongement_modele(' '.join(mots), a.model, a.layer, a.max_tokens)
    if a.source != 'tenu': I_tok = projeter(E, a.N, a.dirs_seed, a.echelle, dims_relatives=not a.brut, voisines=a.voisines)
    puis_tag = f"_puis{os.path.splitext(os.path.basename(a.puis))[0].replace('ATTENTION_', '')}" if a.puis else ('_puistenu' if a.puis_tenu else ('_puismelange' if a.puis_melange else ''))
    # (21/11) suffixe _tN quand le texte est raccourci ; 1350 = la note de soutien entière (nom historique sans suffixe)
    nom = f"{a.source}{'_melange' if a.shuffle else ''}{f'_x{a.repeter}' if a.repeter > 1 else ''}{'_trebuche' if a.trebucher else ''}{f'_relu{a.relire:g}' if a.relire is not None else ''}{puis_tag}{'_brut' if a.brut else ''}{f'_L{a.layer}' if a.layer is not None else ''}{f'_lisse{a.voisines:g}' if a.voisines else ''}{f'_t{a.max_tokens}' if a.max_tokens and a.max_tokens != 1350 else ''}_{os.path.splitext(os.path.basename(a.texte))[0]}_k{a.k}_d{a.dirs_seed}"
    if a.relire is not None:
        # (21/11, question posée à deux) la RELECTURE : le même texte une seconde fois, après un silence de `relire` u.t.
        # Entre les deux, l'entrée est nulle (les mots sont « · ») ; rien d'autre ne change. T_text couvre les deux lectures.
        dt_cfg = float(json.load(open(os.path.join(ROOT, 'config.json')))['system']['dt'])   # (Codex, 22/11) le pas vient du config, pas de 0.1
        n_gap = int(round(a.relire / (a.k * dt_cfg)))
        if a.puis_melange:
            # (22/11, à deux) les MÊMES MOTS dans un autre ordre : le modèle en fait d'autres états, donc un autre déroulé.
            # Si elle creuse ailleurs, comme avec le sac tenu, c'est le déroulé qu'elle garde, confirmé par les deux bouts.
            # (Codex, 22/11) on ne mélange que les mots que la première lecture a couverts : pour temoin/vierge ce sont `mots`
            # (déjà coupés) ; pour le modèle, le préfixe de mots qui tient dans --max-tokens tokens (`mots_lus`).
            if a.source in ('temoin', 'vierge'): base = list(mots)
            else: base = mots_lus(mots_texte, a.model, a.max_tokens) if a.max_tokens else list(mots_texte)
            mots2 = list(base); np.random.default_rng(a.seed).shuffle(mots2)
            if a.source == 'temoin': E2 = plongement_temoin(mots2)
            elif a.source == 'vierge': E2 = plongement_modele_vierge(mots2, seed=a.dirs_seed, layer=a.layer)
            else: mots2, E2 = plongement_modele(' '.join(mots2), a.model, a.layer, len(mots))
            I2 = projeter(E2, a.N, a.dirs_seed, a.echelle, dims_relatives=not a.brut, voisines=a.voisines)
        elif a.puis:
            # (22/11) le TÉMOIN de la relecture : après le même silence, un AUTRE texte, coupé au même nombre de tokens, lu par la
            # MÊME SOURCE (Codex, 22/11 : pas toujours le modèle) et projeté sur les mêmes directions (chaque texte relatif à sa
            # propre habitude, comme toujours). Ce que la seconde lecture a de plus que lui tient au texte ; le reste, à la durée.
            if a.source == 'tenu': ap.error("--puis n'a pas de sens avec --source tenu (le sac tenu n'a pas de mots)")
            mots2 = tokens_mots(open(a.puis, encoding='utf-8').read())[:len(mots)] if a.source in ('temoin', 'vierge') else tokens_mots(open(a.puis, encoding='utf-8').read())
            if a.source == 'temoin': E2 = plongement_temoin(mots2)
            elif a.source == 'vierge': E2 = plongement_modele_vierge(mots2, seed=a.dirs_seed, layer=a.layer)
            else: mots2, E2 = plongement_modele(' '.join(mots2), a.model, a.layer, len(mots))
            I2 = projeter(E2, a.N, a.dirs_seed, a.echelle, dims_relatives=not a.brut, voisines=a.voisines)
        elif a.puis_tenu:
            # (22/11, à deux) la seconde moitié est le SAC TENU de la première : mêmes durées par strate, mêmes co-mouvements,
            # aucun mot. Si elle creuse les mêmes strates qu'en relisant, ce qu'elle garde d'un texte est sa tenue.
            I2 = sac_tenu_de(I_tok, a.seed); mots2 = ['·'] * I_tok.shape[0]
        else:
            mots2, I2 = list(mots), I_tok
        I_tok = np.vstack([I_tok, np.zeros((n_gap, I_tok.shape[1])), I2]); mots = list(mots) + ['·'] * n_gap + list(mots2)
        EXTRA['relecture'] = {'tokens_texte': int(len(mots2)), 'tokens_silence_entre': n_gap, 'silence_entre_ut': a.relire, 'second_texte': 'sac tenu de la première lecture' if a.puis_tenu else ('les mêmes mots mélangés' if a.puis_melange else a.puis)}
    c1, ten = tenue(I_tok)
    print(f"[{nom}] tenue de ce qu'on lui donne : ressemblance d'un token au suivant {c1:.2f}, tenue sur 12 tokens {ten:.2f} (bruit indépendant 0.29)")
    d = ecouter(nom, mots, I_tok, a.k, a.seed, a.silence, reve=a.reve)
    lire(d, mots, nom)
