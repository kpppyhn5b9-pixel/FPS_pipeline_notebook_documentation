"""(05/12) Relire depuis les activations rangées : un premier texte, un silence, un second texte, sans modèle ni torch.

Les textes sont des .npz de `calib/textes_sens/` (clés `mots`, `E` : l'état caché du modèle ouvert, un vecteur par token).
Même chemin que `run_ecoute_texte.py --source modele --relire R --puis X` : `projeter` puis `ecouter`, mêmes graines, même
dynamique ; seule la provenance de E change (lue au lieu d'être calculée). Témoin : A puis A, k 12, silence 100 u.t.,
`--habitude none`, redonne au bit près `attention_sources/ecoute_modele_relu100_L12_A_base_k12_d0_12345.npz`.

Par défaut les activations sont lues relatives à une HABITUDE COMMUNE (`textes_sens/habitude_commune.npz` : moyenne et
écart-type du modèle sur les cinq textes, puis des cent strates), et non centrées sur chaque texte comme dans le banc :
ce qui reste d'un texte, sa scène, passe alors aux strates (B +0.69 avec A, E −0.78, D −0.19 sur le profil moyen par
strate), au lieu d'être effacé. Témoin du 05/12 : sous cette habitude la relecture du même texte creuse encore les mêmes
strates (corr Δm +0.86), la paraphrase et le mélange toujours pas (−0.06, −0.11).

    python calib/relire_npz.py --premier calib/textes_sens/A_base.npz --second calib/textes_sens/E_melange.npz --out run.npz

Plusieurs textes à la suite (06/12), le même silence entre chacun ; `passe` vaut alors 1, 2, 3, ... pendant chaque texte :

    python calib/relire_npz.py --textes calib/textes_sens/A_base.npz calib/textes_sens/D_autre.npz calib/textes_sens/B_paraphrase.npz --out run.npz

Sortie : le .npz de l'écoute (t, tok, O, s, m, m_long, soi, silence, rappel, ..., et toute colonne `attention_*` nouvelle
de l'historique), plus `passe` : 1 pendant le premier texte, 0 pendant le silence entre les deux, 2 pendant le second,
-1 avant et après ; et un .json à côté (mots, bornes des passes)."""
import os, sys, json, argparse, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ecoute_texte as banc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--premier', default=None); ap.add_argument('--second', default=None, help='par défaut : le premier texte relu')
    ap.add_argument('--textes', nargs='+', default=None, help='à la place de --premier/--second : les textes dans l\'ordre, le même silence entre chacun')
    ap.add_argument('--silence', type=float, default=100.0, help='u.t. entre les deux textes'); ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--apres', type=float, default=50.0, help='u.t. de silence après le second texte'); ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--N', type=int, default=100); ap.add_argument('--dirs-seed', type=int, default=0); ap.add_argument('--echelle', type=float, default=0.25)
    ap.add_argument('--habitude', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'textes_sens', 'habitude_commune.npz'),
                    help="un .npz (mu_E, sd_E, mu_P, sd_P) : les activations sont lues relatives à cette habitude COMMUNE (par défaut celle des cinq textes), pas à chaque texte ; ce qui RESTE d'un texte (sa scène) passe alors aux strates, ce que le pont du banc efface. `none` : le pont du banc, centré par texte")
    ap.add_argument('--out', required=True); a = ap.parse_args()
    cfg = json.load(open(os.path.join(banc.ROOT, 'config.json'))); dt = float(cfg['system']['dt'])
    if a.textes: chemins = list(a.textes)
    elif a.premier: chemins = [a.premier, a.second or a.premier]
    else: ap.error('--premier ou --textes')
    ds = [np.load(c, allow_pickle=True) for c in chemins]; d1 = ds[0]
    ms = [[str(x) for x in d['mots']] for d in ds]
    proj = lambda E: banc.projeter(np.asarray(E), a.N, a.dirs_seed, a.echelle)          # E tel que rangé (float32, comme le modèle le rend au banc) : même arithmétique, mêmes bits
    if a.habitude and a.habitude.lower() != 'none':
        H = np.load(a.habitude); rng = np.random.default_rng(a.dirs_seed); d = d1['E'].shape[1]; Dm = rng.normal(0.0, 1.0 / np.sqrt(d), (d, a.N))
        proj = lambda E: ((((np.asarray(E) - H['mu_E']) / H['sd_E']) @ Dm) - H['mu_P']) / H['sd_P'] * a.echelle
    n_gap = int(round(a.silence / (a.k * dt)))
    blocs, mots, bornes, debut = [], [], [], 0                       # bornes : (début, fin) en tokens de chaque texte
    for i, d in enumerate(ds):
        if i: blocs.append(np.zeros((n_gap, a.N))); mots += ['·'] * n_gap; debut += n_gap
        blocs.append(proj(d['E'])); mots += ms[i]; bornes.append((debut, debut + len(ms[i]))); debut += len(ms[i])
    I = np.vstack(blocs)
    nom = f"relire_npz_{os.getpid()}"
    out = banc.ecouter(nom, mots, I, a.k, a.seed, a.apres)
    tok = out['tok']; passe = np.full(len(tok), -1, dtype=int)
    passe[(tok >= 0) & (tok < len(mots))] = 0                        # un token entendu : silence entre deux textes sauf si un texte le couvre
    for i, (b0, b1) in enumerate(bornes): passe[(tok >= b0) & (tok < b1)] = i + 1
    base = os.path.join(banc.ROOT, 'calib', 'attention_sources', f'ecoute_{nom}_{a.seed}')
    np.savez_compressed(a.out, passe=passe, **out)
    json.dump({'premier': chemins[0], 'habitude': a.habitude, 'second': chemins[1] if len(chemins) == 2 else None, 'textes': chemins, 'bornes_tokens': bornes,
               'k': a.k, 'dt': dt, 'silence_entre_ut': a.silence, 'tokens_premier': len(ms[0]), 'tokens_silence_entre': n_gap,
               'tokens_second': len(ms[1]) if len(chemins) == 2 else None, 'tokens_textes': [len(m) for m in ms], 'mots': mots},
              open(os.path.splitext(a.out)[0] + '.json', 'w'), ensure_ascii=False)
    for ext in ('.npz', '.json'):
        try: os.remove(base + ext)
        except FileNotFoundError: pass
    print(f"écrit {a.out} : {len(tok)} pas ; " + ', '.join(f"passe {i + 1} = {int((passe == i + 1).sum())} pas" for i in range(len(ds))) + f", silence entre {int((passe == 0).sum())}")

if __name__ == '__main__':
    main()
