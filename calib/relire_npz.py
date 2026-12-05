"""(05/12) Relire depuis les activations rangées : un premier texte, un silence, un second texte, sans modèle ni torch.

Les textes sont des .npz de `calib/textes_sens/` (clés `mots`, `E` : l'état caché du modèle ouvert, un vecteur par token).
Même chemin que `run_ecoute_texte.py --source modele --relire R --puis X` : `projeter` puis `ecouter`, mêmes graines, même
dynamique ; seule la provenance de E change (lue au lieu d'être calculée). Témoin : A puis A, k 12, silence 100 u.t.,
redonne au bit près `attention_sources/ecoute_modele_relu100_L12_A_base_k12_d0_12345.npz`.

    python calib/relire_npz.py --premier calib/textes_sens/A_base.npz --second calib/textes_sens/E_melange.npz --out run.npz

Sortie : le .npz de l'écoute (t, tok, O, s, m, m_long, soi, silence, rappel, ..., et toute colonne `attention_*` nouvelle
de l'historique), plus `passe` : 1 pendant le premier texte, 0 pendant le silence entre les deux, 2 pendant le second,
-1 avant et après ; et un .json à côté (mots, bornes des passes)."""
import os, sys, json, argparse, shutil, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ecoute_texte as banc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--premier', required=True); ap.add_argument('--second', default=None, help='par défaut : le premier texte relu')
    ap.add_argument('--silence', type=float, default=100.0, help='u.t. entre les deux textes'); ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--apres', type=float, default=50.0, help='u.t. de silence après le second texte'); ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--N', type=int, default=100); ap.add_argument('--dirs-seed', type=int, default=0); ap.add_argument('--echelle', type=float, default=0.25)
    ap.add_argument('--out', required=True); a = ap.parse_args()
    cfg = json.load(open(os.path.join(banc.ROOT, 'config.json'))); dt = float(cfg['system']['dt'])
    d1 = np.load(a.premier, allow_pickle=True); d2 = np.load(a.second, allow_pickle=True) if a.second else d1
    m1, m2 = [str(x) for x in d1['mots']], [str(x) for x in d2['mots']]
    I1 = banc.projeter(d1['E'].astype(np.float64), a.N, a.dirs_seed, a.echelle); I2 = banc.projeter(d2['E'].astype(np.float64), a.N, a.dirs_seed, a.echelle)
    n_gap = int(round(a.silence / (a.k * dt)))
    I = np.vstack([I1, np.zeros((n_gap, a.N)), I2]); mots = m1 + ['·'] * n_gap + m2
    nom = f"relire_npz_{os.getpid()}"
    out = banc.ecouter(nom, mots, I, a.k, a.seed, a.apres)
    tok = out['tok']; passe = np.full(len(tok), -1, dtype=int)
    passe[(tok >= 0) & (tok < len(m1))] = 1; passe[(tok >= len(m1)) & (tok < len(m1) + n_gap)] = 0; passe[tok >= len(m1) + n_gap] = 2
    base = os.path.join(banc.ROOT, 'calib', 'attention_sources', f'ecoute_{nom}_{a.seed}')
    np.savez_compressed(a.out, passe=passe, **out)
    json.dump({'premier': a.premier, 'second': a.second or a.premier, 'k': a.k, 'dt': dt, 'silence_entre_ut': a.silence, 'tokens_premier': len(m1),
               'tokens_silence_entre': n_gap, 'tokens_second': len(m2), 'mots': mots}, open(os.path.splitext(a.out)[0] + '.json', 'w'), ensure_ascii=False)
    for ext in ('.npz', '.json'):
        try: os.remove(base + ext)
        except FileNotFoundError: pass
    p = out['passe'] if 'passe' in out else passe
    print(f"écrit {a.out} : {len(tok)} pas ; passe 1 = {int((passe == 1).sum())} pas, silence {int((passe == 0).sum())}, passe 2 = {int((passe == 2).sum())}")

if __name__ == '__main__':
    main()
