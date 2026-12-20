"""La cloche hors bande pendant une écoute de texte : mauvaise santé ou non ? (20/12/2026, observation pure)
Lit les enregistrements calib/attention_sources/ecoute_*.npz : part du temps où la cloche sort de sa bande saine
(> 0.0197), activité et bien-être w = clip(2 − activité/repos, 0, 1) dans et hors bande, corrélations.
usage: python lire_ecoutes_cloche.py [fichiers .npz ...]   (sans argument : cinq écoutes de référence, graine 12345)"""
import sys, os, numpy as np
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'attention_sources')
REF = ['ecoute_modele_ATTENTION_soutien_k12_d0_12345.npz', 'ecoute_modele_ATTENTION_enquetes_gepetto_k12_d0_12345.npz',
       'ecoute_modele_melange_ATTENTION_soutien_k12_d0_12345.npz', 'ecoute_tenu_ATTENTION_soutien_k12_d0_12345.npz',
       'ecoute_temoin_ATTENTION_soutien_k12_d0_12345.npz']
BANDE_HAUTE = 0.0197


def lire(f):
    d = np.load(f, allow_pickle=True); t, disp, act, part, mm = d['t'], d['disp'], d['act'], d['part'], d['m_max']
    Tt, t0 = float(d['T_text']), float(d['t_debut']); ok = np.isfinite(disp) & np.isfinite(act)
    txt = ok & (t >= t0) & (t < t0 + Tt); w = np.clip(2 - act, 0, 1); haut = txt & (disp > BANDE_HAUTE); bas = txt & (disp <= BANDE_HAUTE)
    q = lambda m, x: float(np.nanmean(x[m])) if m.any() else float('nan')
    c = float(np.corrcoef(disp[txt], act[txt])[0, 1]); cp = float(np.corrcoef(disp[txt], part[txt])[0, 1])
    print(f"{os.path.basename(f)[:60]:60s} | hors bande {100 * haut.sum() / max(txt.sum(), 1):3.0f} % | activité dans/hors {q(bas, act):.2f} / {q(haut, act):.2f}"
          f" | bien-être {q(bas, w):.2f} / {q(haut, w):.2f} | corr cloche-activité {c:+.2f}, cloche-part saillante {cp:+.2f} | m_max fin {mm[txt][-1]:.2f}")


if __name__ == '__main__':
    for f in (sys.argv[1:] or [os.path.join(SRC, x) for x in REF]):
        lire(f)
