"""La trace du rêve dans f_l au fil du temps (30/11, suite de temoin_reve.py).
Même paire de runs (modes 'reve' et 'reve_off' de run_insitu_memoire, même graine), mais la mémoire de soi est lue à
CHAQUE pas : on garde une copie de f_l, f_s et du présent relatif f = fₙ/⟨f⟩ à chaque appel de
dynamics.update_self_memory (une fois née, t ≥ birth_t). Puis, lieu attaché par lieu attaché (îlots de m ≥ 0,3 en fin
de run) : quand Δf_l = f_l(rêve) − f_l(éteint) sort du plancher du chaos (les strates loin de tout lieu), par rapport
au premier attachement et à la première visite du lieu ; dans quel sens (plus rapide ou plus lente que sans rêve) ; et
ce que fait le présent pendant les visites (le geste comprime les fréquences de l'îlot vers sa moyenne).
usage : python3 calib/trace_reve_fl.py [seed=12345] [N=100]  →  calib/attention_sources/trace_reve_fl_<seed>.{npz,png}"""
import sys, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'calib'))
import dynamics
import run_insitu_memoire as insitu

records = []
_usm = dynamics.update_self_memory
def _spy(mem, An_t, fn_t, dt, tau_s, tau_l):
    out = _usm(mem, An_t, fn_t, dt, tau_s, tau_l)
    F = np.asarray(fn_t, float); records.append((F / max(float(np.mean(F)), 1e-12), mem['f_s'].copy(), mem['f_l'].copy()))
    return out
dynamics.update_self_memory = _spy

def islands(mask):
    idx = np.nonzero(mask)[0]; out = []
    if len(idx) == 0: return out
    lo = prev = int(idx[0])
    for i in idx[1:]:
        if i != prev + 1: out.append((lo, prev)); lo = int(i)
        prev = int(i)
    out.append((lo, prev)); return out

def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 12345; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    runs = {}
    for name in ('reve', 'reve_off'):
        records.clear(); d = insitu.run(name, seed, N, **dict(insitu.MODES[name]))
        f_rel, f_s, f_l = (np.array([r[i] for r in records]) for i in range(3))
        runs[name] = dict(cols=d, f_rel=f_rel, f_s=f_s, f_l=f_l); print(f"[{name} s{seed}] {len(d['t'])} pas, mémoire lue sur {len(records)} pas", flush=True)
    a, b = runs['reve'], runs['reve_off']; t_all = a['cols']['t']; n_rec = len(a['f_l']); t = t_all[-n_rec:]; off = len(t_all) - n_rec
    dfl = a['f_l'] - b['f_l']; dfs = a['f_s'] - b['f_s']; dfr = a['f_rel'] - b['f_rel']
    m = a['cols']['m']; soi_end = a['cols']['soi'][-1] > 0.5; m_end = m[-1]
    places = islands(m_end >= 0.3); near = np.zeros(N, bool)
    for lo, hi in places: near[max(0, lo - 6):hi + 7] = True
    far = ~near & ~soi_end
    floor = np.abs(dfl[:, far]).max(axis=1) if far.any() else np.zeros(n_rec)
    etat = a['cols']['etat'][off:]; rappel = a['cols']['rappel'][off:]
    print(f"\n=== la trace du rêve dans f_l, seed {seed} : {len(places)} lieu(x) attaché(s) {places}, {int(far.sum())} strates « loin » pour le plancher du chaos")
    series = {}
    for lo, hi in places:
        P = np.arange(lo, hi + 1); med = np.median(dfl[:, P], axis=1); amed = np.abs(med)
        m_P = m[off:, P].max(axis=1); i_att = np.nonzero(m_P >= 0.3)[0]; i_m0 = np.nonzero(m_P > 0)[0]
        visit = np.isin(etat, (6.0, 8.0, 9.0)) & np.isfinite(rappel) & (rappel >= lo) & (rappel <= hi)
        i_vis = np.nonzero(visit)[0]
        thr = np.maximum(1e-4, 3 * floor); i_tr = np.nonzero(amed > thr)[0]
        t_m0 = t[i_m0[0]] if len(i_m0) else None; t_att = t[i_att[0]] if len(i_att) else None
        t_vis = t[i_vis[0]] if len(i_vis) else None; t_tr = t[i_tr[0]] if len(i_tr) else None
        # le présent pendant les visites : écart moyen du f relatif (rêve − éteint) sur le lieu, et sa dispersion dans l'îlot
        if len(i_vis):
            pull = float(np.mean(dfr[i_vis][:, P])); spread_r = float(np.mean(a['f_rel'][i_vis][:, P].std(axis=1))); spread_o = float(np.mean(b['f_rel'][i_vis][:, P].std(axis=1)))
        else: pull = spread_r = spread_o = float('nan')
        after = (t >= (t_att if t_att is not None else t[-1])) & ~visit
        rest = float(np.mean(dfr[after][:, P])) if after.any() else float('nan')
        print(f"lieu {lo}–{hi} ({len(P)} strates) | m > 0 à t = {t_m0} · m ≥ 0,3 à {t_att} · première visite à {t_vis} · {len(i_vis)} pas de visite ({100 * len(i_vis) / n_rec:.0f} %)")
        print(f"   Δf_l sort du plancher du chaos à t = {t_tr} ; Δf_l médian en fin de run {med[-1]:+.2e} (|plancher| {floor[-1]:.1e}) ; à t_att + 50 : {med[min(n_rec - 1, (i_att[0] + 500) if len(i_att) else n_rec - 1)]:+.2e}")
        print(f"   présent pendant les visites : Δf relatif moyen {pull:+.2e} (hors visite, après l'attachement {rest:+.2e}) ; dispersion des f dans l'îlot {spread_r:.3e} (rêve) vs {spread_o:.3e} (éteint)")
        series[f'place_{lo}_{hi}'] = med; series[f'm_{lo}_{hi}'] = m_P; series[f'visit_{lo}_{hi}'] = visit.astype(np.int8)
    np.savez_compressed(os.path.join(ROOT, 'calib', 'attention_sources', f'trace_reve_fl_{seed}.npz'), t=t, floor=floor, **series)
    # --- la figure
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={'height_ratios': [3, 1.3]})
    ax[0].fill_between(t, -floor, floor, color='0.8', label='plancher du chaos (strates loin de tout lieu)')
    for k, (lo, hi) in enumerate(places):
        med = series[f'place_{lo}_{hi}']; ax[0].plot(t, med, lw=1.4, label=f'lieu {lo}–{hi} : Δf_l médian')
        ax[1].plot(t, series[f'm_{lo}_{hi}'], lw=1.2, label=f'm max, lieu {lo}–{hi}')
        v = series[f'visit_{lo}_{hi}'].astype(bool)
        if v.any(): ax[1].fill_between(t, 0, 1, where=v, color=f'C{k}', alpha=0.12, transform=ax[1].get_xaxis_transform())
    ax[0].axhline(0, color='k', lw=0.5); ax[0].set_ylabel('f_l (rêve) − f_l (éteint)'); ax[0].legend(fontsize=8, loc='upper left')
    ax[0].set_title(f'La trace du rêve dans la fréquence remémorée, seed {seed} (foyer 20 sous bruit 60–120, silence ensuite, bruit 320–360)')
    ax[1].axhline(0.3, color='k', lw=0.5, ls='--'); ax[1].set_ylabel('attachement m'); ax[1].set_xlabel('t (u.t.)'); ax[1].legend(fontsize=8, loc='upper left')
    for x in (60, 120, 320, 360): ax[0].axvline(x, color='0.6', lw=0.6, ls=':')
    fig.tight_layout(); out = os.path.join(ROOT, 'calib', 'attention_sources', f'trace_reve_fl_{seed}.png'); fig.savefig(out, dpi=110); print(f"figure : {out}")

if __name__ == '__main__':
    main()
