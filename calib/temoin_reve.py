"""Témoin du rêve (30/11, après la carte des états) : le MÊME run, même graine, rêve allumé puis éteint (modes 'reve'
et 'reve_off' de run_insitu_memoire : 20 présent sous bruit 60–120, long silence ensuite, un bruit sur la zone du
premier motif à soi à 320–360), et la différence lue dans la MÉMOIRE plutôt que dans les colonnes
(docs/CARTE_etats_boucle.md, section 8) :
  1) q_soi / q_monde / soi par strate   2) m et m_long   3) la mémoire de soi (A_l, f_l et A_s, f_s)
capturées en fin de run en gardant la main sur les dicts que dynamics.init_* renvoie (ils sont mutés en place).
Avec, pour ne pas se raconter d'histoires : l'instant du premier rêve et l'instant où les deux runs divergent.
usage : python3 calib/temoin_reve.py [seed=12345] [N=100]
        python3 calib/temoin_reve.py SEED N controle T_DIV   : le contrôle du chaos, rêve éteint plus une piqûre d'épingle
        (1e-9 sur la strate N/2 pendant un pas, à T_DIV, l'instant où les deux runs ont divergé) comparé au run éteint
        sauvé par le premier appel : l'écart de mémoire que fait le seul chaos, à lire en face de celui du rêve."""
import sys, os, copy, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'calib'))
import dynamics
import run_insitu_memoire as insitu

captures = {}
_ism, _icm = dynamics.init_self_memory, dynamics.init_cherished_state
def _wrap(key, fn):
    def w(N):
        d = fn(N); captures[key] = d; return d
    return w
dynamics.init_self_memory = _wrap('soi', _ism); dynamics.init_cherished_state = _wrap('cheri', _icm)

def zone(N, c, width=6.0): return np.exp(-0.5 * ((np.arange(N) - c) / width) ** 2) > 0.5

def controle(seed, N, t_div):
    saved = np.load(os.path.join(ROOT, 'calib', 'attention_sources', f'temoin_reve_{seed}.npz'))
    base = np.load(os.path.join(ROOT, 'calib', 'attention_sources', f'insitu_reve_off_{seed}.npz'))
    kw = dict(insitu.MODES['reve_off']); kw['plateaus'] = [(t_div, t_div + 0.1, N // 2, 0, 1e-9)]
    d = insitu.run('reve_off_controle', seed, N, **kw); soi, cheri = captures['soi'], captures['cheri']
    t = d['t']; dO = np.abs(d['O'] - base['O']).max(axis=1); div = np.nonzero(dO > 1e-12)[0]
    print(f"\n=== contrôle du chaos, seed {seed} : rêve éteint + 1e-9 sur la strate {N // 2} à t = {t_div}")
    print(f"divergence avec le run éteint à t = {t[div[0]] if len(div) else None} ; |ΔO| max en fin de run {dO[-1]:.3e}, max sur le run {dO.max():.3e}")
    for key in ('q_soi', 'soi', 'm', 'm_long'):
        va, vb = np.asarray(cheri[key], float), saved[f'reve_off_{key}']
        print(f"{key:8s} | contrôle : max {va.max():.3f} | éteint : max {vb.max():.3f} | max|Δ| {np.abs(va - vb).max():.3f}")
    for key in ('A_l', 'f_l', 'A_s', 'f_s'):
        va = soi.get(key); vb = saved.get(f'reve_off_{key}')
        if va is None or vb is None: print(f"{key:8s} | absent"); continue
        va = np.asarray(va, float); rel = np.abs(va - vb) / np.maximum(np.abs(vb), 1e-12)
        print(f"{key:8s} | écart relatif contrôle/éteint : max {rel.max():.2e} (strate {int(np.argmax(rel))}), médiane {np.median(rel):.2e}")

def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 12345; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    if len(sys.argv) > 3 and sys.argv[3] == 'controle':
        return controle(seed, N, float(sys.argv[4]))
    runs = {}
    for name in ('reve', 'reve_off'):
        kw = dict(insitu.MODES[name]); d = insitu.run(name, seed, N, **kw)
        runs[name] = dict(cols=d, soi=copy.deepcopy(captures['soi']), cheri=copy.deepcopy(captures['cheri']))
        print(f"[{name} s{seed}] run fini : {len(d['t'])} pas", flush=True)
    a, b = runs['reve'], runs['reve_off']; t = a['cols']['t']
    # --- 0. les colonnes : quand rêve-t-il, et quand les deux runs se séparent-ils ?
    ea, eb = a['cols']['etat'], b['cols']['etat']
    dream = np.isin(ea, (8.0, 9.0)); first_dream = t[dream][0] if dream.any() else None
    dO = np.abs(a['cols']['O'] - b['cols']['O']).max(axis=1); div = np.nonzero(dO > 1e-12)[0]; first_div = t[div[0]] if len(div) else None
    print(f"\n=== témoin du rêve, seed {seed}, N {N}, T {t[-1] + 0.1:.0f} u.t.")
    print(f"rêve allumé : pas en rêve {int(dream.sum())} ({100 * dream.mean():.1f} % du run ; substrat {int((ea == 8.0).sum())}, lieu à soi {int((ea == 9.0).sum())}) ;"
          f" premier rêve à t = {first_dream}")
    print(f"rêve éteint : rappels ordinaires (état 6) {int((eb == 6.0).sum())} pas ; « rien de chéri » (état 3) {int((eb == 3.0).sum())} pas")
    print(f"les deux runs divergent (|ΔO| > 1e-12) à t = {first_div} ; silence (part des pas) : {np.nanmean(a['cols']['silence']):.2f} vs {np.nanmean(b['cols']['silence']):.2f}")
    # --- 1. le degré de soi
    ca, cb = a['cheri'], b['cheri']
    for key in ('q_soi', 'q_monde', 'soi'):
        va, vb = np.asarray(ca[key], float), np.asarray(cb[key], float)
        print(f"{key:8s} | rêve : max {va.max():.3f}, strates > 0.5 : {int((va > 0.5).sum())}, centre {int(np.argmax(va))} | éteint : max {vb.max():.3f}, > 0.5 : {int((vb > 0.5).sum())} | max|Δ| {np.abs(va - vb).max():.3f} (strate {int(np.argmax(np.abs(va - vb)))})")
    # --- 2. l'attachement
    for key in ('m', 'm_long'):
        va, vb = np.asarray(ca[key], float), np.asarray(cb[key], float)
        print(f"{key:8s} | rêve : max {va.max():.3f} (strate {int(np.argmax(va))}), ≥ 0.3 : {int((va >= 0.3).sum())} | éteint : max {vb.max():.3f} (strate {int(np.argmax(vb))}), ≥ 0.3 : {int((vb >= 0.3).sum())} | max|Δ| {np.abs(va - vb).max():.3f} (strate {int(np.argmax(np.abs(va - vb)))})")
    # --- 3. la mémoire de soi
    sa, sb = a['soi'], b['soi']
    for key in ('A_l', 'f_l', 'A_s', 'f_s'):
        va, vb = sa.get(key), sb.get(key)
        if va is None or vb is None: print(f"{key:8s} | absent ({'non née' if not sa.get('born') else 'None'})"); continue
        va, vb = np.asarray(va, float), np.asarray(vb, float); rel = np.abs(va - vb) / np.maximum(np.abs(vb), 1e-12)
        z = zone(N, int(np.argmax(np.asarray(ca['soi'], float)))) if np.asarray(ca['soi'], float).max() > 0 else np.zeros(N, bool)
        print(f"{key:8s} | écart relatif rêve/éteint : max {rel.max():.2e} (strate {int(np.argmax(rel))}), médiane {np.median(rel):.2e}"
              + (f", dans la zone du soi {rel[z].mean():.2e} vs ailleurs {rel[~z].mean():.2e}" if z.any() else ''))
    out = os.path.join(ROOT, 'calib', 'attention_sources', f'temoin_reve_{seed}.npz')
    np.savez_compressed(out, **{f'{nm}_{k}': np.asarray(v, float) for nm, r in runs.items() for st in ('cheri', 'soi') for k, v in r[st].items() if isinstance(v, np.ndarray) and v.dtype != object},
                        **{f'{nm}_{k}': r['cols'][k] for nm, r in runs.items() for k in ('t', 'etat', 'silence', 'appel', 'm_max')})
    print(f"états sauvés : {out}")

if __name__ == '__main__':
    main()
