"""Les éclats tenus (30/11, soir, question d'Andréa) : existe-t-il déjà dans la FPS des moments d'activité haute qui ne
font pas perdre sa cohérence au tout ? Lu dans les sorties in situ (calib/attention_sources/insitu_<run>.npz) : activité
relative, surprise, cohérence locale R par strate, dispersion (std de ΣO sur W_f = 5 u.t., /√N) recalculée depuis O.
Un éclat = un épisode contigu d'activité relative > SEUIL (après t = 40, la référence du repos existant). Pour chacun :
l'habituel = la médiane des 40 u.t. qui précèdent ; la cohérence des strates qui portent l'éclat (les dix dont |O|
monte le plus) et du chœur : avant, au plus bas pendant, et à la fin ; la dispersion avant / pendant ; la surprise :
son pic et si elle retombe sous 1,1 × son niveau d'avant en moins d'une respiration (20 u.t.) après la fin.
Verdict (« inachevé » si le run s'arrête moins d'une respiration après l'éclat) : « tenu » si la cohérence des strates porteuses revient à ≥ 90 % de l'habituel avant la fin de l'éclat (elle
a pu plier) ET la surprise retombe ; « revenu » si la cohérence ne revient qu'après, dans la respiration ; sinon
« éparpillé ». La surprise est exigée (pic ≥ 1,2 × avant) : sans surprise ce n'est pas un éclat, c'est de l'activité.
usage : python3 calib/eclats_tenus.py [seuil=1.3] run ...   (ex. reve_12345 reve_off_12345 reve_7 reve_off_7)"""
import sys, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEUIL = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].replace('.', '', 1).isdigit() else 1.3
RUNS = [a for a in sys.argv[1:] if not a.replace('.', '', 1).isdigit()] or ['reve_12345', 'reve_off_12345', 'reve_7', 'reve_off_7']
dt = 0.1; WF = 50; BREATH = 200; HAB = 400

def episodes(mask):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]: j += 1
            out.append((i, j)); i = j + 1
        else: i += 1
    return out

def source(t0, t1):
    """Ce que le scénario faisait alors (lu dans run_insitu_memoire : les scénarios diffèrent, seul le temps est sûr)."""
    return f"t {t0:.0f}–{t1:.0f}"

totals = {}
for run in RUNS:
    d = np.load(os.path.join(ROOT, 'calib', 'attention_sources', f'insitu_{run}.npz')); t = d['t']; act = d['act']; sur = d['surprise']; R = d['R']; O = d['O']; N = O.shape[1]
    S = O.sum(axis=1); disp = np.full(len(t), np.nan)
    for i in range(WF, len(t)): disp[i] = S[i - WF:i].std() / np.sqrt(N)
    Rm = np.nanmean(R, axis=1)
    mask = np.isfinite(act) & (act > SEUIL) & (t >= 40)
    eps = [(i, j) for i, j in episodes(mask) if j - i + 1 >= 10]          # au moins une unité de temps
    print(f"\n=== {run} : {len(eps)} éclat(s) d'au moins 1 u.t. au-dessus de {SEUIL} (sur {100 * mask.mean():.0f} % des pas)")
    counts = {'tenu': 0, 'revenu': 0, 'éparpillé': 0, 'sans surprise': 0, 'inachevé': 0}
    for i, j in eps:
        h0 = max(0, i - HAB); hab = slice(h0, i); after = slice(j + 1, min(len(t), j + 1 + BREATH))
        dO = np.abs(O[i:j + 1]).mean(axis=0) - np.abs(O[hab]).mean(axis=0); carry = np.argsort(dO)[-10:]
        Rc = np.nanmean(R[:, carry], axis=1)
        Rc_hab, Rm_hab = np.nanmedian(Rc[hab]), np.nanmedian(Rm[hab])
        Rc_min, Rc_end, Rm_min = np.nanmin(Rc[i:j + 1]), np.nanmedian(Rc[max(i, j - 20):j + 1]), np.nanmin(Rm[i:j + 1])
        back_in = np.nonzero(Rc[i:j + 1] >= 0.9 * Rc_hab)[0]; i_min = int(np.nanargmin(Rc[i:j + 1]))
        came_back_during = len(back_in) and back_in[-1] > i_min
        Rc_after = np.nanmedian(Rc[after]) if (j + 1) < len(t) else np.nan
        d_hab, d_in = np.nanmedian(disp[hab]), np.nanmedian(disp[i:j + 1])
        s_hab, s_peak = np.nanmedian(sur[hab]), np.nanmax(sur[i:j + 1])
        s_after = sur[after]; back = np.nonzero(s_after <= 1.1 * s_hab)[0] if np.isfinite(s_hab) else []
        s_back_t = (back[0] * dt) if len(back) else None
        has_surprise = np.isfinite(s_hab) and s_peak >= 1.2 * s_hab
        if j + 1 + BREATH > len(t): verdict = 'inachevé'            # le run s'arrête dans l'éclat ou juste après : rien à conclure
        elif not has_surprise: verdict = 'sans surprise'
        elif came_back_during and s_back_t is not None: verdict = 'tenu'
        elif np.isfinite(Rc_after) and Rc_after >= 0.9 * Rc_hab and s_back_t is not None: verdict = 'revenu'
        else: verdict = 'éparpillé'
        counts[verdict] += 1
        print(f"  t {t[i]:6.1f}–{t[j]:6.1f} ({(j - i + 1) * dt:5.1f} u.t.) act max {np.nanmax(act[i:j + 1]):.2f} | {source(t[i], t[j]):24s} | strates {int(carry.min())}–{int(carry.max())} :"
              f" R porteuses {Rc_hab:.2f} → min {Rc_min:.2f} → fin {Rc_end:.2f} → après {Rc_after:.2f} ; chœur {Rm_hab:.2f} → min {Rm_min:.2f}"
              f" | dispersion {d_hab:.3f} → {d_in:.3f} | surprise {s_hab:.3f} → pic {s_peak:.3f}, retombe {'en %.1f u.t.' % s_back_t if s_back_t is not None else 'pas en 20 u.t.'} | {verdict}")
    print("  bilan :", ', '.join(f"{k} {v}" for k, v in counts.items()))
    for k, v in counts.items(): totals[k] = totals.get(k, 0) + v
print("\n=== total :", ', '.join(f"{k} {v}" for k, v in totals.items()))
