"""Trois lectures legeres, sans modele ni simulation, sur des runs DEJA enregistres :
 (1) la borne a tempo lent (k = 24, le regime « registre ») : exact pour la porte (elle ne lit que l'entree) ;
 (2) « aimer le geste plutot que le foyer », cote nouveaute : sur les huit foyers du banc de resonance (graine 12345), la surprise des
     voix designees vient-elle de leurs amplitudes (le monde) ou de leurs rythmes (que le geste de l'attention deplace) ?
     La memoire de soi est rejouee hors boucle avec la fonction du moteur (update_self_memory) sur A et f enregistres ;
 (3) meme question cote tenue du corps : l'accrochage vivant des paires (moyenne glissante tau = 5 de e^{i(theta_n - theta_n+1)})
     sur les voix du foyer, avec le foyer (donc avec le geste) et dans le temoin sans entree ; et ce qu'une porte qui lirait cette
     tenue designerait avec l'une ou l'autre (hors boucle, sur l'entree enregistree du foyer).
"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import json, numpy as np
import porte_lib as L
import dynamics
ok = lambda b: 'PASS' if b else 'FAIL'
# ---------------------------------------------------------------- (1) la borne a k = 24
d = L.charger(); dt = d['dt']; I = d['I_tok'].astype(float); n = len(I); N = I.shape[1]; J = json.load(open(L.MES)); meta = J['meta']; cache = json.load(open(L.CACHE)); h = np.array(J['res']['hasard'])
print("(1) la borne, selon le tempo (porte seule, ne lit que l'entree : ce que le moteur designerait, exactement)")
print("  k | borne | temps designe % | voix par pas | max | voix distinctes | blocs | bits si en cache")
for k in (12, 24):
    ti = L.horloge_k(n, k, dt); X = L.entree(I, ti); base = L.porte(X, dt)
    for K in (None, 3, 2, 1):
        c = base if K is None else L.porte(X, dt, borne=K); r = L.resume(c, ti, meta, ref=base); b = cache.get(L.cle(r['blocs']))
        print(f" {k:2d} | {str(K):5s} | {100 * r['part_temps']:5.1f} | {r['voix_par_pas']:.2f} | {r['voix_max']:2d} | {r['voix_distinctes']:3d} | {r['blocs']} | {'' if b is None else '%.3f (%d %%)' % (b, 100 * (h < b).mean())}")

# ---------------------------------------------------------------- (2) et (3) : les huit foyers du banc de resonance
RES = (os.environ.get('FPS_RES', '.') + '/'); FOY = {14: 'res_bal_c14_s12345', 26: 'res_bal_c26_s12345', 38: 'res_bal_c38_s12345', 44: 'res_bal_c44_s12345', 50: 'res_bal_c50_s12345',
                                         61: 'res_l6_tenu_s12345', 72: 'res_bal_c72_s12345', 83: 'res_l6_disp_s12345'}
T = np.load(RES + 'res_tem_s12345.npz', allow_pickle=True)
def memoire(A, F, t, dtx):
    mem = dynamics.init_self_memory(A.shape[1]); U = np.full(A.shape, np.nan); UA = np.full(A.shape, np.nan); UF = np.full(A.shape, np.nan)
    for j in range(len(t)):
        if t[j] >= 20.0:
            r = dynamics.update_self_memory(mem, A[j].astype(float), F[j].astype(float), dtx, 2.0, 40.0); U[j] = r['u']; UA[j] = np.abs(r['uA']); UF[j] = np.abs(r['uf'])
    return U, UA, UF
def nu_de(u): return np.clip((u / np.maximum(np.median(u, axis=1, keepdims=True), 1e-9) - 1.0) / L.NOV, 0.0, 1.0)
def tenue_vive(theta, dtx, tau=5.0):
    """Accrochage vivant : |moyenne glissante (tau) de e^{i(theta_n - theta_n+1)}| par paire ; par voix : sa paire la plus accrochee."""
    z = np.exp(1j * (theta[:, :-1] - theta[:, 1:])); kk = min(1.0, dtx / tau); e = np.zeros(z.shape, complex); cur = z[0].copy()
    for j in range(len(z)): cur = cur + kk * (z[j] - cur); e[j] = cur
    p = np.abs(e); hv = np.zeros(theta.shape); hv[:, :-1] = np.maximum(hv[:, :-1], p); hv[:, 1:] = np.maximum(hv[:, 1:], p); return hv
tT = T['t']; dtx = float(T['dt']); UT, UAT, UFT = memoire(T['A'], T['F'], tT, dtx); HT = tenue_vive(T['theta'], dtx)
mt = (tT >= 100)
print(f"\ntemoin de la relecture de la memoire de soi (run sans entree) : ecart max entre la surprise rejouee et la surprise enregistree, t >= 100 : {np.nanmax(np.abs(UT[mt] - T['u'][mt])):.2e} (valeurs jusqu'a {np.nanmax(T['u'][mt]):.2f}) -> {ok(np.nanmax(np.abs(UT[mt] - T['u'][mt])) < 1e-3)} (a 1e-3 : A et f sont ranges en simple precision)")
print("\n(2) la surprise des voix designees pendant le foyer (230-260) : part des amplitudes (le monde) et part des rythmes (que le geste deplace)")
print(" centre | voix designees | surprise : amplitudes · rythmes (meme voix dans le temoin) | part des rythmes | nu lu par la saillance | nu si l'on ne lisait que les amplitudes | nu des memes voix dans le temoin")
lignes3 = []
for c, f in FOY.items():
    R = np.load(RES + f + '.npz', allow_pickle=True); t = R['t']; U, UA, UF = memoire(R['A'], R['F'], t, dtx); m = (t >= 230) & (t < 260)
    des = (np.nan_to_num(R['ctx']) > 0.5); vo = des[m].mean(0) > 0.5                     # les voix designees plus de la moitie de la fenetre
    ua, uf = UA[m][:, vo].mean(), UF[m][:, vo].mean(); uat, uft = UAT[m][:, vo].mean(), UFT[m][:, vo].mean()
    nu = nu_de(U[m])[:, vo].mean(); nuA = nu_de(UA[m])[:, vo].mean(); nut = nu_de(UT[m])[:, vo].mean()
    print(f"   {c:2d}   | {int(vo.sum()):2d} | {ua:.3f} · {uf:.3f}  ({uat:.3f} · {uft:.3f}) | {100 * uf / (ua + uf):4.1f} % | {nu:.2f} | {nuA:.2f} | {nut:.2f}")
    # (3) la tenue vive sur ces voix : avec le foyer (et le geste), sans (temoin), avant (150-200)
    H = tenue_vive(R['theta'], dtx); av = (t >= 150) & (t < 200)
    Xf = R['In'].astype(float); Xf = np.nan_to_num(Xf)
    base = L.porte(Xf, dtx)
    def lit(Hx, g=0.6):
        med = np.median(Hx, axis=1, keepdims=True); return L.porte(Xf, dtx, f_seuil=1.0 - g * (Hx - med))
    ca = lit(H); cb = lit(HT)
    lignes3.append((c, int(vo.sum()), H[av][:, vo].mean(), HT[m][:, vo].mean(), H[m][:, vo].mean(), (H[m][:, vo] > 0.8).mean(), (HT[m][:, vo] > 0.8).mean(),
                    base[m].sum(1).mean(), cb[m].sum(1).mean(), ca[m].sum(1).mean(), int((base != np.nan_to_num(R['ctx']) > 0.5)[t >= 100].sum()) if False else int(((base[t >= 100]) != des[t >= 100]).sum())))
print("\n(3) la tenue vive des voix du foyer (accrochage glissant de leurs paires, tau = 5), et ce qu'une porte qui la lirait designerait")
print(" centre | voix | tenue avant (150-200) | pendant, SANS foyer (temoin) | pendant, AVEC foyer et geste | part des voix accrochees (> 0.8) : avec · sans | voix designees par pas : porte d'aujourd'hui · porte lisant la tenue du temoin · porte lisant la tenue du run (avec le geste) | temoin porte hors boucle (cases differentes)")
for c, nv, a, b_, cc, pa, pb, v0, vb, va, nd in lignes3:
    print(f"   {c:2d}   | {nv:2d} | {a:.2f} | {b_:.2f} | {cc:.2f} | {100 * pa:3.0f} % · {100 * pb:3.0f} % | {v0:5.2f} · {vb:5.2f} · {va:5.2f} | {nd} -> {ok(nd == 0)}")
