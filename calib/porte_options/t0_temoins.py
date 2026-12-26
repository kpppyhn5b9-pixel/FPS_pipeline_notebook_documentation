"""Temoins avant tout apercu :
 T1  la fonction du moteur, seule, redonne la porte enregistree (0 case differente) ;
 T2  ma recopie de la regle, sans prise, redonne la fonction du moteur (0 case differente) ;
 T3  chaque prise a sa valeur neutre : 0 case differente ;
 T4  demi-boucle : la porte + la fonction du moteur cherished_attach, nourrie du w ENREGISTRE, redonne m et m_long enregistres ;
 T5  les blocs de l'etalon : ceux de calib/retour (blocs_porte) ;
 T6  lecture de s : s = c * [nu + (1 - nu) * m_lu] avec c = le contexte instantane ; part des cases ou nu se relit.
"""
import numpy as np, json
import porte_lib as L
d = L.charger(); dt = d['dt']; k = d['k']; I = d['I_tok'].astype(float); n = len(I); N = I.shape[1]
ti = L.horloge(d['t'], n, k, dt); _dif = np.flatnonzero(ti != np.where(d['tok'] >= 0, d['tok'], -1))
print(f"horloge du moteur (int) vs colonne tok enregistree (floor) : {len(_dif)} pas different(s) : {_dif.tolist()} (t = {d['t'][_dif].tolist()}) : le moteur donne deja le token 0 a ce pas")
X = L.entree(I, ti); eng = np.nan_to_num(d['ctx']) > 0.5
meta = json.load(open(L.MES))['meta']
ok = lambda b: 'PASS' if b else 'FAIL'

c1 = L.porte_moteur(X, dt); n1 = int((c1 != eng).sum())
print(f"T1 fonction du moteur seule vs porte enregistree : {n1} cases differentes sur {eng.size} -> {ok(n1 == 0)}")
c2 = L.porte(X, dt); n2 = int((c2 != c1).sum())
print(f"T2 recopie sans prise vs fonction du moteur : {n2} cases differentes -> {ok(n2 == 0)}")
un = np.ones(len(X)); unN = np.ones((len(X), N))
tests = {'f_seuil=1 (scalaire)': dict(f_seuil=un), 'f_seuil=1 (par voix)': dict(f_seuil=unN), 'f_tau=1 (scalaire)': dict(f_tau=un), 'f_tau=1 (par voix)': dict(f_tau=unN),
         'phi=1': dict(phi=unN), 'borne=N': dict(borne=N), 'borne=None': dict(borne=None)}
for nom, kw in tests.items():
    c = L.porte(X, dt, **kw); nd = int((c != eng).sum()); print(f"T3 {nom:24s}: {nd} cases differentes -> {ok(nd == 0)}")

# T4 : demi-boucle porte <-> m, avec les fonctions du moteur et le w enregistre
import dynamics
st = dynamics.init_cherished_state(N); w = d['w']; M = np.zeros((len(X), N)); ML = np.zeros((len(X), N)); WREF = np.full(len(X), np.nan)
def pas(j, c):
    wj = None if not np.isfinite(w[j]) else float(w[j])
    dynamics.cherished_wellbeing_ref(st, wj, dt, L.TAU_REF)
    dynamics.cherished_attach(st, c, wj, dt, L.TAU_M, float(L.AT.get('tau_sig', 5.0)), L.MODE, tau_long=(None if L.TAU_LONG is None else float(L.TAU_LONG)), long_monte=bool(L.AT.get('long_monte_seulement', True)))
    M[j] = st['m']; ML[j] = st['m_long']; WREF[j] = np.nan if st['w_ref'] is None else st['w_ref']
L.porte(X, dt, retour=pas)
em = float(np.abs(M - d['m']).max()); el = float(np.abs(ML - d['m_long']).max())
print(f"T4 demi-boucle (porte + cherished_attach du moteur + w enregistre) : ecart max sur m {em:.3e}, sur m_long {el:.3e} -> {ok(em == 0.0 and el == 0.0)} (exact) / {ok(em < 1e-12 and el < 1e-12)} (a 1e-12)")
np.save(L.ICI + '/w_ref_recalcule.npy', WREF)
S, bp = L.blocs(eng, ti, meta); print(f"T5 blocs de l'etalon : {S} ; ceux de calib/retour : {sorted(meta['blocs_porte'])} -> {ok(S == sorted(meta['blocs_porte']))}")

# T6 : relire nu depuis s
c_inst = np.clip((X - np.median(X, axis=1, keepdims=True)) / L.SCALE, 0.0, 1.0); mr = np.maximum(d['m'], d['m_long']); s = d['s']
texte = ti >= 0
pos = (c_inst > 0) & texte[:, None]
phi_rel = np.where(pos, s / np.where(pos, c_inst, 1.0), np.nan)           # phi = nu + (1 - nu) * m_lu, la ou c > 0
print(f"T6 s <= c partout pendant le texte : {ok(bool((s[texte] <= c_inst[texte] + 1e-12).all()))} ; cases c > 0 : {100 * pos[texte].mean():.1f} % ; phi relu min {np.nanmin(phi_rel):.3f} max {np.nanmax(phi_rel):.3f}")
hors = (~texte)
print(f"   hors texte : s > 0 sur {100 * (s[hors] > 0).any(1).mean():.1f} % des pas (rappel / reve : contexte interne) ; etats pendant le texte : {dict(zip(*np.unique(d['etat'][texte], return_counts=True)))}")
# avant la naissance de la memoire de soi (t < 20) nu = 1 ; ensuite nu = clip((u/med(u) - 1)/2)
den = 1.0 - mr; nu = np.where(pos & (den > 1e-9), (phi_rel - mr) / np.where(den > 1e-9, den, 1.0), np.nan)
print(f"   nu relu : min {np.nanmin(nu):.4f} max {np.nanmax(nu):.4f} ; part de nu = 0 parmi les cases lues {100 * np.nanmean(nu[pos] <= 1e-9):.1f} %, nu = 1 : {100 * np.nanmean(nu[pos] >= 1 - 1e-9):.1f} % ; moyenne {np.nanmean(nu[pos]):.3f}")
# la ou la porte regarde : les cases au-dessus du seuil (above) ont-elles c_inst > 0 ?
_, AB, CB = L.porte(X, dt, retour='tout')
print(f"   cases au-dessus du seuil de la porte (above) : {int(AB[texte].sum())} ; dont c instantane > 0 (phi lisible) : {100 * (AB & pos)[texte].sum() / max(AB[texte].sum(), 1):.1f} %")
print(f"   cases avec relief lisse > 0 : {int((CB > 0)[texte].sum())} ; dont phi lisible : {100 * ((CB > 0) & pos)[texte].sum() / max((CB > 0)[texte].sum(), 1):.1f} %")
# quelques faits sur l'etat enregistre
wt = w[texte & np.isfinite(w)]; wr = WREF[texte & np.isfinite(w)]
print(f"etat pendant le texte : w moyen {wt.mean():.3f}, ecart-type {wt.std():.3f}, min {wt.min():.3f}, max {wt.max():.3f} ; w - w_habituel : ecart-type {np.std(wt - wr):.3f}, min {np.min(wt - wr):+.3f}, max {np.max(wt - wr):+.3f}")
print(f"   w indefini sur {int((~np.isfinite(w)).sum())} pas (jusqu'a t = {d['t'][np.isfinite(w)][0]:.1f}) ; garde < 1 sur {100 * (d['garde'][texte] < 1).mean():.1f} % du texte (min {np.nanmin(d['garde'][texte]):.2f}) ; eclat en cours {100 * np.isin(d['eclat_etat'][texte], (1, 2)).mean():.1f} % ; tenue > 0 {100 * (d['eclat_tenue'][texte] > 0).mean():.1f} % ; soi max {d['soi'].max():.2f}")
