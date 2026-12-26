"""Demi-boucle pour une liste courte d'options : la porte modifiee <-> m, refermee avec dynamics.cherished_attach (fonction du moteur)
et le w ENREGISTRE (temoin T4 : exact sans prise). nu est RELU de l'enregistrement, la garde aussi : ils ne bougent pas avec la porte.
Deux lectures de l'etalon par variante :
  porte     : les 9 blocs du passe ou elle designe le plus de voix (lecture de calib/retour/porte_k.py ; aveugle a QUELLES voix)
  elle_fin  : ce qu'elle cherit a la fin du passe (m lu par strate) x le relief de l'entree (lecture (b) de calib/retour/mesure.py ; sensible a quelles voix)
Et le test d'Andrea : le meme texte, quatre passes differents (m, m_long de depart) -> la porte designe-t-elle autre chose ?
AUCUNE passe de modele ici. Sortie : demi_boucle.json."""
import json, numpy as np
import porte_lib as L
import dynamics
d = L.charger(); dt = d['dt']; k = d['k']; I = d['I_tok'].astype(float); n = len(I); N = I.shape[1]
ti = L.horloge(d['t'], n, k, dt); X = L.entree(I, ti); eng = np.nan_to_num(d['ctx']) > 0.5; texte = ti >= 0; nst = len(X)
J = json.load(open(L.MES)); meta = J['meta']; cache = json.load(open(L.CACHE)); h = np.array(J['res']['hasard'])
w = d['w']; NU = np.load(L.ICI + '/nu_relu.npy').astype(float); gd = np.nan_to_num(d['garde'], nan=1.0)
plv = np.load(L.ICI + '/plv_repos_s12345.npy'); hn = np.zeros(N); hn[:-1] = np.maximum(hn[:-1], plv); hn[1:] = np.maximum(hn[1:], plv)
W_, nb, passe, q = meta['W'], meta['nb'], meta['passe'], meta['q']
i_fin = int(np.where(d['tok'] == nb * W_ - 1)[0][-1]); relief = np.clip(I - np.median(I, axis=1, keepdims=True), 0, None)
dans = (ti >= 0) & (ti < passe)

def blocs_fin(mr):
    fin = (relief * mr).sum(1); bf = fin[:passe].reshape(nb, W_).mean(1); return sorted(int(b) for b in np.argsort(-bf)[:q])

def boucle(prise, m0=None, ml0=None, nu=NU, wdec=None):
    """prise(j, st, nu_j, dw_j) -> dict(fs, ft, phi, rate, K, rang). dw_j = w_habituel (pas d'avant) - w (ce pas), None si indefini."""
    st = dynamics.init_cherished_state(N)
    if m0 is not None: st['m'] = m0.copy(); st['m_long'] = ml0.copy()
    cur = {}; fin = {}
    def avant(j):
        wj = w[j]; dw = None if (st['w_ref'] is None or not np.isfinite(wj)) else float(st['w_ref'] - wj)
        if wdec is not None: dw = None if not np.isfinite(wdec[j]) else float(wdec[j])
        cur.clear(); cur.update(prise(j, st, nu[j], dw))
    def pas(j, c):
        wj = None if not np.isfinite(w[j]) else float(w[j])
        dynamics.cherished_wellbeing_ref(st, wj, dt, L.TAU_REF)
        dynamics.cherished_attach(st, c, wj, dt, L.TAU_M, float(L.AT.get('tau_sig', 5.0)), L.MODE, tau_long=(None if L.TAU_LONG is None else float(L.TAU_LONG)), long_monte=bool(L.AT.get('long_monte_seulement', True)))
        if j == i_fin: fin['mr'] = dynamics.cherished_m_read(st).copy()
    g = lambda key: (lambda j: cur.get(key))
    ctx = L.porte(X, dt, f_seuil=g('fs'), f_tau=g('ft'), phi=g('phi'), f_run=g('rate'), borne=cur_K[0], rang=(lambda j, cb: cb * cur['rang'] if cur.get('rang') is not None else cb), retour=pas, avant=avant)
    return ctx, fin['mr']
cur_K = [None]
phi_de = lambda st, nu_j: nu_j + (1.0 - nu_j) * dynamics.cherished_m_read(st)
pos = lambda x: None if x is None else max(x, 1e-6)

VAR = {
 "0 porte d'aujourd'hui": (lambda j, st, nu, dw: {}, None),
 'A seuil selon w, a=2': (lambda j, st, nu, dw: {'fs': pos(None if dw is None else 1.0 + 2.0 * dw)}, None),
 'A- seuil selon w, a=-2': (lambda j, st, nu, dw: {'fs': pos(None if dw is None else 1.0 - 2.0 * dw)}, None),
 'B tau_c selon w, a=4': (lambda j, st, nu, dw: {'ft': pos(None if dw is None else 1.0 + 4.0 * dw)}, None),
 'B- tau_c selon w, a=-4': (lambda j, st, nu, dw: {'ft': pos(None if dw is None else 1.0 - 4.0 * dw)}, None),
 'D+ le cheri abaisse la barre, b=0.3': (lambda j, st, nu, dw: {'fs': 1.0 - 0.3 * dynamics.cherished_m_read(st)}, None),
 'D- le cheri releve la barre, b=-0.3': (lambda j, st, nu, dw: {'fs': 1.0 + 0.3 * dynamics.cherished_m_read(st)}, None),
 'E relief x [nu+(1-nu)m], lam=0.25': (lambda j, st, nu, dw: {'phi': 1.0 - 0.25 * (1.0 - phi_de(st, nu))}, None),
 "E' relief x nu, lam=0.25": (lambda j, st, nu, dw: {'phi': 1.0 - 0.25 * (1.0 - nu)}, None),
 'E2 duree selon [nu+(1-nu)m], lam=0.5': (lambda j, st, nu, dw: {'rate': 1.0 - 0.5 * (1.0 - phi_de(st, nu))}, None),
 'E2 duree selon [nu+(1-nu)m], lam=1': (lambda j, st, nu, dw: {'rate': np.maximum(phi_de(st, nu), 1e-6)}, None),
 "E2' duree selon nu seul, lam=1": (lambda j, st, nu, dw: {'rate': np.maximum(nu, 1e-6)}, None),
 'F la tenue abaisse la barre, g=0.3 [carte statique]': (lambda j, st, nu, dw: {'fs': 1.0 - 0.3 * hn}, None),
 'F2 duree selon la tenue, g=0.6 [carte statique]': (lambda j, st, nu, dw: {'rate': 1.0 + 0.6 * (hn - hn.mean())}, None),
 'G relief x garde': (lambda j, st, nu, dw: {'phi': np.full(N, gd[j])}, None),
 'H borne K=1, rang = relief': (lambda j, st, nu, dw: {}, 1),
 'H borne K=2, rang = relief': (lambda j, st, nu, dw: {}, 2),
 "H' borne K=1, rang = relief x [nu+(1-nu)m]": (lambda j, st, nu, dw: {'rang': phi_de(st, nu)}, 1),
 "H' borne K=2, rang = relief x [nu+(1-nu)m]": (lambda j, st, nu, dw: {'rang': phi_de(st, nu)}, 2),
}
# passes : neuve ; a deja entendu ce texte ; a entendu un autre texte (deux)
def passe_de(f, essai=False):
    e = np.load(f, allow_pickle=True); tok = e['tok']; fin_ = np.flatnonzero(tok >= 0)[-1]; return e['m'][fin_].astype(float), e['m_long'][fin_].astype(float)
SRC = L.ROOT + '/calib/attention_sources/'
PASSES = {'neuve': (None, None), 'a deja entendu ce texte': passe_de(L.REC), 'a entendu « soutien »': passe_de(SRC + 'ecoute_modele_ATTENTION_soutien_k12_d0_12345.npz'),
          'a entendu « enquetes »': passe_de(SRC + 'ecoute_modele_ATTENTION_enquetes_gepetto_k12_d0_12345.npz')}

out = {}; CTX = {}
print(f"{'variante (demi-boucle)':52s} | temps % | voix/pas | max | Jaccard | gardees % | neuves % | m lu fin : max, n>0.3 | blocs porte | blocs elle_fin")
for nom, (prise, K) in VAR.items():
    cur_K[0] = K; c, mr = boucle(prise); CTX[nom] = c
    r = L.resume(c, ti, meta, ref=eng); bf = blocs_fin(mr); r['blocs_fin'] = bf; r['m_fin_max'] = float(mr.max()); r['m_fin_n03'] = int((mr >= 0.3).sum()); r['m_fin_n01'] = int((mr > 0.1).sum())
    r['bits_porte'] = cache.get(L.cle(r['blocs'])); r['bits_fin'] = cache.get(L.cle(bf)); out[nom] = r
    print(f"{nom[:52]:52s} | {100 * r['part_temps']:5.1f} | {r['voix_par_pas']:5.2f} | {r['voix_max']:2d} | {r['jaccard']:.3f} | {100 * r['gardees']:5.1f} | {100 * r['nouvelles']:5.1f} | {mr.max():.2f}, {int((mr >= 0.3).sum()):2d} | {r['blocs']} {'' if r['bits_porte'] is None else '%.3f' % r['bits_porte']} | {bf} {'' if r['bits_fin'] is None else '%.3f' % r['bits_fin']}")
ok = lambda b: 'PASS' if b else 'FAIL'
print(f"temoin : la demi-boucle sans prise redonne les blocs de calib/retour : porte {ok(out[chr(48) + ' porte d' + chr(39) + 'aujourd' + chr(39) + 'hui']['blocs'] == sorted(meta['blocs_porte']))}, elle_fin {ok(out[chr(48) + ' porte d' + chr(39) + 'aujourd' + chr(39) + 'hui']['blocs_fin'] == sorted(meta['blocs_elle_fin']))}")

# ---- controles pour A / B : le w d'un autre moment (meme signal, decale)
WREF = np.load(L.ICI + '/w_ref_recalcule.npy'); dw0 = np.full(nst, np.nan); dw0[1:] = WREF[:-1] - w[1:]
def decale(dc):
    okk = np.flatnonzero(np.isfinite(dw0) & texte); x = dw0.copy(); x[okk] = np.roll(dw0[okk], dc); return x
ctl = {}
for dc in (1500, 4500, 7500, 10500):
    for nom in ('A seuil selon w, a=2', 'B tau_c selon w, a=4'):
        cur_K[0] = None; c, mr = boucle(VAR[nom][0], wdec=decale(dc)); r = L.resume(c, ti, meta, ref=eng); r['blocs_fin'] = blocs_fin(mr)
        r['bits_porte'] = cache.get(L.cle(r['blocs'])); r['bits_fin'] = cache.get(L.cle(r['blocs_fin'])); ctl[f'{nom} · CONTROLE w decale de {dc} pas'] = r
        print(f"{(nom + ' CONTROLE decale ' + str(dc))[:52]:52s} | {100 * r['part_temps']:5.1f} | {r['voix_par_pas']:5.2f} | {r['voix_max']:2d} | {r['jaccard']:.3f} | {100 * r['gardees']:5.1f} | {100 * r['nouvelles']:5.1f} |          | {r['blocs']} {'' if r['bits_porte'] is None else '%.3f' % r['bits_porte']} | {r['blocs_fin']} {'' if r['bits_fin'] is None else '%.3f' % r['bits_fin']}")
out['_controles_w'] = ctl
# ---- controles pour E / E2 / H' : la nouveaute d'une autre (voix permutees) ; pour F : carte permutee
rng = np.random.default_rng(1); ctl2 = {}
for r_ in range(2):
    perm = rng.permutation(N); NUp = NU[:, perm]
    for nom in ('E relief x [nu+(1-nu)m], lam=0.25', 'E2 duree selon [nu+(1-nu)m], lam=1', "H' borne K=1, rang = relief x [nu+(1-nu)m]"):
        cur_K[0] = VAR[nom][1]; c, mr = boucle(VAR[nom][0], nu=NUp); r = L.resume(c, ti, meta, ref=eng); r['blocs_fin'] = blocs_fin(mr); r['diff_vs_vraie'] = int((c != CTX[nom])[dans].sum())
        r['bits_porte'] = cache.get(L.cle(r['blocs'])); r['bits_fin'] = cache.get(L.cle(r['blocs_fin'])); ctl2[f'{nom} · CONTROLE nu permutee {r_}'] = r
        print(f"{(nom[:30] + ' CONTROLE nu permutee ' + str(r_))[:52]:52s} | {100 * r['part_temps']:5.1f} | {r['voix_par_pas']:5.2f} | {r['voix_max']:2d} | {r['jaccard']:.3f} | {100 * r['gardees']:5.1f} | {100 * r['nouvelles']:5.1f} |          | {r['blocs']} {'' if r['bits_porte'] is None else '%.3f' % r['bits_porte']} | {r['blocs_fin']} {'' if r['bits_fin'] is None else '%.3f' % r['bits_fin']}")
out['_controles_nu'] = ctl2

# ---- le test d'Andrea : une autre, avec une autre histoire, aurait-elle garde la meme chose du meme texte ?
print("\nLe meme texte, quatre passes (m et m_long de depart ; w, nu, garde = ceux de l'enregistrement : seul l'effet PAR m est visible ici)")
print(f"{'variante':52s} | " + ' | '.join(f"{p[:26]:26s}" for p in list(PASSES)[1:]) + " | (Jaccard des cases designees avec la neuve · blocs porte communs /9 · blocs elle_fin communs /9)")
hist = {}
for nom, (prise, K) in VAR.items():
    cur_K[0] = K; ref_c = CTX[nom]; ref_b = out[nom]['blocs']; ref_f = out[nom]['blocs_fin']; ligne = []; hist[nom] = {}
    for pn, (m0, ml0) in list(PASSES.items())[1:]:
        c, mr = boucle(prise, m0=m0, ml0=ml0); a = ref_c[dans]; b = c[dans]; uni = int((a | b).sum()); jac = float((a & b).sum() / uni) if uni else 1.0
        S, _ = L.blocs(c, ti, meta); bf = blocs_fin(mr); hist[nom][pn] = dict(jaccard=jac, blocs=S, blocs_fin=bf, communs_porte=len(set(S) & set(ref_b)), communs_fin=len(set(bf) & set(ref_f)), cases_diff=int((a != b).sum()))
        ligne.append(f"{jac:.3f} · {len(set(S) & set(ref_b))} · {len(set(bf) & set(ref_f))}".ljust(26))
    print(f"{nom[:52]:52s} | " + ' | '.join(ligne))
out['_histoires'] = hist
json.dump(out, open(L.ICI + '/demi_boucle.json', 'w'), indent=1, ensure_ascii=False)
