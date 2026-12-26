"""L'etalon de calib/retour (meme contexte, meme suite, meme lecture que porte_k.py / mesure.py), sur la COPIE du cache de ce dossier.
Budget : au plus 20 passes de modele au total, comptees dans passes_modele.json (une selection deja en cache ne coute rien).
usage: p3_etalon.py <selections.json>   # {nom: [blocs]} ; ecrit etalon_resultats.json"""
import os; _OUT = os.environ.get('FPS_OUT', '.')   # dossier de travail (sorties, fichiers intermediaires)
import sys, os, json, numpy as np, torch
import porte_lib as L
torch.set_num_threads(1)
BUDGET = 20
sel = json.load(open(sys.argv[1])); J = json.load(open(L.MES)); me = J['meta']; cache = json.load(open(L.CACHE))
compte = json.load(open(L.COMPTE)) if os.path.exists(L.COMPTE) else {'passes': 0, 'cles': []}
a_noter = []
for nom, S in sel.items():
    c = L.cle(S)
    if c not in cache and c not in a_noter: a_noter.append(c)
print(f"{len(sel)} selections, {len(a_noter)} a noter ; passes deja faites : {compte['passes']} ; budget {BUDGET}")
if compte['passes'] + len(a_noter) + (1 if (os.environ.get('TEMOIN') == '1' and 'temoin_chemin' not in compte) else 0) > BUDGET:
    print('REFUS : depasserait le budget'); sys.exit(1)
if a_noter:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    M = 'Qwen/Qwen2.5-0.5B'; et = np.load(L.ETATS, allow_pickle=True); ids = et['ids'].astype(int)
    W, nb, passe = me['W'], me['nb'], me['passe']; amorce = 8; suite = ids[passe:]; note = np.arange(amorce, len(suite))
    tk = AutoTokenizer.from_pretrained(M, local_files_only=True); mdl = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, local_files_only=True); mdl.eval()
    TROU = tk(' (…) ', add_special_tokens=False)['input_ids']
    def contexte(blocs):
        blocs = sorted(set(blocs)); out = []; prec = None
        for b in blocs:
            if prec is not None and b != prec + 1: out += TROU
            out += ids[b * W:(b + 1) * W].tolist(); prec = b
        if blocs and blocs[-1] != nb - 1: out += TROU
        return out
    # temoin du chemin : une selection DEJA en cache, renotee, doit redonner sa valeur (ne compte pas comme une passe nouvelle : elle ne mesure rien de neuf, mais elle coute un calcul ; comptee quand meme)
    if os.environ.get('TEMOIN') == '1' and 'temoin_chemin' not in compte:
        ct = L.cle(me['blocs_porte']); ctx_ = contexte(me['blocs_porte']); x = torch.tensor([ctx_ + suite.tolist()])
        with torch.no_grad(): lg = mdl(input_ids=x).logits[0]
        lp = torch.log_softmax(lg[len(ctx_) + note - 1].double(), -1); v = float(-lp[torch.arange(len(note)), torch.tensor(suite[note])].mean() / np.log(2))
        compte['passes'] += 1; compte['temoin_chemin'] = dict(cle=ct, recalcule=v, cache=cache[ct], ecart=abs(v - cache[ct])); json.dump(compte, open(L.COMPTE, 'w'))
        print(f"TEMOIN du chemin : la porte d'aujourd'hui renotee {v:.6f}, en cache {cache[ct]:.6f}, ecart {abs(v - cache[ct]):.2e} -> {'PASS' if abs(v - cache[ct]) < 1e-6 else 'FAIL'}   (passes : {compte['passes']})", flush=True)
    for c in a_noter:
        blocs = [int(x) for x in c.split(',')]; ctx_ = contexte(blocs); x = torch.tensor([ctx_ + suite.tolist()])
        with torch.no_grad(): lg = mdl(input_ids=x).logits[0]
        lp = torch.log_softmax(lg[len(ctx_) + note - 1].double(), -1); cache[c] = float(-lp[torch.arange(len(note)), torch.tensor(suite[note])].mean() / np.log(2))
        compte['passes'] += 1; compte['cles'].append(c); json.dump(cache, open(L.CACHE, 'w')); json.dump(compte, open(L.COMPTE, 'w'))
        print(f"  note {c} -> {cache[c]:.4f}   (passes : {compte['passes']})", flush=True)
h = np.array(J['res']['hasard']); res = {}
for nom, S in sel.items():
    b = cache[L.cle(S)]; res[nom] = dict(blocs=sorted(S), bits=b, tirages_qui_font_mieux=float((h < b).mean()), garde_0_et_1=bool(0 in S and 1 in S))
    print(f"{nom[:70]:70s} | {sorted(S)} | {b:.3f} | {100 * (h < b).mean():3.0f} % | blocs 0 et 1 : {'oui' if (0 in S and 1 in S) else ('0 seul' if 0 in S else ('1 seul' if 1 in S else 'non'))}")
prev = json.load(open(L.ICI + '/etalon_resultats.json')) if os.path.exists(L.ICI + '/etalon_resultats.json') else {}
prev.update(res); json.dump(prev, open(L.ICI + '/etalon_resultats.json', 'w'), indent=1, ensure_ascii=False)
print(f"reperes : rien {J['res']['rien']:.3f} | hasard {h.mean():.3f} +- {h.std():.3f} | porte d'aujourd'hui {J['res']['porte']:.3f} | tout {J['res']['tout']:.3f} ; passes de modele faites au total : {compte['passes']} / {BUDGET}")
