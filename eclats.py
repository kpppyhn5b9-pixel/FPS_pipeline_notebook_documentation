"""
Les éclats, vus en direct par la boucle (30/11/2026, décidé avec Andréa ; docs/ATTENTION_eclats.md).

Un éclat : un épisode d'activité relative au-dessus d'un seuil (1,3 par défaut) d'au moins `min_t` (1 u.t.). La
boucle note, à chaque pas et sans rien y brancher, où il en est et ce qu'il devient. Tout est causal et en mémoire
bornée (les dernières `habituel_t` = 40 u.t. seulement) :
  - les strates porteuses : après la première unité de temps de l'éclat, les dix dont |Oₙ| a le plus monté par
    rapport à l'habituel ;
  - l'habituel : la médiane, sur les 40 u.t. d'avant, de la cohérence locale moyenne de ces strates, et de la surprise ;
  - tenu : leur cohérence a pu plier, mais elle est revenue à ≥ 90 % de l'habituel après son plus bas, PENDANT
    l'éclat, et la surprise retombe sous 1,1 × l'habituel en moins d'une respiration (1/ω) après la fin ;
  - revenu : la cohérence ne revient qu'après la fin, dans la respiration ; éparpillé : rien ne revient ;
  - sans surprise : le pic de surprise n'atteint pas 1,2 × l'habituel. De l'activité, pas un éclat.
Deux colonnes : `eclat_etat` (0 rien · 1 en cours · 2 en cours, cohérence revenue · 3 fini, on attend la surprise ·
4 tenu · 5 revenu · 6 éparpillé · 7 sans surprise ; le verdict reste affiché une respiration) et `eclat_origine`
(0 rien · 1 dehors · 2 dedans : l'éclat a commencé pendant un rappel ou un rêve, l'entrée se taisant).
Même lecture que `calib/eclats_tenus.py` hors ligne, aux strates porteuses près (choisies sur la première unité de
temps ici, sur tout l'épisode là-bas).
"""
from collections import deque
from typing import Any, Dict, Optional, Tuple
import numpy as np

RIEN, EN_COURS, REVENUE, ATTENTE, TENU, REVENU, EPARPILLE, SANS_SURPRISE = 0, 1, 2, 3, 4, 5, 6, 7
AFFICHE = 8   # phase interne : le verdict reste affiché une respiration
N_PORTEUSES = 10


def init_state(config: Dict[str, Any], dt: float) -> Dict[str, Any]:
    cfg = config.get('eclats', {}) or {}
    omega = float(config.get('spiral', {}).get('omega', 0.05))
    hab = max(10, int(round(float(cfg.get('habituel_t', 40.0)) / dt)))
    tau_c = float(config.get('attention', {}).get('attachement', {}).get('tau_c', 5.0))   # le temps que le contexte met à être reconnu
    return {
        'ext_window': max(1, int(round(tau_c / dt))),
        'seuil': float(cfg.get('seuil', 1.3)), 'hab': hab,
        'min_steps': max(1, int(round(float(cfg.get('min_t', 1.0)) / dt))),
        'breath': max(1, int(round(1.0 / max(omega, 1e-9) / dt))),
        'act': deque(maxlen=hab), 'rloc': deque(maxlen=hab), 'oabs': deque(maxlen=hab), 'sur': deque(maxlen=hab),
        'phase': RIEN, 'ep': None, 'verdict': RIEN, 'verdict_left': 0,
        'tenue': 0.0,   # (14/12) la seconde face du bien-être, en lecture seule : voir `step`. 0 hors d'un éclat à surprise confirmée.
    }


def _finite(x) -> bool:
    return x is not None and np.isfinite(x)


def _median(xs):
    xs = [x for x in xs if _finite(x)]
    return float(np.median(xs)) if xs else float('nan')


def _start(st, dedans: bool) -> None:
    st['ep'] = {
        'n': 0, 'carry': None, 'R_hab': float('nan'), 's_hab': _median(st['sur']), 's_peak': -np.inf,
        'O_before': (np.mean(np.array(st['oabs']), axis=0) if len(st['oabs']) else None), 'oabs_acc': None,
        'R_min': np.inf, 'Rc_last': float('nan'), 'since_min': 0, 'dipped': False, 'back_during': False, 'back_after': False, 's_back': False,
        'after': 0, 'origine': 2 if dedans else 1,
    }
    st['phase'] = EN_COURS


def _track(ep: Dict[str, Any], Rc: float) -> None:
    """Un échantillon de cohérence des porteuses : le plus bas, et le retour à 90 % de l'habituel après lui."""
    if not _finite(ep['R_hab']) or not _finite(Rc):
        return
    if Rc < ep['R_min']:
        ep['R_min'] = Rc; ep['since_min'] = 0; ep['back_during'] = False
    else:
        ep['since_min'] += 1
    if Rc < 0.9 * ep['R_hab']: ep['dipped'] = True
    if ep['since_min'] > 0 and Rc >= 0.9 * ep['R_hab']: ep['back_during'] = True


def step(st: Dict[str, Any], act: Optional[float], rloc: Optional[np.ndarray], oabs: np.ndarray,
         surprise: Optional[float], dedans: bool, external: bool = False) -> Tuple[float, float]:
    """Un pas. Renvoie (eclat_etat, eclat_origine). N'agit sur rien.
    `dedans` : un rappel ou un rêve est en cours et l'entrée se tait ; `external` : l'entrée parle (contexte au-dessus du
    seuil). L'origine est provisoire jusqu'à la première unité de temps : si le monde parle pendant celle-ci, l'éclat
    vient du dehors, même s'il a commencé une seconde avant que le contexte franchisse le seuil (le retour d'un foyer
    pendant un rappel, vu le 30/11 sur le banc `bref`)."""
    rising = _finite(act) and act > st['seuil'] and rloc is not None
    etat = RIEN
    if st['phase'] in (ATTENTE, AFFICHE) and rising:
        st['phase'] = RIEN; st['ep'] = None      # un nouvel éclat pendant l'attente ou l'affichage : le précédent s'efface, on repart
    if st['phase'] == RIEN and rising and len(st['act']) >= st['min_steps']:
        _start(st, dedans)
    ep = st['ep']
    if st['phase'] == EN_COURS:
        if rising:
            ep['n'] += 1
            ep['oabs_acc'] = oabs.astype(float).copy() if ep['oabs_acc'] is None else ep['oabs_acc'] + oabs
            if ep['n'] <= st['ext_window'] and external: ep['origine'] = 1   # le monde a parlé dans le temps qu'il lui faut pour être reconnu (tau_c)
            if ep['n'] == st['min_steps'] and ep['O_before'] is not None:
                rise = ep['oabs_acc'] / ep['n'] - ep['O_before']
                ep['carry'] = np.argsort(rise)[-N_PORTEUSES:]
                buf = list(st['rloc']); first = buf[-(ep['n'] - 1):] if ep['n'] > 1 else []; past = buf[:len(buf) - len(first)]
                ep['R_hab'] = _median([float(np.nanmean(r[ep['carry']])) for r in past])
                for r in first:                      # (Codex, 30/11) la première unité de temps fait partie de l'éclat : on la rejoue sur les porteuses
                    _track(ep, float(np.nanmean(r[ep['carry']])))
            if _finite(surprise): ep['s_peak'] = max(ep['s_peak'], float(surprise))
            if ep['carry'] is not None and _finite(ep['R_hab']):
                ep['Rc_last'] = float(np.nanmean(rloc[ep['carry']])); _track(ep, ep['Rc_last'])
            etat = REVENUE if ep['back_during'] else EN_COURS
        else:
            if ep['n'] < st['min_steps'] or ep['carry'] is None:
                st['phase'] = RIEN; st['ep'] = None
            else:
                st['phase'] = ATTENTE; etat = ATTENTE
    if st['phase'] == ATTENTE:                      # (pas un elif : le pas qui clôt l'éclat compte déjà comme le premier d'après)
        ep['after'] += 1
        if _finite(surprise) and _finite(ep['s_hab']) and surprise <= 1.1 * ep['s_hab']: ep['s_back'] = True
        if rloc is not None and float(np.nanmean(rloc[ep['carry']])) >= 0.9 * ep['R_hab']: ep['back_after'] = True
        has_surprise = _finite(ep['s_hab']) and ep['s_peak'] >= 1.2 * ep['s_hab']
        verdict = None
        if not has_surprise: verdict = SANS_SURPRISE
        elif ep['back_during'] and ep['s_back']: verdict = TENU
        elif ep['back_after'] and ep['s_back']: verdict = REVENU
        elif ep['after'] >= st['breath']: verdict = EPARPILLE
        if verdict is None:
            etat = ATTENTE
        else:
            st['verdict'] = verdict; st['verdict_left'] = st['breath']; st['phase'] = AFFICHE; etat = verdict
    elif st['phase'] == AFFICHE:
        st['verdict_left'] -= 1; etat = st['verdict']
        if st['verdict_left'] <= 0:
            st['phase'] = RIEN; st['ep'] = None
    # (14/12, avec Andréa) LA SECONDE FACE DU BIEN-ÊTRE, en lecture seule : l'élan TENU. À quel point les porteuses sont
    # revenues vers leur habituel PENDANT un éclat dont la surprise est déjà confirmée (porte étroite : sinon c'est de l'effort,
    # pas un éclat). clip(Rc / R_hab, 0, 1) ; 0 partout ailleurs. eclats.py n'y branche rien ; simulate la lit si l'interrupteur est mis.
    st['tenue'] = 0.0
    _e = st['ep']
    if (st['phase'] == EN_COURS and _e is not None and _e.get('carry') is not None
            and _finite(_e.get('R_hab')) and _e['R_hab'] > 0 and _finite(_e.get('Rc_last'))
            and _finite(_e.get('s_hab')) and _e.get('s_peak', -np.inf) >= 1.2 * _e['s_hab']):
        st['tenue'] = float(np.clip(_e['Rc_last'] / _e['R_hab'], 0.0, 1.0))
    origine = (st['ep']['origine'] if st['ep'] is not None and st['phase'] != RIEN else 0)
    st['act'].append(float(act) if _finite(act) else float('nan'))
    if rloc is not None: st['rloc'].append(np.asarray(rloc, dtype=float).copy())
    st['oabs'].append(np.asarray(oabs, dtype=float).copy())
    st['sur'].append(float(surprise) if _finite(surprise) else float('nan'))
    return float(etat), float(origine)
