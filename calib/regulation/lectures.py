"""Lectures de l'amplitude presente : laquelle donne une surprise d'enveloppe propre pour les voix rapides ?
Chaine du pipeline (update_self_memory) : a = A/mean(A) -> present p -> courte A_s (tau_s) -> longue A_l (tau_l) ; x = A_l/p - 1."""
import numpy as np
def chaine(A, F, t, dt, lecture, birth=20.0, tau_s=2.0, tau_l=40.0):
    n, N = A.shape; X = np.full((n, N), np.nan); born = False; buf = []
    for i in range(n):
        if t[i] < birth: continue
        a = A[i] / max(A[i].mean(), 1e-12)
        if not born: p = a.copy(); As = a.copy(); Al = a.copy(); born = True
        kind = lecture[0]
        if kind == 'periode':                     # actuel : une periode propre
            k = np.clip(dt * np.abs(F[i]), 0, 1); p = p + k * (a - p)
        elif kind == 'plancher':                  # une periode propre, mais jamais moins de tau_min
            k = np.minimum(np.clip(dt * np.abs(F[i]), 0, 1), dt / lecture[1]); p = p + k * (a - p)
        elif kind == 'fixe':                      # duree fixe pour toutes les voix
            p = p + (dt / lecture[1]) * (a - p)
        elif kind == 'mediane':                   # mediane glissante sur une duree fixe
            buf.append(a); w = int(round(lecture[1] / dt)); buf = buf[-w:]; p = np.median(np.array(buf), axis=0)
        As = As + (dt / tau_s) * (p - As); Al = Al + (dt / tau_l) * (As - Al)
        X[i] = (Al / np.maximum(As, 1e-9) - 1) if kind == 'courte' else (Al / np.maximum(p, 1e-9) - 1)
        if kind == 'courte':
            k = np.clip(dt * np.abs(F[i]), 0, 1); p = p + k * (a - p)
    return X
LECTURES = [('actuel : une periode propre', ('periode',)), ('plancher 0.5 u.t.', ('plancher', 0.5)), ('plancher 1 u.t.', ('plancher', 1.0)),
            ('plancher 2 u.t.', ('plancher', 2.0)), ('duree fixe 1 u.t.', ('fixe', 1.0)), ('mediane sur 1 u.t.', ('mediane', 1.0)),
            ('memoire courte (-uA, tau 2)', ('courte',))]
