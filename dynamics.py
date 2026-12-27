"""
dynamics.py - Calculs des termes FPS
Version exhaustive conforme à la feuille de route FPS V1.3
---------------------------------------------------------------
NOTE FPS – Plasticité méthodologique :
La définition actuelle de [Sᵢ(t)]/[Eₙ(t)]/[Oₙ(t)] (ainsi que de
φₙ(t), θ(t), η(t), μₙ(t) et les latences) est une hypothèse de phase 1,
appelée à être falsifiée/raffinée selon la feuille de route FPS.
---------------------------------------------------------------

Ce module implémente TOUS les calculs dynamiques du système FPS :
- Input contextuel avec modes multiples
- Calculs adaptatifs (amplitude, fréquence, phase)
- Signaux inter-strates et feedback
- Régulation spiralée
- Métriques globales

(c) 2025 Gepetto & Andréa Gadal & Claude 🌀
"""

import numpy as np
from scipy import signal
from typing import Dict, List, Union, Optional, Any, Tuple
from collections import defaultdict
import regulation
from regulation import compute_G
import metrics
import warnings
import time
import sys
import os


# ============== FONCTIONS D'INPUT CONTEXTUEL ==============

def compute_In(t: float, perturbation_config: Dict[str, Any], N: Optional[int] = None) -> Union[float, np.ndarray]:
    """
    Calcule l'input contextuel pour toutes les strates.
    
    Args:
        t: temps actuel
        perturbation_config: configuration de perturbation depuis config.json
        N: nombre de strates (optionnel, pour retourner un array)
    
    Returns:
        float ou np.ndarray: valeur(s) d'input contextuel
    
    Modes supportés:
        - "constant": valeur fixe
        - "choc": impulsion à t0
        - "rampe": augmentation linéaire
        - "sinus": oscillation périodique
        - "uniform": U[0,1] aléatoire
        - "none": pas de perturbation (0.0)
    """
    mode = perturbation_config.get('type', 'none')
    amplitude = perturbation_config.get('amplitude', 1.0)
    t0 = perturbation_config.get('t0', 0.0)
    
    # Calcul de la valeur de base selon le mode
    if mode == "constant":
        value = amplitude
    
    elif mode == "choc":
        # Impulsion brève à t0
        dt = perturbation_config.get('dt', 0.05)  # durée du pic
        if abs(t - t0) < dt:
            value = amplitude
        else:
            value = 0.0
    
    elif mode == "rampe":
        # Augmentation linéaire de 0 à amplitude
        duration = perturbation_config.get('duration', 10.0)
        if t < t0:
            value = 0.0
        elif t < t0 + duration:
            value = amplitude * (t - t0) / duration
        else:
            value = amplitude
    
    elif mode == "sinus":
        # Oscillation périodique
        freq = perturbation_config.get('freq', 0.1)
        if t >= t0:
            value = amplitude * np.sin(2 * np.pi * freq * (t - t0))
        else:
            value = 0.0
    
    elif mode == "uniform":
        # Bruit uniforme U[0,1] * amplitude — RNG PRIVÉ déterministe par t
        # (fix 14/07/2026 : l'ancien tirage sur le flux global dépendait de
        # l'ordre d'appel, donc irreproductible par construction).
        _seed = int(perturbation_config.get('seed', 0) + t * 1000) % 2**32
        value = amplitude * np.random.RandomState(_seed).uniform(0, 1)
    
    else:  # "none" ou mode inconnu
        value = 0.0
    
    # Retourner un array si N est spécifié
    if N is not None:
        return np.full(N, value)
    return value


# ============== FONCTIONS D'ADAPTATION ==============

def compute_sigma(x: Union[float, np.ndarray], k: float, x0: float) -> Union[float, np.ndarray]:
    """
    Fonction sigmoïde d'adaptation douce.
    
    σ(x) = 1 / (1 + exp(-k(x - x0)))
    
    Args:
        x: valeur(s) d'entrée
        k: sensibilité (pente)
        x0: seuil de basculement
    
    Returns:
        Valeur(s) sigmoïde entre 0 et 1
    """
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


def compute_An(t: float, state: List[Dict], In_t: np.ndarray, F_n_t_An: np.ndarray, config: Dict) -> np.ndarray:
    """
    Calcule l'amplitude adaptative pour chaque strate selon FPS Paper.
    
    Aₙ(t) = A₀ · σ(Iₙ(t)) · envₙ(x,t)  [si mode dynamique]
    Aₙ(t) = A₀ · σ(Iₙ(t))              [si mode statique]
    
    où x = Eₙ(t) - Oₙ(t-dt) pour l'enveloppe
    
    Args:
        t: temps actuel
        state: état complet des strates
        In_t: input contextuel pour chaque strate
        config: configuration complète
    
    Returns:
        np.ndarray: amplitudes adaptatives
    """
    N = len(state)
    An_t = np.zeros(N)
    
    # Validation des entrées
    if isinstance(In_t, (int, float)):
        In_t = np.full(N, In_t)  # Convertir scalar en array
    elif len(In_t) != N:
        print(f"⚠️ Taille In_t ({len(In_t)}) != N ({N}), ajustement automatique")
        In_t = np.resize(In_t, N)
    
    # Vérifier le mode enveloppe dynamique
    enveloppe_config = config.get('enveloppe', {})
    env_mode = enveloppe_config.get('env_mode', 'static')
    T = config.get('system', {}).get('T', 100)
    
    # Pour le mode dynamique, on a besoin de En et On
    if env_mode == "dynamic":
        # Calculer En et On pour l'enveloppe
        history = config.get('history', [])
        # RÉORDONNANCEMENT (15/07/2026) : consommer le Eₙ OFFICIEL du pas
        # (calculé en tête avec φ_reg et le buffer d'effort) s'il est fourni ;
        # sinon, repli sur l'ancien calcul interne (rétro-compatibilité).
        En_t = config.get('En_ext') if config.get('En_ext') is not None else compute_En(t, state, history, config)
        
        # Pour On, on a besoin des valeurs actuelles (problème de circularité)
        # Solution : utiliser les valeurs de l'itération précédente
        if len(history) > 0 and 'O' in history[-1]:
            On_t_prev = history[-1]['O']
        else:
            On_t_prev = np.zeros(N)
    
    for n in range(N):
        A0 = state[n]['A0']
        k = state[n]['k']
        x0 = state[n]['x0']
        
        # Amplitude de base via sigmoïde
        base_amplitude = A0 * compute_sigma(In_t[n], k, x0)
        
        if env_mode == "dynamic":
            # Application enveloppe dynamique selon FPS Paper
            try:
                import regulation
                # Paramètres d'enveloppe dynamique
                sigma_n_t = regulation.compute_sigma_n(
                    t, env_mode, T,
                    enveloppe_config.get('sigma_n_static', 0.1),
                    enveloppe_config.get('sigma_n_dynamic')
                )
                # σₙ RELATIF (15/07/2026) : si simulate a calculé la tolérance
                # relative du pas (k·IQR des erreurs propres), elle prime.
                if config.get('sigma_n_override') is not None:
                    sigma_n_t = config['sigma_n_override']
                mu_n_t = regulation.compute_mu_n(
                    t, env_mode,
                    enveloppe_config.get('mu_n', 0.0),
                    enveloppe_config.get('mu_n_dynamic')
                )
                
                # Utiliser l'erreur Eₙ - Oₙ selon FPS Paper
                error_n = En_t[n] - On_t_prev[n] if n < len(On_t_prev) else 0.0
                env_type = enveloppe_config.get('env_type', 'gaussienne')
                
                # Calculer l'enveloppe avec l'erreur
                env_factor = regulation.compute_env_n(error_n, t, env_mode, 
                                                     sigma_n_t, mu_n_t, T, env_type)
                
                # Amplitude finale avec enveloppe SANS G(error)
                # An = A0 * σ(In) * env(error)
                # G(error) sera appliqué dans S(t) en mode extended
                F_n_clamped = np.clip(F_n_t_An[n], -0.5, 0.5)
                An_t[n] = base_amplitude * env_factor
                An_t[n] = An_t[n] * (1 + F_n_clamped)
                An_t[n] = max(An_t[n], 1e-6)

                
            except Exception as e:
                print(f"⚠️ Erreur enveloppe dynamique strate {n} à t={t}: {e}")
                An_t[n] = base_amplitude  # Fallback sur mode statique
        else:
            # Mode statique classique
            An_t[n] = base_amplitude

    return An_t


# ============== CALCUL DU SIGNAL INTER-STRATES ==============

def compute_S_i(t: float, n: int, history: List[Dict], state: List[Dict]) -> float:
    """
    Calcule le signal provenant des autres strates selon FPS Paper.
    
    S_i(t) = Σ(j≠n) Oj(t) * w_ji
    où w_ji sont les poids de connexion de la strate j vers la strate i.
    
    Args:
        t: temps actuel
        n: indice de la strate courante
        history: historique complet du système
        state: état actuel des strates (pour accéder aux poids)
    
    Returns:
        float: signal pondéré des autres strates
    """
    if t == 0 or len(history) == 0:
        return 0.0
    
    # Récupérer le dernier état avec les sorties observées
    last_state = history[-1]
    On_prev = last_state.get('O', None)
    
    if On_prev is None or not isinstance(On_prev, np.ndarray):
        return 0.0
    
    # Récupérer les poids de la strate n
    if n < len(state) and 'w' in state[n]:
        w_n = state[n]['w']
    else:
        return 0.0
    
    N = len(On_prev)
    S_i = 0.0
    
    # Calculer la somme pondérée selon FPS Paper
    for j in range(N):
        if j != n and j < len(w_n):  # Exclure la strate courante
            # w_n[j] est le poids de j vers n
            S_i += On_prev[j] * w_n[j]
    
    return S_i


# ============== MODULATION DE FRÉQUENCE ==============

def compute_delta_fn(t: float, alpha_n: float, S_i: float) -> float:
    """
    Calcule la modulation de fréquence selon FPS Paper.
    
    Δfₙ(t) = αₙ · S_i(t)
    
    où S_i(t) = Σ(j≠n) w_nj · Oj(t) est déjà calculé
    
    Args:
        t: temps actuel
        alpha_n: souplesse d'adaptation de la strate
        S_i: signal agrégé des autres strates
    
    Returns:
        float: modulation de fréquence
    """
    return alpha_n * S_i


def compute_fn(t: float, state: List[Dict], An_t: np.ndarray, F_n_t_fn: np.ndarray, config: Dict) -> np.ndarray:
    """
    Calcule la fréquence modulée pour chaque strate selon FPS Paper.
    
    fₙ(t) = f₀ₙ + Δfₙ(t) · βₙ(t)  [si mode dynamique]
    fₙ(t) = f₀ₙ + Δfₙ(t)          [si mode statique]
    
    Avec contrainte spiralée : fₙ₊₁(t) ≈ r(t) · fₙ(t)
    
    Args:
        t: temps actuel
        state: état des strates
        An_t: amplitudes actuelles
        config: configuration
    
    Returns:
        np.ndarray: fréquences modulées
    """
    N = len(state)
    fn_t = np.zeros(N)
    history = config.get('history', [])
    
    # Vérifier le mode plasticité dynamique
    dynamic_params = config.get('dynamic_parameters', {})
    dynamic_beta = dynamic_params.get('dynamic_beta', False)
    T = config.get('system', {}).get('T', 100)
    
    # Calculer le ratio spiralé r(t) selon FPS_Paper
    if dynamic_params.get('dynamic_phi', False):
        spiral_config = config.get('spiral', {})
        phi = spiral_config.get('phi', 1.618)
        epsilon = spiral_config.get('epsilon', 0.05)
        omega = spiral_config.get('omega', 0.1)
        theta = spiral_config.get('theta', 0.0)
        r_t = compute_r(t, phi, epsilon, omega, theta)
    else:
        r_t = None
    
    # Calculer d'abord toutes les modulations de base
    delta_fn_array = np.zeros(N)
    for n in range(N):
        f0n = state[n]['f0']
        alpha_n = state[n]['alpha']
        beta_n = state[n]['beta']
        
        # Calcul du signal des autres strates
        S_i = compute_S_i(t, n, history, state)
        
        # Modulation de fréquence de base
        delta_fn = compute_delta_fn(t, alpha_n, S_i)
        delta_fn_array[n] = delta_fn
        
        if dynamic_beta:
            # Plasticité βₙ(t) adaptative
            try:
                # Facteur de plasticité basé sur l'amplitude et le temps
                A_factor = An_t[n] / state[n]['A0'] if state[n]['A0'] > 0 else 1.0
                t_factor = 1.0 + 0.5 * np.sin(2 * np.pi * t / T)  # Oscillation temporelle
                
                # Moduler βₙ selon le contexte
                # (effort_factor supprimé : causait des chutes à 0 non désirées)
                beta_n_t = beta_n * A_factor * t_factor
                
                # Fréquence de base avec plasticité dynamique

                fn_t[n] = f0n + delta_fn * beta_n_t
                
            except Exception as e:
                print(f"⚠️ Erreur plasticité dynamique strate {n} à t={t}: {e}")
                fn_t[n] = f0n + delta_fn * beta_n # Fallback sur mode statique
        else:
            # Mode statique classique
            fn_t[n] = f0n + delta_fn * beta_n
    
    # Appliquer la contrainte spiralée si r(t) est défini
    if r_t is not None and N > 1:
        # Ajustement progressif pour respecter fₙ₊₁ ≈ r(t) · fₙ
        # On utilise une approche de relaxation pour éviter les changements brusques
        relaxation_factor = 0.5  # Facteur d'ajustement doux
        
        for n in range(N - 1):
            if fn_t[n] > 0:
                # Ajustement vers le ratio cible fₙ₊₁ ≈ r(t)·fₙ
                target_fn = r_t * fn_t[n]
                fn_t[n + 1] = fn_t[n + 1] * (1 - relaxation_factor) + target_fn * relaxation_factor
    for n in range(N):
        if F_n_t_fn is not None and n < len(F_n_t_fn):
            # Limiter F_n pour éviter instabilité
            F_n_clamped = np.clip(F_n_t_fn[n], -0.5, 0.5)
            fn_t[n] *= (1 + F_n_clamped)
            fn_t[n] = max(fn_t[n], 1e-6)
    
    return fn_t


# ============== PHASE ==============

def compute_phi_n(t: float, state: List[Dict], config: Dict) -> np.ndarray:
    """
    Calcule la phase pour chaque strate.
    
    Args:
        t: temps actuel
        state: état des strates
        config: configuration
    
    Returns:
        np.ndarray: phases
    
    Modes:
        - "static": φₙ constant (depuis config)
        - "dynamic": évolution à définir après phase 1
    """
    N = len(state)
    phi_n_t = np.zeros(N)
    
    # Récupération du mode depuis config
    dynamic_params = config.get('dynamic_parameters', {})
    dynamic_phi = dynamic_params.get('dynamic_phi', False)
    
    if dynamic_phi:
        # Mode dynamique avec SIGNATURES INDIVIDUELLES selon Andréa
        phi_golden = config.get('spiral', {}).get('phi', 1.618)
        epsilon = config.get('spiral', {}).get('epsilon', 0.05)
        omega = config.get('spiral', {}).get('omega', 0.1)
        theta = config.get('spiral', {}).get('theta', 0.0)
        
        # Calculer le ratio spiralé r(t) selon FPS_Paper
        r_t = compute_r(t, phi_golden, epsilon, omega, theta)
        
        # Mode signatures : chaque strate a sa "voix propre"
        signature_mode = config.get('spiral', {}).get('signature_mode', 'individual')
        
        for n in range(N):
            # EMPREINTE UNIQUE de la strate (signature invariante)
            phi_signature = state[n].get('phi', 0.0)  # Son "ADN phasique"
            
            if signature_mode == 'individual':
                # NOUVEAU : Chaque strate danse autour de SA signature propre
                # ω personnalisée basée sur sa position dans le pentagone
                omega_n = omega * (1.0 + 0.2 * np.sin(n * 2 * np.pi / N))  # Fréquence propre
                # Modulation spiralée AUTOUR de sa signature
                personal_spiral = epsilon * np.sin(2 * np.pi * omega_n * t + phi_signature)
                # Interaction douce avec le ratio global r(t)
                global_influence = 0.3 * (r_t - phi_golden) * np.cos(phi_signature)
                # Interaction inter-strates basée sur affinités phasiques
                inter_strata_influence = 0.0
                for j in range(N):
                    if j != n:
                        w_nj = state[n].get('w', [0.0]*N)[j] if len(state[n].get('w', [])) > j else 0.0
                        phi_j_signature = state[j].get('phi', 0.0)
                        # Affinité basée sur proximité des signatures
                        signature_affinity = np.cos(phi_signature - phi_j_signature)
                        inter_strata_influence += 0.05 * w_nj * signature_affinity * np.sin(2 * np.pi * omega * t)
                # Phase finale : SIGNATURE + danse personnelle + influences
                phi_n_t[n] = phi_signature + personal_spiral + global_influence + inter_strata_influence
            else:
                # Mode original (fallback)
                spiral_phase_increment = r_t * epsilon * np.sin(2 * np.pi * omega * t + n * 2 * np.pi / N)
                inter_strata_influence = 0.0
                for j in range(N):
                    if j != n:
                        w_nj = state[n].get('w', [0.0]*N)[j] if len(state[n].get('w', [])) > j else 0.0
                        phase_diff = state[j].get('phi', 0.0) - phi_signature
                        inter_strata_influence += 0.1 * w_nj * np.sin(phase_diff)
                phi_n_t[n] = phi_signature + spiral_phase_increment + inter_strata_influence
    else:
        # Mode statique
        for n in range(N):
            phi_n_t[n] = state[n].get('phi', 0.0)
    
    return phi_n_t


# ============== LATENCE EXPRESSIVE ==============

def compute_gamma(t: float, mode: str = "static", T: Optional[float] = None, 
                  k: Optional[float] = None, t0: Optional[float] = None) -> float:
    """
    Calcule la latence expressive globale.
    
    Args:
        t: temps actuel
        mode: "static", "dynamic", "sigmoid_up", "sigmoid_down", "sigmoid_adaptive", "sigmoid_oscillating", "sinusoidal"
        T: durée totale (pour modes non statiques)
        k: paramètre de pente (optionnel, défaut selon mode) ou fréquence pour sinusoidal
        t0: temps de transition (optionnel, défaut = T/2) ou phase initiale pour sinusoidal
    
    Returns:
        float: latence entre 0 et 1
    
    Formes:
        - static: γ(t) = 1.0
        - dynamic: γ(t) = 1/(1 + exp(-k(t - t0)))
        - sigmoid_up: activation progressive
        - sigmoid_down: désactivation progressive
        - sigmoid_adaptive: varie entre 0.3 et 1.0
        - sigmoid_oscillating: sigmoïde + oscillation sinusoïdale mise à l'échelle
        - sinusoidal: oscillation sinusoïdale pure entre 0.1 et 0.9
    """
    if mode == "static":
        return 1.0
    elif mode == "dynamic" and T is not None:
        # Sigmoïde centrée à t0 (par défaut T/2)
        k_val = k if k is not None else 2.0
        t0_val = t0 if t0 is not None else T / 2
        return 1.0 / (1.0 + np.exp(-k_val * (t - t0_val)))
    elif mode == "sigmoid_up" and T is not None:
        # Activation progressive
        k_val = k if k is not None else 4.0 / T
        t0_val = t0 if t0 is not None else T / 2
        return 1.0 / (1.0 + np.exp(-k_val * (t - t0_val)))
    elif mode == "sigmoid_down" and T is not None:
        # Désactivation progressive
        k_val = k if k is not None else 4.0 / T
        t0_val = t0 if t0 is not None else T / 2
        return 1.0 / (1.0 + np.exp(k_val * (t - t0_val)))
    elif mode == "sigmoid_adaptive" and T is not None:
        # Varie entre 0.3 et 1.0
        k_val = k if k is not None else 4.0 / T
        t0_val = t0 if t0 is not None else T / 2
        return 0.3 + 0.7 / (1.0 + np.exp(-k_val * (t - t0_val)))
    elif mode == "sigmoid_oscillating" and T is not None:
        # Sigmoïde avec oscillation sinusoïdale
        k_val = k if k is not None else 4.0 / T
        t0_val = t0 if t0 is not None else T / 2
        
        # Calcul de la sigmoïde de base (entre 0 et 1)
        base_sigmoid = 1.0 / (1.0 + np.exp(-k_val * (t - t0_val)))
        
        # Oscillation avec fréquence adaptée
        oscillation_freq = 2.0  # Nombre d'oscillations sur la durée T
        oscillation_phase = 2 * np.pi * oscillation_freq / T * t
        
        # Mise à l'échelle pour préserver les oscillations complètes
        # La sigmoïde varie de 0 à 1, on la transforme pour varier de 0.1 à 0.9
        # puis on ajoute une oscillation de ±0.1 autour
        sigmoid_scaled = 0.1 + 0.8 * base_sigmoid
        oscillation_amplitude = 0.1
        
        # Résultat final : sigmoïde mise à l'échelle + oscillation
        # Cela garantit que γ reste dans [0.0, 1.0] sans saturation
        gamma = sigmoid_scaled + oscillation_amplitude * np.sin(oscillation_phase)
        
        # Assurer que gamma reste dans les bornes [0.1, 1.0] par sécurité
        # mais sans écrêtage brutal
        return max(0.1, min(1.0, gamma))
    elif mode == "sinusoidal" and T is not None:
        # Oscillation sinusoïdale pure sans transition sigmoïde
        # k représente le nombre d'oscillations sur la durée T (défaut: 2)
        # t0 représente la phase initiale en radians (défaut: 0)
        freq = k if k is not None else 2.0  # Nombre d'oscillations sur T
        phase_init = t0 if t0 is not None else 0.0  # Phase initiale
        
        # Oscillation entre 0.1 et 0.9 pour rester dans une plage utile
        # γ(t) = 0.5 + 0.4 * sin(2π * freq * t/T + phase_init)
        oscillation = np.sin(2 * np.pi * freq * t / T + phase_init)
        gamma = 0.5 + 0.4 * oscillation
        
        # Assurer que gamma reste dans [0.1, 0.9]
        return max(0.1, min(0.9, gamma))
    else:
        return 1.0


def compute_gamma_n(t: float, state: List[Dict], config: Dict, gamma_global: Optional[float] = None,
                    En_array: Optional[np.ndarray] = None, On_array: Optional[np.ndarray] = None,
                    An_array: Optional[np.ndarray] = None, fn_array: Optional[np.ndarray] = None,
                    history: Optional[List[Dict]] = None) -> np.ndarray:
    """
    Calcule la latence expressive par strate.
    
    NOUVELLE VERSION : Modulation locale basée sur l'état dynamique de chaque strate.
    gamma_n = gamma_global * f(erreur_n, amplitude_n, fréquence_n)
    
    Args:
        t: temps actuel
        state: état des strates
        config: configuration
        gamma_global: gamma global pré-calculé (optionnel, pour modes adaptatifs)
        En_array: attentes par strate (optionnel)
        On_array: observations par strate (optionnel)
        An_array: amplitudes par strate (optionnel)
        fn_array: fréquences par strate (optionnel)
        history: historique de simulation pour récupérer les valeurs précédentes (optionnel)
    
    Returns:
        np.ndarray: latences par strate modulées localement
    """
    N = len(state)
    gamma_n_t = np.zeros(N)
    
    # Configuration de latence
    latence_config = config.get('latence', {})
    gamma_mode = latence_config.get('gamma_mode', 'static')
    T = config.get('system', {}).get('T', 100)
    
    # Si gamma_global n'est pas fourni, le calculer
    if gamma_global is None:
        gamma_dynamic = latence_config.get('gamma_dynamic', {})
        k = gamma_dynamic.get('k', None)
        t0 = gamma_dynamic.get('t0', None)
        gamma_global = compute_gamma(t, gamma_mode, T, k, t0)
    
    # Paramètres de modulation (peuvent être dans config)
    modulation_config = latence_config.get('modulation', {})
    k_error = modulation_config.get('k_error', 0.1)      # Poids de l'erreur
    k_amplitude = modulation_config.get('k_amplitude', 0.1)  # Poids de l'amplitude  
    k_frequency = modulation_config.get('k_frequency', 0.05) # Poids de la fréquence
    gamma_min = modulation_config.get('gamma_min', 0.5)  # Borne inf : gamma_global * 0.5
    gamma_max = modulation_config.get('gamma_max', 1.5)  # Borne sup : gamma_global * 1.5
    
    # Essayer de récupérer les données depuis l'historique si non fournies
    if history and len(history) > 0:
        last_step = history[-1]
        if En_array is None and 'E' in last_step:
            En_array = last_step['E'] if isinstance(last_step['E'], np.ndarray) else None
        if On_array is None and 'O' in last_step:
            On_array = last_step['O'] if isinstance(last_step['O'], np.ndarray) else None
        if An_array is None and 'An' in last_step:
            An_array = last_step['An'] if isinstance(last_step['An'], np.ndarray) else None
        if fn_array is None and 'fn' in last_step:
            fn_array = last_step['fn'] if isinstance(last_step['fn'], np.ndarray) else None
    
    # Mode legacy si pas de modulation ou données manquantes
    if not modulation_config.get('enabled', True) or any(x is None for x in [En_array, On_array, An_array, fn_array]):
        # Comportement legacy avec décalage temporel optionnel
        if latence_config.get('strata_delay', False) and gamma_global is None:
            for n in range(N):
                t_shifted = t - n * T / (2 * N)
                gamma_n_t[n] = compute_gamma(t_shifted, gamma_mode, T, 
                                           latence_config.get('gamma_dynamic', {}).get('k', None),
                                           latence_config.get('gamma_dynamic', {}).get('t0', None))
        else:
            gamma_n_t[:] = gamma_global
        return gamma_n_t
    
    # NOUVELLE MODULATION : gamma_n = gamma_global * facteur_modulation_n
    if modulation_config.get('verbose', False) and t < 1.0:  # Log seulement au début
        print(f"[MODULATION] t={t:.2f}: Modulation locale activée (k_err={k_error}, k_amp={k_amplitude}, k_freq={k_frequency})")
    
    for n in range(N):
        # 1. Erreur normalisée (positive = observation > attente)
        error_n = On_array[n] - En_array[n]
        # Normaliser par l'amplitude moyenne pour éviter explosion
        A_mean = np.mean(np.abs(An_array)) if np.mean(np.abs(An_array)) > 0 else 1.0
        error_norm = np.tanh(error_n / A_mean)  # Entre -1 et 1
        
        # 2. Amplitude normalisée (activité de la strate)
        amplitude_norm = An_array[n] / A_mean if A_mean > 0 else 1.0
        amplitude_factor = 1.0 + k_amplitude * (amplitude_norm - 1.0)
        
        # 3. Fréquence normalisée (rapidité du rythme local)
        f_mean = np.mean(fn_array) if np.mean(fn_array) > 0 else 1.0
        freq_norm = fn_array[n] / f_mean
        freq_factor = 1.0 + k_frequency * (freq_norm - 1.0)
        
        # 4. Facteur d'erreur : erreur positive → gamma plus court (réaction plus rapide)
        #                       erreur négative → gamma plus long (attente prudente)
        error_factor = 1.0 - k_error * error_norm
        
        # 5. Combiner les facteurs multiplicativement
        modulation_factor = error_factor * amplitude_factor * freq_factor
        
        # 6. Appliquer à gamma_global avec protection des bornes
        gamma_n_t[n] = gamma_global * modulation_factor
        
        # 7. Bornes adaptatives : rester dans [gamma_min*gamma_global, gamma_max*gamma_global]
        gamma_n_t[n] = np.clip(gamma_n_t[n], gamma_min * gamma_global, gamma_max * gamma_global)
        
        # 8. Bornes absolues de sécurité
        gamma_n_t[n] = np.clip(gamma_n_t[n], 0.1, 1.0)
    
    # Log de vérification de la modulation (seulement si verbose et au début)
    if modulation_config.get('verbose', False) and t < 1.0:
        gamma_range = np.ptp(gamma_n_t)  # peak-to-peak (max - min)
        if gamma_range > 0.01:
            print(f"[MODULATION] γ_n varie de {gamma_n_t.min():.3f} à {gamma_n_t.max():.3f} (écart={gamma_range:.3f})")
    
    return gamma_n_t


# ============== FONCTIONS ADAPTATIVES GAMMA-G ==============

def create_quantum_gamma(t: float, synergies: Dict) -> float:
    """
    Crée une superposition quantique des meilleures synergies.
    """
    if not synergies:
        return 0.5 + 0.4 * np.sin(0.05 * t)
    
    # Top 3 synergies
    top_synergies = sorted(synergies.items(), 
                          key=lambda x: x[1]['score'], 
                          reverse=True)[:3]
    
    gamma = 0
    total_weight = 0
    
    for i, ((g_val, _), info) in enumerate(top_synergies):
        # Poids quantique avec interférences
        weight = info['score'] ** 2
        phase = i * 2 * np.pi / 3 + 0.1 * t
        
        # Oscillation avec battements
        beat_freq = 0.01 * (i + 1)
        amplitude = 1 + 0.1 * np.sin(beat_freq * t) * np.cos(phase)
        
        gamma += weight * g_val * amplitude
        total_weight += weight
    
    return gamma / total_weight if total_weight > 0 else 0.5


def compute_gamma_adaptive_aware(t: float, state: List[Dict], history: List[Dict], 
                                config: Dict, discovery_journal: Dict = None) -> Tuple[float, str, Dict]:
    """
    Latence adaptative complète ET consciente de G(x).
    
    Combine :
    - Surveillance multi-critères (6 métriques)
    - Détection des patterns d'emergence
    - Conscience de l'archétype G actuel
    - Communication bidirectionnelle avec G(x)
    - Journal enrichi des découvertes couplées
    """
    
    # Initialiser le journal super-enrichi
    if discovery_journal is None:
        journal = {
            # Structure complète du journal
            'discovered_regimes': {},
            'transitions': [],
            'current_regime': 'exploration',
            'regime_start_time': 0,
            'total_discoveries': 0,
            'breakthrough_moments': [],
            'score_history': [],
            'gamma_peaks': [],
            'system_performance': [],  # AJOUT de system_performance
            'rest_phases': [],
            'optimal_gamma_patterns': {},
            # NOUVEAU : Conscience de G
            'coupled_states': {},           # (γ, G_arch) → performances
            'G_transition_impacts': [],     # Impacts des changements
            'gamma_G_synergies': {},        # Synergies découvertes
            'communication_signals': [],    # Signaux subtils γ↔G
            'exploration_log': []          # Log d'exploration
        }
    else:
        journal = discovery_journal.copy()
    
    # Phase initiale
    if len(history) < 50:
        # Exploration systématique de l'espace gamma
        exploration_step = int(t / config['system']['dt'])
    
        # Balayer toutes les valeurs de gamma progressivement
        gamma_space = np.linspace(0.1, 1.0, 10)
        gamma_index = exploration_step % len(gamma_space)
        base_gamma = gamma_space[gamma_index]
    
        # Petite variation aléatoire pour explorer autour
        gamma = base_gamma + 0.05 * np.random.randn()
        gamma = np.clip(gamma, 0.1, 1.0)
    
        # Enregistrer ce qu'on explore
        journal['exploration_log'].append({'t': t, 'gamma': gamma, 'phase': 'systematic'})

        # L'exploration n'est plus aveugle : dès que les scores deviennent
        # informatifs, on enregistre le couple (γ, G) réellement observé au pas
        # précédent et sa performance — même structure et même formule de
        # synergie que le chemin principal, pour que les combinaisons efficaces
        # du balayage soient repérables après la phase d'exploration.
        if len(history) >= 5:
            obs_G_arch = history[-1].get('G_arch_used', 'tanh')
            obs_gamma = history[-1].get('gamma', gamma)
            # LES SIX MÉTRIQUES DE RÉFÉRENCE, même barème que le switch, cible
            # S(t) courant (seule exception de cible du pipeline : γ écoute le
            # signal perçu), fenêtre de référence W_f.
            _dt = config['system'].get('dt', 0.1)
            _W = metrics.reference_window(config, _dt)
            obs_scores = metrics.compute_reference_scores(history[-_W:], _dt, signal='S')
            obs_perf = np.mean(list(obs_scores.values()))
            obs_key = (round(obs_gamma, 1), obs_G_arch)

            if obs_key not in journal['coupled_states']:
                journal['coupled_states'][obs_key] = {
                    'performances': [],
                    'first_seen': t,
                    'synergy_score': 0
                }
            journal['coupled_states'][obs_key]['performances'].append(obs_perf)

            if len(journal['coupled_states'][obs_key]['performances']) >= 5:
                perfs = journal['coupled_states'][obs_key]['performances'][-10:]
                mean_perf = np.mean(perfs)
                stability = 1 / (1 + np.std(perfs))
                growth = np.polyfit(range(len(perfs)), perfs, 1)[0] if len(perfs) > 1 else 0
                journal['coupled_states'][obs_key]['synergy_score'] = mean_perf * stability * (1 + growth)

        return gamma, 'exploration', journal
    
    # 1. OBSERVER L'ÉTAT ACTUEL DE G
    current_G_arch = history[-1].get('G_arch_used', 'tanh') if history else 'tanh'
    gamma_current = history[-1].get('gamma', 1.0) if history else 1.0
    
    # 2. CALCULER LA PERFORMANCE SYSTÈME
    # LES SIX MÉTRIQUES DE RÉFÉRENCE (celles du switch de perception), même
    # barème SCORE_BRACKETS, même fenêtre W_f — mais sur S(t) COURANT : γ est
    # la seule voix du pipeline qui note le signal perçu, tout le reste note O(t).
    _dt = config['system'].get('dt', 0.1)
    _W = metrics.reference_window(config, _dt)
    current_scores = metrics.compute_reference_scores(history[-_W:], _dt, signal='S')
    system_performance_score = np.mean(list(current_scores.values()))
    
    # 3. ENREGISTRER L'ÉTAT COUPLÉ (γ, G)
    state_key = (round(gamma_current, 1), current_G_arch)
    
    if state_key not in journal['coupled_states']:
        journal['coupled_states'][state_key] = {
            'performances': [],
            'first_seen': t,
            'synergy_score': 0
        }
    
    journal['coupled_states'][state_key]['performances'].append(system_performance_score)
    
    # Calculer le score de synergie
    if len(journal['coupled_states'][state_key]['performances']) >= 5:
        perfs = journal['coupled_states'][state_key]['performances'][-10:]
        mean_perf = np.mean(perfs)
        stability = 1 / (1 + np.std(perfs))
        growth = np.polyfit(range(len(perfs)), perfs, 1)[0] if len(perfs) > 1 else 0
        
        synergy_score = mean_perf * stability * (1 + growth)
        journal['coupled_states'][state_key]['synergy_score'] = synergy_score
        
        # Découverte de synergie exceptionnelle ?
        if synergy_score > 4.5:  # Seuil élevé
            if state_key not in journal['gamma_G_synergies']:
                journal['gamma_G_synergies'][state_key] = {
                    'discovered_at': t,
                    'synergy_score': synergy_score,
                    'note': f'Synergie parfaite découverte : γ={state_key[0]} + G={state_key[1]}'
                }
                journal['breakthrough_moments'].append({
                    't': t,
                    'type': 'perfect_synergy',
                    'state': state_key,
                    'score': synergy_score
                })
    
    # 4. DÉTECTER LES TRANSITIONS DE G ET LEUR IMPACT
    if len(journal['score_history']) >= 2:
        prev_G = history[-2].get('G_arch_used', 'tanh') if len(history) >= 2 else 'tanh'
        if prev_G != current_G_arch:
            # G a changé !
            impact = {
                't': t,
                'gamma': gamma_current,
                'G_before': prev_G,
                'G_after': current_G_arch,
                'performance_before': journal['score_history'][-2]['system_score'] if len(journal['score_history']) >= 2 else 0,
                'performance_after': system_performance_score
            }
            impact['delta'] = impact['performance_after'] - impact['performance_before']
            journal['G_transition_impacts'].append(impact)
            
            # Ajuster la confiance dans les régimes gamma
            # Si le changement de G a dégradé la performance, réduire la confiance
            if impact['delta'] < -0.1:
                for regime in journal['discovered_regimes'].values():
                    regime['confidence'] = regime.get('confidence', 1.0) * 0.8
    
    # 5. CALCULER LA MOYENNE GLISSANTE DU SYSTÈME
    window_size = 50
    if len(journal['score_history']) >= window_size:
        recent_system_scores = [
            entry['system_score'] 
            for entry in journal['score_history'][-window_size:]
        ]
        rolling_avg = np.mean(recent_system_scores)
        
        # Tendance (augmentation ?)
        if len(journal['score_history']) >= window_size * 2:
            old_scores = [
                entry['system_score'] 
                for entry in journal['score_history'][-window_size*2:-window_size]
            ]
            old_avg = np.mean(old_scores)
            trend = 'increasing' if rolling_avg > old_avg + 0.05 else 'stable'
        else:
            trend = 'unknown'
        
        journal['system_performance'].append({
            't': t,
            'rolling_avg': rolling_avg,
            'instant_score': system_performance_score,
            'trend': trend
        })

    # Toujours ajouter à score_history
    journal['score_history'].append({
        't': t,
        'scores': current_scores.copy(),
        'gamma': gamma_current,
        'G_arch': current_G_arch,  # IMPORTANT pour le tracking
        'system_score': system_performance_score
    })
    
    # 6. DÉTECTER LES PICS DE GAMMA ET LEUR PERFORMANCE
    current_gamma = history[-1].get('gamma', 1.0) if history else 1.0
    
    # Détection de pic (gamma élevé après une phase basse)
    if len(history) >= 10:
        recent_gammas = [h.get('gamma', 1.0) for h in history[-10:]]
        avg_recent_gamma = np.mean(recent_gammas)
        
        # Pic si gamma actuel > moyenne + écart-type
        if current_gamma > avg_recent_gamma + np.std(recent_gammas):
            # C'est un pic !
            last_peak = journal['gamma_peaks'][-1] if journal['gamma_peaks'] else None
            interval = t - last_peak['t'] if last_peak else None
            
            peak_info = {
                't': t,
                'gamma': current_gamma,
                'performance': system_performance_score,
                'interval_since_last': interval,
                'scores': current_scores.copy(),
                'G_arch': current_G_arch
            }
            
            journal['gamma_peaks'].append(peak_info)
            
            # Enregistrer le pattern gamma → performance
            gamma_bucket = round(current_gamma, 1)
            if gamma_bucket not in journal['optimal_gamma_patterns']:
                journal['optimal_gamma_patterns'][gamma_bucket] = []
            journal['optimal_gamma_patterns'][gamma_bucket].append(system_performance_score)
    
    # 7. DÉTECTER LES PHASES DE REPOS
    if current_gamma < 0.5 and len(journal['rest_phases']) > 0:
        # Potentiellement dans une phase de repos
        last_rest = journal['rest_phases'][-1]
        if 'end' not in last_rest:  # Phase en cours
            last_rest['end'] = t
            last_rest['duration'] = t - last_rest['start']
            last_rest['avg_gamma'] = np.mean([
                h.get('gamma', 1.0) 
                for h in history[-(int(last_rest['duration']/config['system']['dt'])):]
            ])
    elif current_gamma < 0.5 and (not journal['rest_phases'] or 'end' in journal['rest_phases'][-1]):
        # Nouvelle phase de repos
        journal['rest_phases'].append({
            'start': t,
            'avg_performance': system_performance_score
        })
    
    # 9. TROUVER LE GAMMA OPTIMAL SELON L'HISTORIQUE
    best_gamma_for_performance = None
    if journal['optimal_gamma_patterns']:
        # Moyenner les performances par gamma
        gamma_avg_perfs = {
            gamma: np.mean(perfs) 
            for gamma, perfs in journal['optimal_gamma_patterns'].items()
            if len(perfs) >= 3  # Au moins 3 échantillons
        }
        
        if gamma_avg_perfs:
            best_gamma_for_performance = max(gamma_avg_perfs.items(), 
                                            key=lambda x: x[1])[0]
    
    # 10. DÉCISION DE GAMMA TENANT COMPTE DE G
    
    # Trouver le meilleur couple (γ, G)
    best_synergy = None
    best_synergy_score = 0
    
    for candidate_key, state_info in journal['coupled_states'].items():
        if state_info['synergy_score'] > best_synergy_score:
            best_synergy_score = state_info['synergy_score']
            best_synergy = candidate_key
    
    # Vérifier si on est au plateau parfait
    all_scores_5 = all(score >= 5 for score in current_scores.values())
    
    if all_scores_5 and best_synergy_score > 4.5:
        # MODE TRANSCENDANT SYNERGIQUE !
        
        if journal['current_regime'] != 'transcendent_synergy':
            journal['transitions'].append({
                't': t,
                'regime': 'transcendent_synergy',
                'note': f'Transcendance synergique ! γ={best_synergy[0]}, G={best_synergy[1]}'
            })
            journal['current_regime'] = 'transcendent_synergy'
        
        # Si on est dans la synergie parfaite, micro-variations
        if best_synergy and state_key == best_synergy:
            # Parfait ! Juste des micro-ondulations
            gamma = best_synergy[0] + 0.02 * np.sin(0.5 * t)
        else:
            # Converger vers la synergie optimale
            target_gamma = best_synergy[0] if best_synergy else 0.8
            gamma = gamma_current * 0.9 + target_gamma * 0.1
            
            # Signal subtil pour suggérer le bon G
            if current_G_arch != best_synergy[1]:
                # Oscillation caractéristique selon le G désiré
                if best_synergy[1] == 'resonance':
                    gamma += 0.05 * np.sin(2 * np.pi * t)  # Signal résonant
                elif best_synergy[1] == 'spiral_log':
                    gamma += 0.03 * np.log(1 + np.abs(np.sin(0.1 * t)))  # Signal spiral
                
                # Enregistrer le signal
                journal['communication_signals'].append({
                    't': t,
                    'type': 'gamma_suggests_G',
                    'desired_G': best_synergy[1],
                    'signal_pattern': 'oscillation'
                })
    
    else:
        # EXPLORATION CONSCIENTE
        
        # Explorer les combinaisons (γ, G) non testées
        all_gamma_values = set(round(g, 1) for g in np.linspace(0.1, 1.0, 10))
        # Seulement les 4 vrais archétypes effectivement émis comme G_arch_used.
        # 'adaptive_aware' est un alias-secours qui n'apparaît jamais comme
        # G_arch réel : l'inclure ici rendait 'untested' jamais vide, donc la
        # branche du mode quantique (create_quantum_gamma) restait dormante.
        all_G_archs = {'tanh', 'resonance', 'spiral_log', 'adaptive'}
        
        tested_combinations = set(journal['coupled_states'].keys())
        untested = [(g, arch) for g in all_gamma_values for arch in all_G_archs 
                   if (g, arch) not in tested_combinations]
        
        if untested:
            # Priorité aux γ proches avec G différents
            candidates = [
                (g, arch) for g, arch in untested 
                if abs(g - gamma_current) < 0.3  # Proche du γ actuel
            ]
            
            if candidates:
                target_gamma, target_G = candidates[0]
                
                # Transition douce vers le nouveau γ
                gamma = gamma_current * 0.8 + target_gamma * 0.2
                
                # Signal pour suggérer le nouveau G
                if target_G != current_G_arch:
                    journal['communication_signals'].append({
                        't': t,
                        'type': 'exploration_suggestion',
                        'target_state': (target_gamma, target_G)
                    })
            else:
                # Exploration créative
                gamma = 0.5 + 0.4 * np.sin(0.05 * t) * np.cos(0.03 * t)
        else:
            # Tout testé : mode quantique !
            gamma = create_quantum_gamma(t, journal['gamma_G_synergies'])
    
    return np.clip(gamma, 0.1, 1.0), journal['current_regime'], journal


# SENTINELLE PORTAGE : erreurs ABSOLUES en entrée ici aussi (médiane du pas,
# puis erreur par strate dans evaluate). Harmonisation → relative au portage,
# voir la sentinelle de compute_G (regulation.py) et le catalogue.
def decide_G_adaptive_aware(t: float, gamma_current: float,
                             regulation_state: Dict, history: List[Dict], config: Dict,
                             error_summary: float):
    """
    DÉCISION de régulation, une fois PAR PAS — « un style par instant ».

    Choisit l'archétype G du pas (régimes de γ + veto d'efficacité + machine
    à transitions/blend) et fait avancer la mémoire UNE fois. L'évaluation
    par strate est faite séparément par evaluate_G_adaptive_aware — « une
    écoute par voix » : chaque strate reçoit G sur SA propre erreur, avec des
    params modulés par SA propre erreur (loi unique regulation.compute_G_params).

    Remplace l'ancien compute_G_adaptive_aware appelé N fois par pas, qui
    faisait avancer adaptation_cycles N fois, pouvait accomplir une transition
    ENTRE deux strates d'un même instant, et donnait au même archétype des
    params différents selon le chemin (inline vs adapt_params_for_archetype).

    Args:
        t: temps actuel
        gamma_current: γ global du pas
        regulation_state: état adaptatif persistant (porte regulation_memory)
        history: historique complet
        config: configuration
        error_summary: résumé de l'erreur du pas — médiane de |Eₙ−Oₙ|,
                       robuste aux strates aberrantes

    Returns:
        plan (dict) : {'arch_old', 'arch_new', 'blend_factor', 'G_arch_used'}
        - blend_factor ∈ [0,1] : 1.0 = pleinement arch_new (cas sans blend)
        - G_arch_used : étiquette du pas (composante dominante du mélange),
          UNE étiquette cohérente pour tout l'instant.
    """
    
    # Récupérer la mémoire de régulation
    if 'regulation_state' not in regulation_state:
        regulation_state['regulation_state'] = {}
    if 'regulation_memory' not in regulation_state['regulation_state']:
        regulation_state['regulation_state']['regulation_memory'] = {
            'effectiveness_by_context': {},  # (G_arch, γ_range, error_range) → effectiveness
            'preferred_G_by_gamma': {},
            'G_transition_history': [],
            'last_transition_time': 0,
            'current_G_arch': 'tanh',
            'adaptation_cycles': 0
        }
    
    reg_memory = regulation_state['regulation_state']['regulation_memory']
    
    # 1. ANALYSER L'EFFICACITÉ CONTEXTUELLE
    # Chaque paire (pas i → i+1) n'est traitée qu'UNE seule fois, gardée par le
    # timestamp du dernier pas. L'ancienne version re-balayait history[-30:] à
    # chaque appel — et la fonction est appelée N fois par pas (une par strate) :
    # chaque observation était donc dupliquée jusqu'à ~29×N fois, et la moyenne
    # [-5:] du veto ne voyait plus que les toutes dernières paires répétées.
    # Bonus : l'apprentissage démarre dès 2 pas (plus d'attente des 30 premiers).
    if 'last_effectiveness_t' not in reg_memory:
        reg_memory['last_effectiveness_t'] = None

    if len(history) >= 2:
        h_prev, h_last = history[-2], history[-1]
        t_last = h_last.get('t', None)
        if t_last is not None and t_last != reg_memory['last_effectiveness_t']:
            g_arch = h_prev.get('G_arch_used', 'tanh')
            gamma = h_prev.get('gamma', 1.0)
            error_before = h_prev.get('mean_abs_error', 1.0)
            error_after = h_last.get('mean_abs_error', 1.0)

            # Efficacité
            effectiveness = (error_before - error_after) / (error_before + 0.01)

            # Clé contextuelle enrichie
            gamma_bucket_eff = round(gamma, 1)
            error_bucket_eff = 'low' if abs(error_before) < 0.1 else 'medium' if abs(error_before) < 0.5 else 'high'
            context_key = (g_arch, gamma_bucket_eff, error_bucket_eff)

            if context_key not in reg_memory['effectiveness_by_context']:
                reg_memory['effectiveness_by_context'][context_key] = []

            reg_memory['effectiveness_by_context'][context_key].append(effectiveness)
            reg_memory['last_effectiveness_t'] = t_last
    
    # 2. OBSERVER LES SIGNAUX DE GAMMA
    gamma_signals = []
    if len(history) >= 5:
        recent_gammas = [h.get('gamma', 1.0) for h in history[-5:]]
        
        # Détecter oscillations rapides (signal de mécontentement)
        if np.std(recent_gammas) > 0.05:
            freq_analysis = np.fft.fft(recent_gammas)
            high_freq_power = np.sum(np.abs(freq_analysis[2:]))
            if high_freq_power > 0.1:
                gamma_signals.append('high_freq_oscillation')
        
        # Détecter patterns spécifiques
        if len(recent_gammas) >= 3:
            diffs = np.diff(recent_gammas)
            if np.all(diffs > 0):
                gamma_signals.append('rising')
            elif np.all(diffs < 0):
                gamma_signals.append('falling')
    
    # 3. DÉCIDER DE L'ARCHÉTYPE G (choix PUR : les params ne se décident plus ici,
    # ils sont produits par la loi unique regulation.compute_G_params au moment de
    # l'écoute de chaque strate — sur SON erreur). La logique de sélection est
    # inchangée ; error_magnitude est le résumé du pas (médiane de |Eₙ−Oₙ|).
    gamma_bucket = round(gamma_current, 1)
    error_magnitude = abs(error_summary)
    
    # Ajouter de la diversité : utiliser le temps pour varier les choix initiaux
    exploration_factor = np.sin(0.1 * t) * 0.5 + 0.5  # Oscille entre 0 et 1
    
    # Logique de base enrichie avec exploration
    if gamma_bucket < 0.4:
        # γ faible = repos → Régulation très douce
        if error_magnitude < 0.1:
            # Alterner entre tanh et adaptive selon le temps
            G_arch = "tanh" if exploration_factor < 0.5 else "adaptive"
        else:
            G_arch = "adaptive"  # Mix doux
            
    elif gamma_bucket > 0.7:
        # γ élevé = actif → Régulation dynamique
        if 'high_freq_oscillation' in gamma_signals:
            # γ signale un problème → Changer de stratégie
            if reg_memory['current_G_arch'] == 'resonance':
                G_arch = "spiral_log"  # Essayer autre chose
            else:
                G_arch = "resonance"
        else:
            # γ stable haute → Alterner entre resonance et spiral_log
            G_arch = "resonance" if exploration_factor < 0.6 else "spiral_log"
            
    else:
        # Zone intermédiaire → Créativité maximale avec rotation
        choices = ["spiral_log", "adaptive", "resonance", "tanh"]
        # Utiliser le cycle d'adaptation pour varier
        choice_idx = (reg_memory['adaptation_cycles'] + int(exploration_factor * 4)) % 4
        G_arch = choices[choice_idx]
    
    # 4. VÉRIFIER L'EFFICACITÉ HISTORIQUE
    error_bucket = 'low' if error_magnitude < 0.1 else 'medium' if error_magnitude < 0.5 else 'high'
    context_key = (G_arch, gamma_bucket, error_bucket)
    
    if context_key in reg_memory['effectiveness_by_context']:
        effectiveness_history = reg_memory['effectiveness_by_context'][context_key]
        if len(effectiveness_history) >= 3:  # Réduit de 5 à 3 pour plus de réactivité
            avg_effectiveness = np.mean(effectiveness_history[-5:])  # Fenêtre plus petite
            
            # Si inefficace, essayer une alternative
            if avg_effectiveness < 0.3:  # Augmenté de 0.1 à 0.3 pour plus de changements
                alternatives = ['tanh', 'resonance', 'spiral_log', 'adaptive']
                alternatives.remove(G_arch)
                
                # Chercher la meilleure alternative pour ce contexte
                best_alt = None
                best_score = avg_effectiveness
                
                for alt in alternatives:
                    alt_key = (alt, gamma_bucket, error_bucket)
                    if alt_key in reg_memory['effectiveness_by_context']:
                        alt_effectiveness = np.mean(reg_memory['effectiveness_by_context'][alt_key][-5:])
                        if alt_effectiveness > best_score:
                            best_score = alt_effectiveness
                            best_alt = alt
                
                if best_alt:
                    G_arch = best_alt
                    # (Les params viendront de la loi unique à l'écoute de chaque strate.)
    
    # 5. TRANSITION DOUCE SI CHANGEMENT
    if G_arch != reg_memory['current_G_arch']:
        # Fenêtre réfractaire exprimée en PAS : 10 pas = 10·dt unités de temps.
        # (L'ancien seuil "< 10" portait sur t en unités de temps : avec dt=0.1,
        # le commentaire "10 steps" durait en réalité 100 pas.)
        dt_cfg = config.get('system', {}).get('dt', 0.1)
        blend_window = 10 * dt_cfg

        # Transition progressive (pas de changement brutal)
        if t - reg_memory['last_transition_time'] < blend_window:
            # Trop tôt pour changer complètement → plan de mélange.
            # Aucune valeur de G n'est calculée ici : l'écoute (par strate,
            # sur l'erreur de chaque voix) est faite par evaluate_G_adaptive_aware.
            blend_factor = (t - reg_memory['last_transition_time']) / blend_window
            arch_old = reg_memory['current_G_arch']
            arch_new = G_arch
            
            # Attribution HONNÊTE du mélange : la composante dominante.
            # (L'ancienne version loguait toujours l'ancien archétype : la mémoire
            # d'efficacité attribuait un G majoritairement nouveau au mauvais arch.)
            actual_G_arch = arch_old if blend_factor < 0.5 else arch_new
        else:
            # Transition complète — enregistrée UNE seule fois, ici.
            # (L'ancienne version appendait un enregistrement à CHAQUE appel tant
            # que l'archétype proposé différait : ~N enregistrements par pas
            # pendant tout le blend, pour un seul changement réel.)
            reg_memory['G_transition_history'].append({
                't': t,
                'from': reg_memory['current_G_arch'],
                'to': G_arch,
                'gamma': gamma_current,
                'reason': gamma_signals[0] if gamma_signals else 'performance'
            })
            reg_memory['current_G_arch'] = G_arch
            reg_memory['last_transition_time'] = t
            arch_old = G_arch
            arch_new = G_arch
            blend_factor = 1.0
            actual_G_arch = G_arch
    else:
        # Pas de changement
        arch_old = G_arch
        arch_new = G_arch
        blend_factor = 1.0
        actual_G_arch = G_arch
    
    # 6. MISE À JOUR DE LA MÉMOIRE — une fois par PAS
    # (Avant : la fonction était appelée N fois par pas, donc adaptation_cycles
    # avançait N fois par instant et la rotation créative défilait À TRAVERS
    # les strates d'un même pas, par accident de compteur.)
    reg_memory['adaptation_cycles'] += 1
    
    # Enregistrer la préférence γ → G
    # preferred_G_by_gamma : OBSERVABILITÉ SEULE (décision du 13/07/2026).
    # Compte les usages par régime de gamma (empreinte comportementale pour
    # l'analyse post-run), n'informe JAMAIS les décisions : l'apprentissage
    # pondéré par le succès vit dans coupled_states/gamma_G_synergies (côté
    # gamma) et effectiveness_by_context (côté G, veto contextuel).
    if gamma_bucket not in reg_memory['preferred_G_by_gamma']:
        reg_memory['preferred_G_by_gamma'][gamma_bucket] = {}
    
    if actual_G_arch not in reg_memory['preferred_G_by_gamma'][gamma_bucket]:
        reg_memory['preferred_G_by_gamma'][gamma_bucket][actual_G_arch] = 0
    
    # Incrémenter le compteur d'utilisation
    reg_memory['preferred_G_by_gamma'][gamma_bucket][actual_G_arch] += 1

    return {
        'arch_old': arch_old,
        'arch_new': arch_new,
        'blend_factor': blend_factor,
        'G_arch_used': actual_G_arch
    }


def evaluate_G_adaptive_aware(error_n: float, gamma_current: float, plan: Dict) -> float:
    """
    ÉCOUTE d'une strate — « une écoute par voix ».

    Applique le plan du pas (decide_G_adaptive_aware) à UNE strate : G est
    évalué sur l'erreur de CETTE voix, avec des params modulés par CETTE
    erreur via la loi unique (regulation.compute_G_params). Pour resonance,
    par exemple, l'enveloppe s'élargit pour une strate qui peine : la courbe
    se penche vers la voix au lieu de l'exclure de sa portée.

    Pendant un blend, les DEUX archétypes sont évalués sur l'erreur de la
    strate (chacun avec ses params modulés par elle) puis mélangés selon le
    blend_factor du pas — même mélange pour toutes les voix, même instant.

    Args:
        error_n: erreur Eₙ−Oₙ de la strate
        gamma_current: γ global du pas
        plan: plan du pas retourné par decide_G_adaptive_aware

    Returns:
        float: valeur de régulation pour cette strate
    """
    err_mag = abs(error_n)
    params_new = regulation.compute_G_params(plan['arch_new'], gamma_current, err_mag)
    G_new = regulation.compute_G(error_n, plan['arch_new'], params_new)

    bf = plan['blend_factor']
    if bf >= 1.0 or plan['arch_old'] == plan['arch_new']:
        return G_new

    params_old = regulation.compute_G_params(plan['arch_old'], gamma_current, err_mag)
    G_old = regulation.compute_G(error_n, plan['arch_old'], params_old)
    return G_old * (1 - bf) + G_new * bf


# ============== SORTIES OBSERVÉE ET ATTENDUE ==============

def compute_On(t: float, state: List[Dict], An_t: np.ndarray, fn_t: np.ndarray,
               phi_n_t: np.ndarray, phase_inst, config: Dict) -> np.ndarray:
    """
    Calcule la sortie observée pour chaque strate.
    O(t) = A(t) · sin(2π·∫f(t)·dt + φ(t))
    Version notebook : sans gamma, avec intégration temporelle des fréquences
    (phase_inst = phase_acc + φ, où phase_acc += 2π·fₙ·dt à chaque pas).
    """
    N = len(state)
    On_t = np.zeros(N)
    for n in range(N):
        On_t[n] = An_t[n] * np.sin(phase_inst[n])
    return On_t

def compute_phi_adaptive(effort_current, effort_history, config):
    """
    Adapte φ selon l'effort du système
    
    Logique :
    - effort bas → φ = 1.618 (encourage exploration/croissance)
    - effort moyen → φ progressivement réduit
    - effort haut → φ = 1.0 (En = On, pas de tension additionnelle)
    - effort chronique → φ < 1.0 (En < On, encourage repos)
    """
    
    # Seuils configurables
    effort_low = config.get('regulation', {}).get('phi_adaptive', {}).get('effort_low', 0.5)
    effort_high = config.get('regulation', {}).get('phi_adaptive', {}).get('effort_high', 5.0)
    phi_min = config.get('regulation', {}).get('phi_adaptive', {}).get('phi_min', 0.9)
    phi_max = config.get('regulation', {}).get('phi_adaptive', {}).get('phi_max', 1.618)
    
    # Détection effort chronique (moyenne récente > seuil)
    if len(effort_history) > 10:
        effort_mean_recent = np.mean(effort_history[-10:])
        is_chronic = effort_mean_recent > effort_high
    else:
        is_chronic = False
    
    if is_chronic:
        # Effort chronique → encourager repos
        phi = phi_min - 0.1  # Ex: 0.8 (En < On)
    elif effort_current < effort_low:
        # Système en forme → encourage croissance
        phi = phi_max  # 1.618
    elif effort_current > effort_high:
        # Effort ponctuel élevé → relaxe tension
        phi = 1.0  # En = On (maintien)
    else:
        # Zone intermédiaire → interpolation linéaire
        t = (effort_current - effort_low) / (effort_high - effort_low)
        phi = phi_max * (1 - t) + 1.0 * t
    
    return phi

def compute_En(t: float, state: List[Dict], history: List[Dict], config: Dict,
               phi: float = None, 
               effort_history: List[float] = None) -> np.ndarray:
    """
    Calcule la sortie attendue (harmonique cible) pour chaque strate.
    
    Attracteur inertiel : Eₙ(t) = (1-λ) * Eₙ(t-dt) + λ * φ * Oₙ(t-τ)
    
    φ peut être fourni en argument (depuis la boucle) ou calculé en interne
    selon phi_mode (adaptive/fixed).

    Args:
        t: temps actuel
        state: état des strates
        history: historique
        config: configuration
        phi: valeur de phi pré-calculée (si None, calculé en interne)
        effort_history: historique de l'effort (pour phi adaptatif)
    
    Returns:
        np.ndarray: sorties attendues
    """
    N = len(state)
    En_t = np.zeros(N)
    
    # Paramètres de l'attracteur inertiel
    lambda_E = config.get('regulation', {}).get('lambda_E', 0.05)
    dt = config.get('system', {}).get('dt', 0.1)
    
    # CALCUL DE PHI (alignement notebook)
    if phi is None:
        phi_mode = config.get('regulation', {}).get('phi_mode', 'fixed')
        
        if phi_mode == 'adaptive':
            if len(history) > 0 and 'effort(t)' in history[-1]:
                effort_current = history[-1].get('effort(t)', 0.0)
            else:
                effort_current = 0.0
            
            if effort_history is not None and len(effort_history) > 0:
                effort_for_phi = effort_history[-20:]
            else:
                effort_for_phi = [
                    h.get('effort(t)', 0.0) for h in history[-20:]
                    if 'effort(t)' in h
                ]
                if len(effort_for_phi) == 0:
                    effort_for_phi = [0.0]
            
            phi = compute_phi_adaptive(effort_current, effort_for_phi, config)
        else:
            phi = config.get('regulation', {}).get('phi_fixed_value', 1.618)
    
    lambda_dyn = lambda_E
    
    if len(history) > 0:
        # Récupérer les valeurs précédentes
        last_En = history[-1].get('E', np.zeros(N))
        last_On = history[-1].get('O', np.zeros(N))
        
        # S'assurer que les arrays ont la bonne taille
        if not isinstance(last_En, np.ndarray) or len(last_En) != N:
            last_En = np.zeros(N)
            for n in range(N):
                last_En[n] = state[n]['A0']
        
        if not isinstance(last_On, np.ndarray) or len(last_On) != N:
            last_On = np.zeros(N)
        
        # Attracteur inertiel : Eₙ(t) = (1-λ)*Eₙ(t-dt) + λ*φ*Oₙ(t-τ)
        # τ = dt pour l'instant (peut être ajusté)
        for n in range(N):
            En_t[n] = (1 - lambda_dyn) * last_En[n] + lambda_dyn * phi * last_On[n]
    else:
        # Valeur initiale = amplitude de base
        for n in range(N):
            En_t[n] = state[n]['A0']
    
    return En_t


# ============== MÉMOIRE DE SOI : Eₙ À DEUX ÉTAGES (21/09/2026) ==============
# L'erreur de régulation Eₙ − Oₙ n'est plus « suis-je un passe-bas de moi-même »
# (l'ancien Eₙ, filtré à τ = 1 u.t., ne pouvait suivre aucune strate : |E| ≈ 0.07·|O|,
# l'erreur valait |O|). Eₙ devient une MÉMOIRE DE SOI à deux vitesses, par strate,
# sur des quantités RELATIVES au chœur (Aₙ/Ā, fₙ/f̄, donc insensibles à la respiration
# commune de γ) : une mémoire courte (τ_s) qui suit le présent, une mémoire longue
# (τ_l) qui suit la courte. Un changement BREF passe dans la courte et s'efface ; un
# changement DURABLE finit dans la longue (assimilé en ~τ_l). La SURPRISE est l'écart
# entre les deux. Eₙ = Oₙ à l'amplitude remémorée : l'erreur devient la surprise
# d'amplitude, signée, en phase avec la sortie. Banc : calib/run_surprise_attention.py.

def init_self_memory(N: int) -> Dict[str, Any]:
    """État de la mémoire de soi (par strate) ; born=False tant que birth_t n'est pas atteint."""
    return {'a_p': None, 'f_p': None, 'A_s': None, 'A_l': None, 'f_s': None, 'f_l': None,
            'born': False, 'N': int(N)}


def update_self_memory(mem: Dict[str, Any], An_t: np.ndarray, fn_t: np.ndarray, dt: float,
                       tau_s: float, tau_l: float) -> Dict[str, np.ndarray]:
    """
    Un pas de mémoire. Quantités RELATIVES au chœur : a = Aₙ/mean(A), f = fₙ/mean(f).
      présent lissé : p ← p + (dt·fₙ)(x − p)   (τ = une période propre : Aₙ ondule à la
                      période de sa strate via env(Eₙ−Oₙ), la mémoire lit l'ENVELOPPE,
                      pas l'ondulation)
      courte : m_s ← m_s + (dt/τ_s)(p − m_s)
      longue : m_l ← m_l + (dt/τ_l)(m_s − m_l)
    À la naissance (premier appel), toutes les mémoires valent le présent.
    Renvoie la surprise : 'u' (sans dimension, ≥ 0) = |a_s − a_l|/a_l + |f_s − f_l|/f_l,
    'uA' et 'uf' ses deux parts SIGNÉES (> 0 : plus fort / plus rapide que remémoré).
    """
    A = np.asarray(An_t, dtype=float); F = np.asarray(fn_t, dtype=float)
    a = A / max(float(np.mean(A)), 1e-12); f = F / max(float(np.mean(F)), 1e-12)
    if not mem['born']:
        mem['a_p'], mem['f_p'] = a.copy(), f.copy()
        mem['A_s'], mem['A_l'], mem['f_s'], mem['f_l'] = a.copy(), a.copy(), f.copy(), f.copy(); mem['born'] = True
    k_p = np.clip(dt * np.abs(F), 0.0, 1.0)                      # une période propre par strate
    mem['a_p'] = mem['a_p'] + k_p * (a - mem['a_p']); mem['f_p'] = mem['f_p'] + k_p * (f - mem['f_p'])
    k_s = min(1.0, dt / max(tau_s, dt)); k_l = min(1.0, dt / max(tau_l, dt))
    mem['A_s'] = mem['A_s'] + k_s * (mem['a_p'] - mem['A_s']); mem['f_s'] = mem['f_s'] + k_s * (mem['f_p'] - mem['f_s'])
    mem['A_l'] = mem['A_l'] + k_l * (mem['A_s'] - mem['A_l']); mem['f_l'] = mem['f_l'] + k_l * (mem['f_s'] - mem['f_l'])
    uA = (mem['A_s'] - mem['A_l']) / np.maximum(np.abs(mem['A_l']), 1e-9)
    uf = (mem['f_s'] - mem['f_l']) / np.maximum(np.abs(mem['f_l']), 1e-9)
    return {'u': np.abs(uA) + np.abs(uf), 'uA': uA, 'uf': uf}


def compute_En_memory(On_t: np.ndarray, mem: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    Sortie attendue selon la mémoire de soi : LA MÊME onde que Oₙ, à l'amplitude
    REMÉMORÉE (mémoire longue) rapportée au présent LISSÉ (enveloppe) — deux
    quantités relatives au chœur, leur rapport est sans échelle :
        Eₙ = Oₙ · (Â_l,n / â_p,n)
    Ainsi Eₙ − Oₙ = (Â_l/â_p − 1)·Oₙ : l'erreur de régulation devient la surprise
    d'amplitude, signée et en phase avec la sortie. Tous les consommateurs de E
    (G, γ, filtre 'erreur', mean_abs_error) restent valides. None tant que la mémoire
    n'est pas née (le caller garde alors compute_En).
    """
    if not mem.get('born'):
        return None
    O = np.asarray(On_t, dtype=float)
    return O * (mem['A_l'] / np.maximum(mem['a_p'], 1e-9))


# ============== ATTENTION : LA CONSIDÉRATION (22/09/2026) ==============
# Le geste de considération (Attention.md, bancs calib/considerance_bench.py,
# run_attention_sources.py, run_attention_modulation.py, notes docs/CONSIDERANCE_*
# et docs/ATTENTION_sources_saillance.md) :
#   qui désigne l'îlot : le CONTEXTE spatial Iₙ, tel qu'il arrive (excédent normalisé
#     sur la médiane), MULTIPLIÉ par la NOUVEAUTÉ POUR SOI (surprise de la mémoire de
#     soi, relative à la médiane du chœur) : rien ne s'allume sans contexte, et ce qui
#     est assimilé cesse d'être saillant (habituation, réorientation) ;
#   le geste : un champ moyen PAR ÎLOT (composante connexe de la saillance), jamais un
#     seul Z : deux foyers coexistent sans fusionner ;
#       Δfₙ = K₀ · sₙ · garde(σ) · |Z_k| · sin(arg Z_k − θₙ) / 2π  (+ κ·sₙ·garde·(f̄_k − fₙ))
#   le frein : garde(σ) lit le contraste σ_Rloc (l'identité chimère) contre sa
#     référence de repos : 1 au-dessus de 0.8 × ref, 0 sous 0.5 × ;
#   le lecteur : la sortie S(t) elle-même (un îlot cohérent s'additionne, les voix
#     désaccordées s'annulent) : colonne attention_audibility.
# Mesuré : engagement +0.30 en ~1 u.t., contagion nulle, réversible en 5 u.t., σ intact,
# 15 strates sur 100 portent 60–70 % de S(t) tant que le contexte est posé, prorata après.

def compute_context_field(t: float, N: int, foyers: List[Dict]) -> np.ndarray:
    """
    Contexte spatial : somme des foyers actifs, chacun une bosse gaussienne sur l'axe des
    strates, ajoutée à Iₙ. Foyer = {'center', 'width', 'gain', 't0', 't1'} (t1 absent = sans fin).
    """
    field = np.zeros(int(N))
    if not foyers:
        return field
    n = np.arange(int(N))
    for f in foyers:
        t0 = float(f.get('t0', 0.0)); t1 = f.get('t1', None)
        if t < t0 or (t1 is not None and t >= float(t1)):
            continue
        field += float(f.get('gain', 0.5)) * np.exp(-0.5 * ((n - float(f.get('center', 0.0))) / max(float(f.get('width', 6.0)), 1e-9)) ** 2)
    return field


def attention_saliency(In_t: np.ndarray, u_prev: Optional[np.ndarray], saliency_scale: float = 0.5,
                       novelty_scale: float = 2.0) -> np.ndarray:
    """
    Saillance sₙ ∈ [0, 1] = contexte × nouveauté pour soi.
      contexte  : clip((Iₙ − médiane(I)) / saliency_scale, 0, 1)  (l'entrée telle qu'elle arrive)
      nouveauté : clip((uₙ / médiane(u) − 1) / novelty_scale, 0, 1) si la mémoire de soi est née, 1 sinon
    Multiplicatif : là où le contexte est nul, rien ne peut s'allumer.
    """
    I = np.asarray(In_t, dtype=float)
    s = np.clip((I - float(np.median(I))) / max(saliency_scale, 1e-9), 0.0, 1.0)
    if u_prev is not None:
        u = np.asarray(u_prev, dtype=float)
        if np.all(np.isfinite(u)):
            s = s * np.clip((u / max(float(np.median(u)), 1e-9) - 1.0) / max(novelty_scale, 1e-9), 0.0, 1.0)
    return s


def attention_islands(s: np.ndarray, threshold: float = 0.05) -> List[np.ndarray]:
    """Les îlots : composantes connexes (le long de la chaîne) de la saillance > threshold."""
    on = np.asarray(s, dtype=float) > threshold
    comps = []; i = 0; N = len(on)
    while i < N:
        if on[i]:
            j = i
            while j + 1 < N and on[j + 1]:
                j += 1
            comps.append(np.arange(i, j + 1)); i = j + 1
        else:
            i += 1
    return comps


def attention_delta_fn(fn_t: np.ndarray, theta: np.ndarray, s: np.ndarray, K0: float, kappa: float,
                       garde: float, threshold: float = 0.05) -> np.ndarray:
    """
    Le geste, par îlot : compression des fréquences vers la moyenne de l'îlot (κ) puis
    accrochage de phase vers le champ moyen de l'îlot (K₀). Renvoie Δfₙ (cycles / u.t.).
    (Les ponts entre îlots éloignés, essayés le 26/09 par phase et par rythme, ont été retirés
    le 28/09 : ils ne tenaient pas ; voir docs/ATTENTION_rever.md.)
    """
    F = np.asarray(fn_t, dtype=float); th = np.asarray(theta, dtype=float); s = np.asarray(s, dtype=float)
    d = np.zeros_like(F)
    if garde <= 0 or (K0 <= 0 and kappa <= 0):
        return d
    for comp in attention_islands(s, threshold):
        sc = s[comp]; w = max(float(np.sum(sc)), 1e-12)
        if kappa > 0:
            f_bar = float(np.sum(sc * F[comp]) / w)
            d[comp] += kappa * garde * sc * (f_bar - F[comp])
        if K0 > 0:
            Zk = np.sum(sc * np.exp(1j * th[comp])) / w
            d[comp] += K0 * sc * garde * np.abs(Zk) * np.sin(np.angle(Zk) - th[comp]) / (2 * np.pi)
    return d


def attention_lectures(fn_avant: np.ndarray, fn_apres: np.ndarray, f_nat: np.ndarray, theta: np.ndarray, s: np.ndarray,
                       threshold: float = 0.05) -> Dict[str, float]:
    """
    (27/12/2026, OBSERVATION SEULE) Ce que le geste a en main, relu : rien ici n'agit sur la dynamique.
    Sur les mêmes îlots que `attention_delta_fn`, pondéré par la saillance :
      - 'n', 'ilots'   : nombre de strates tenues (s > seuil) et nombre d'îlots ;
      - 'coherence'    : le |Z| de l'îlot, tel que le geste l'utilise déjà pour l'accrochage (un îlot d'une seule strate y vaut 1) ;
      - 'accord'       : la même cohérence, corrigée de la taille de l'îlot : (|Z|² − 1/k) / (1 − 1/k), k = (Σs)² / Σs² le nombre
                         effectif de strates. 0 en moyenne pour des phases au hasard quelle que soit la taille, 1 à l'unisson ;
                         les îlots d'une seule strate n'y comptent pas (il n'y a personne avec qui s'accorder) ;
      - 'resserrement' : dispersion des rythmes dans l'îlot APRÈS le geste / AVANT le geste (< 1 : il rassemble ; > 1 : il écarte) ;
      - 'rythmes'      : dispersion des rythmes dans l'îlot après le geste / dispersion de leurs rythmes naturels f0.
    Entre îlots : moyenne pondérée par leur saillance totale (cohérence, accord), variances sommées (dispersions).
    NaN quand rien n'est tenu, ou quand la référence manque (îlots d'une seule strate).
    Voir docs/ATTENTION_resonance_du_corps.md, sections 9 et 10.
    """
    Fa = np.asarray(fn_avant, dtype=float); Fb = np.asarray(fn_apres, dtype=float); F0 = np.asarray(f_nat, dtype=float)
    th = np.asarray(theta, dtype=float); s = np.asarray(s, dtype=float)
    nan = float('nan'); out = {'n': 0.0, 'ilots': 0.0, 'coherence': nan, 'accord': nan, 'resserrement': nan, 'rythmes': nan}
    comps = attention_islands(s, threshold)
    if not comps:
        return out
    W = 0.0; Zs = 0.0; W2 = 0.0; As = 0.0; Va = 0.0; Vb = 0.0; V0 = 0.0; n = 0
    for comp in comps:
        sc = s[comp]; w = max(float(np.sum(sc)), 1e-12); n += len(comp)
        z = float(np.abs(np.sum(sc * np.exp(1j * th[comp])) / w)); W += w; Zs += w * z
        k = w * w / max(float(np.sum(sc * sc)), 1e-24)
        if len(comp) >= 2 and k > 1.0 + 1e-9:
            W2 += w; As += w * (z * z - 1.0 / k) / (1.0 - 1.0 / k)
        Va += float(np.sum(sc * (Fa[comp] - float(np.sum(sc * Fa[comp]) / w)) ** 2))
        Vb += float(np.sum(sc * (Fb[comp] - float(np.sum(sc * Fb[comp]) / w)) ** 2))
        V0 += float(np.sum(sc * (F0[comp] - float(np.sum(sc * F0[comp]) / w)) ** 2))
    out['n'] = float(n); out['ilots'] = float(len(comps)); out['coherence'] = Zs / W
    if W2 > 0: out['accord'] = As / W2
    if Va > 1e-18: out['resserrement'] = float(np.sqrt(Vb / Va))
    if V0 > 1e-18: out['rythmes'] = float(np.sqrt(Vb / V0))
    return out


def local_coherence(theta: np.ndarray, neigh: List) -> np.ndarray:
    """Rloc_n = |Σ_j pw_j e^{iθ_j}| sur le voisinage de couplage (strate sans voisin : 1.0)."""
    z = np.exp(1j * np.asarray(theta, dtype=float))
    return np.array([np.abs(np.sum(pw * z[idx])) if len(idx) else 1.0 for idx, pw in neigh])


def attention_guard(sigma: float, sigma_ref: Optional[float]) -> float:
    """Le frein : 1 tant que σ_Rloc ≥ 0.8 × sa référence de repos, 0 à 0.5 × ; 1 sans référence."""
    if sigma_ref is None or sigma_ref <= 1e-6:
        return 1.0
    return float(np.clip((float(sigma) / float(sigma_ref) - 0.5) / 0.3, 0.0, 1.0))


# ---------------------------------------------------------------------------
# LA MÉMOIRE DES MOMENTS CHÉRIS (25/09/2026, décision d'Andréa ; bancs calib/run_attachement.py,
# run_foyer_epuisant.py, run_moments_cheris.py, run_souvenir_present.py ; notes docs/ATTENTION_*.md).
# Tout est PAR STRATE, sans foyer nommé :
#   attachement : mₙ suit (τ_m) le bien-être du soi w = clip(2 − activité/repos, 0, 1) tant que la
#                 strate n est dans un îlot désigné par le contexte ; jamais l'effet du foyer, seulement
#                 l'état du soi quand il était là. Il monte pour ce qui accompagne le calme, descend pour
#                 ce qui bouscule, se révise dans les deux sens. La saillance devient s = c·[ν + (1 − ν)·m].
#   signature   : sigₙ suit (τ_sig, plus vite que m) l'état du soi (amplitude moyenne du chœur, σ_Rloc)
#                 pendant la présence : à quoi le monde ressemblait, pas comment le soi allait.
#   silence     : « ce qui se passait s'est apaisé » : la surprise du chœur, lissée court (τ_short),
#                 tombée sous son niveau habituel (lissée long, τ_long), hystérésis enter/exit, et aucun
#                 îlot désigné par le contexte. Aucune référence externe : la mémoire de soi dit l'habituel.
#   rappel      : en silence, le souvenir que le présent appelle : la strate dont la signature ressemble
#                 le plus à l'état présent (gaussienne relative, largeurs sig_width), score ressemblance × m,
#                 parmi les strates chéries (m ≥ m_min) ; si rien ne ressemble (res_min), la plus chérie.
#                 Le souvenir = la composante connexe de strates chéries autour d'elle ; il devient le
#                 contexte interne c = clip(m / m*, 0, 1), même formule s = c·[ν + (1 − ν)·m]. Dès qu'un
#                 îlot revient dans l'entrée, l'extérieur reprend la main.
#   porte       : « pouvoir y penser maintenant » : pendant le rappel, le bien-être lissé (τ) ; sous floor,
#                 le souvenir est reposé (réfractaire) et m n'est pas touché : ce à quoi on tient ne vaut pas
#                 moins parce qu'on ne peut pas le porter aujourd'hui. Le rappel ne réécrit jamais m.
# Sans îlot dans l'entrée, m reste nul, rien n'est chéri, rien n'est rappelé : tout est inerte.

def attention_saliency_parts(In_t: np.ndarray, u_prev: Optional[np.ndarray], saliency_scale: float = 0.5,
                             novelty_scale: float = 2.0):
    """Les deux facteurs de la saillance, séparés : contexte c (l'entrée relative à sa médiane) et nouveauté ν."""
    I = np.asarray(In_t, dtype=float)
    c = np.clip((I - float(np.median(I))) / max(saliency_scale, 1e-9), 0.0, 1.0)
    nu = np.ones_like(c)
    if u_prev is not None:
        u = np.asarray(u_prev, dtype=float)
        if np.all(np.isfinite(u)):
            nu = np.clip((u / max(float(np.median(u)), 1e-9) - 1.0) / max(novelty_scale, 1e-9), 0.0, 1.0)
    return c, nu


def init_cherished_state(N: int) -> Dict[str, Any]:
    """L'état de la mémoire des moments chéris : m, signatures, silence, rappel, porte."""
    return {'m': np.zeros(int(N)), 'm_long': np.zeros(int(N)), 'sig': np.full((int(N), 2), np.nan), 'g': None, 'I_bar': None, 'ctx': np.zeros(int(N), dtype=bool), 'ctx_run': np.zeros(int(N)), 'w_ref': None,
            'dream_center': None, 'rloc_bar': None, 'hold_comp': None, 'hold_until': -np.inf, 'tour_t': 0.0,
            'interne': np.zeros(int(N), dtype=bool), 'soi': np.zeros(int(N)), 'q_soi': np.zeros(int(N)), 'q_monde': np.zeros(int(N)),
            'u_short': None, 'u_long': None, 'quiet': False, 'ratio': float('nan'),
            'refract_until': np.full(int(N), -np.inf), 'gate': None, 'gate_center': None,
            'recall_center': None, 'recall_res': float('nan'), 'recall_comp': None}


def cherished_update_state_signature(st: Dict[str, Any], g_raw: np.ndarray, dt: float, tau_sig: float) -> np.ndarray:
    """L'état présent du soi, lissé sur tau_sig (composantes manquantes : on garde l'ancienne)."""
    g_raw = np.asarray(g_raw, dtype=float)
    if st['g'] is None:
        st['g'] = g_raw.copy()
    else:
        k = min(1.0, dt / max(float(tau_sig), dt))
        upd = st['g'] + k * (g_raw - st['g'])
        st['g'] = np.where(np.isnan(upd), np.where(np.isnan(st['g']), g_raw, st['g']), upd)
    return st['g']


def cherished_context(st: Dict[str, Any], In_t: np.ndarray, dt: float, tau_c: float = 5.0,
                      saliency_scale: float = 0.5, threshold: float = 0.5, seuil_relatif: float = 0.0) -> np.ndarray:
    """
    Ce qui RESTE dans l'entrée : Iₙ lissé sur tau_c, relatif à sa médiane, au-dessus de threshold.
    C'est le contexte que l'attachement apprend et qui fait taire le silence. Un bruit blanc, même
    fort, ne reste pas (in situ, 25/09 : le bruit d'effort désignait des îlots partout et défaisait
    m ; un contexte est ce qui persiste, pas ce qui arrive à chaque pas). La saillance instantanée
    du geste (attention_saliency) n'est pas touchée.
    """
    I = np.asarray(In_t, dtype=float)
    if st['I_bar'] is None or len(st['I_bar']) != len(I):
        st['I_bar'] = I.copy(); st['ctx_run'] = np.zeros(len(I))
    else:
        k = min(1.0, dt / max(float(tau_c), dt)); st['I_bar'] = st['I_bar'] + k * (I - st['I_bar'])
    c_bar = np.clip((st['I_bar'] - float(np.median(st['I_bar']))) / max(saliency_scale, 1e-9), 0.0, 1.0)
    above = c_bar > float(threshold)
    if float(seuil_relatif) > 0.0:
        # (17/12, avec Andréa) le seuil RELATIF : au-dessus de la médiane d'au moins `seuil_relatif` écarts-types de l'entrée lissée,
        # en plus du seuil absolu (hybride : max des deux). Le seuil absolu seul confond « fort » et « qui reste » dès que le pont monte
        # (à l'échelle 1, 98 % des strates chéries) ; relatif, l'îlot garde la même rareté à toute échelle. À 0,25 il ne retire que
        # les îlots faibles par rapport au moment (10 % à s = 1,5) et n'en ajoute aucun. 0 = éteint (comportement d'avant, au bit près).
        above = above & ((st['I_bar'] - float(np.median(st['I_bar']))) > float(seuil_relatif) * float(np.std(st['I_bar'])))
    # (28/09) ce qui reste, vraiment : au-dessus du seuil depuis au moins tau_c. Un bruit de passage sur l'entrée lissée
    # franchit le seuil quelques pas ; il ne reste pas, donc il ne désigne rien, ne réclame rien et ne fait pas taire le silence.
    st['ctx_run'] = np.where(above, st['ctx_run'] + dt, 0.0)
    st['ctx'] = st['ctx_run'] >= float(tau_c)                                # ce que l'attachement apprend, ce que le monde réclame
    st['ctx_now'] = above                                                     # ce qui fait taire le silence et arrête un rappel : dès que ça dépasse
    return st['ctx']


def cherished_wellbeing_ref(st: Dict[str, Any], w: Optional[float], dt: float, tau_ref: float = 40.0) -> Optional[float]:
    """Le bien-être HABITUEL : w lissé sur tau_ref, à chaque pas, contexte ou pas (comme « habituel » pour le silence)."""
    if w is None or not np.isfinite(w):
        return st['w_ref']
    k = min(1.0, dt / max(float(tau_ref), dt))
    st['w_ref'] = float(w) if st['w_ref'] is None else st['w_ref'] + k * (float(w) - st['w_ref'])
    return st['w_ref']


def cherished_target(w: float, w_ref: Optional[float], mode: str = 'niveau') -> float:
    """
    Ce vers quoi m tend pendant la présence.
      'niveau'      : w. Ce qui était là quand j'allais bien.
      'soulagement' : clip(w + (w − w_habituel), 0, 1). Ce qui était là quand j'allais bien, ET quand j'allais
                      mieux que d'habitude, même si ça allait encore mal (Andréa, 25/09 : le soutien dans un moment
                      difficile n'est pas terni par le moment). Le calme reste chéri comme avant ; ce qui accompagne
                      une dégradation l'est moins. Toujours une association avec l'état du soi, jamais une causalité.
    """
    if mode == 'soulagement' and w_ref is not None:
        return float(np.clip(float(w) + (float(w) - float(w_ref)), 0.0, 1.0))
    return float(w)


def cherished_m_read(st: Dict[str, Any]) -> np.ndarray:
    """Ce que le rappel LIT (14/11, décision d'Andréa : « le long rappelable tout court ») : la plus haute des deux traces,
    m (ce que le lieu vaut maintenant, τ_m) et m_long (ce qu'il a valu longtemps, τ_long). Sans trace lente, c'est m."""
    ml = st.get('m_long')
    return st['m'] if ml is None else np.maximum(st['m'], ml)


def cherished_attach(st: Dict[str, Any], on: np.ndarray, w: Optional[float], dt: float, tau_m: float,
                     tau_sig: float, mode: str = 'soulagement', interne: bool = False, weight: float = 1.0,
                     tau_long: Optional[float] = None, long_monte: bool = True, plafond: Optional[float] = None) -> None:
    """
    L'attachement : sur les strates du contexte qui reste (`on`), mₙ → cible(w) (τ_m) et sigₙ → g (τ_sig).
    `plafond` (18/12, avec Andréa) : la cible ne peut pas dépasser cette valeur. Pour le rêve : le lieu le plus cher que le MONDE
    lui a donné (max de (1 − soi) × m lu) ; le rêve accompagne la vie, il ne la devance pas, et il ne compense pas un monde pauvre.
    `interne` (28/09) : ces strates sont apprises depuis un motif du substrat. Depuis le soir du 28/09 (Andréa :
    « un peu des deux, soi et monde à la fois »), ce n'est plus une marque mais un DEGRÉ de soi, st['soi'] ∈ [0, 1],
    qui monte (vers 1) quand le soi y apprend et descend (vers 0) quand le monde y apprend, à la vitesse de m ;
    `tau_long` (14/11) : une SECONDE trace, m_long, suit la même cible à une vitesse lente ; elle garde ce qui a accompagné
    longtemps (observé sur meme_lieu / meme_lieu_long : une histoire de 60 u.t. ne s'y inscrit pas, une de 180 traverse une
    mauvaise histoire au-dessus du seuil, quelle que soit τ_long entre 60 et 200). Ni « fort » ni « premier » : la durée.
    Le rappel lit la plus haute des deux (`cherished_m_read`). None : pas de trace lente. `long_monte` (14/11, nuit, décidé
    avec Andréa, allumé par défaut) : la trace lente ne fait que MONTER (elle n'apprend que si la cible la dépasse) ; le monde
    qui se gâte au même endroit n'écrit que sur le court (« le Compagnon reste » ; l'extinction n'efface pas, Bouton). τ_long
    ne veut alors dire qu'une chose : combien de temps il faut pour s'inscrire. False : la forme symétrique, qui s'use.
    st['interne'] en est la lecture majoritaire (> 0.5). `weight` (0–1) module la vitesse d'apprentissage : un scalaire,
    ou un vecteur (N) lu strate par strate (07/10, lecture de Gepetto : un lieu mêlé vécu par le soi apprend sur chaque
    strate à la mesure de SON degré, et une strate que seul le monde a vécue n'est pas réécrite par le rêve).
    """
    if w is None or not np.isfinite(w):
        return
    on = np.asarray(on, dtype=bool)
    if not on.any():
        return
    wgt = np.asarray(weight, dtype=float); wgt = wgt[on] if wgt.ndim == 1 else float(wgt)
    k_m = min(1.0, dt / max(float(tau_m), dt)) * wgt; k_s = min(1.0, dt / max(float(tau_sig), dt)) * (wgt if np.ndim(wgt) else 1.0)
    if 'soi' in st:
        # le degré de soi = la part du soi dans ce qui a été vécu là : deux traces (soi, monde) lissées à la vitesse de m,
        # et soi = trace_soi / (trace_soi + trace_monde). Une strate que seul le soi a apprise est à soi dès le premier pas ;
        # le monde qui s'y installe la reprend peu à peu ; à deux, elle est moitié-moitié.
        q_on, q_off = ('q_soi', 'q_monde') if interne else ('q_monde', 'q_soi')
        st[q_on][on] += k_m * (1.0 - st[q_on][on]); st[q_off][on] += k_m * (0.0 - st[q_off][on])
        tot = st['q_soi'] + st['q_monde']
        st['soi'] = np.where(tot > 1e-12, st['q_soi'] / np.maximum(tot, 1e-12), 0.0); st['interne'] = st['soi'] > 0.5
    _cible = cherished_target(float(w), st.get('w_ref'), mode)
    if plafond is not None: _cible = min(_cible, float(plafond))
    st['m'][on] += k_m * (_cible - st['m'][on])
    if tau_long is not None and 'm_long' in st:
        k_l = min(1.0, dt / max(float(tau_long), dt)) * wgt
        d_l = _cible - st['m_long'][on]
        if long_monte: d_l = np.maximum(d_l, 0.0)
        st['m_long'][on] += k_l * d_l
    if st['g'] is not None and np.all(np.isfinite(st['g'])):
        cur = st['sig'][on]
        fresh = np.isnan(cur).any(axis=1)
        cur[fresh] = st['g']
        cur[~fresh] += (k_s[~fresh][:, None] if np.ndim(k_s) else k_s) * (st['g'] - cur[~fresh])
        st['sig'][on] = cur


def cherished_silence(st: Dict[str, Any], u_prev: Optional[np.ndarray], external: bool, dt: float,
                      tau_short: float = 5.0, tau_long: float = 40.0, enter: float = 0.9, exit: float = 1.1) -> bool:
    """Le silence : surprise du chœur (court) sous son habituel (long), avec hystérésis ; jamais si l'entrée désigne un îlot."""
    if u_prev is None or not np.all(np.isfinite(np.asarray(u_prev, dtype=float))):
        st['quiet'] = False; st['ratio'] = float('nan'); return False
    um = float(np.mean(u_prev))
    ks = min(1.0, dt / max(float(tau_short), dt)); kl = min(1.0, dt / max(float(tau_long), dt))
    st['u_short'] = um if st['u_short'] is None else st['u_short'] + ks * (um - st['u_short'])
    st['u_long'] = um if st['u_long'] is None else st['u_long'] + kl * (um - st['u_long'])
    ratio = st['u_short'] / max(st['u_long'], 1e-12); st['ratio'] = float(ratio)
    if external:
        st['quiet'] = False
    elif not st['quiet'] and ratio < float(enter):
        st['quiet'] = True
    elif st['quiet'] and ratio > float(exit):
        st['quiet'] = False
    return bool(st['quiet'])


def init_reconnaissance_state(N: int) -> Dict[str, Any]:
    """(10/12) L'état de la reconnaissance, en LECTURE SEULE : la scène présente (ce qui reste de l'entrée, relief lent), l'épisode
    en cours (la scène pesée par ce que la boucle vient de creuser), le souvenir (les épisodes consolidés aux silences tenus)."""
    N = int(N)
    return {'scene': np.zeros(N), 'episode': np.zeros(N), 'episode_poids': 0.0, 'souvenir': np.zeros(N), 'souvenir_poids': 0.0,
            'silence_tenu': 0.0, 'valeur': float('nan')}


def cherished_reconnaissance(st: Dict[str, Any], In_t: np.ndarray, dm: np.ndarray, quiet: bool, dt: float,
                             tau_scene: float = 40.0, tenue_silence: float = 20.0, tau_consolide: float = 10.0,
                             corr_pleine: float = 0.5, poids: str = 'cheri') -> float:
    """(10/12) Entend-elle à nouveau ce qu'elle a chéri ? Une lecture, rien d'autre : rien de ce qui est calculé ici n'entre
    dans m, m_long, le silence, le rappel, le rêve ni les oscillateurs.

    La SCÈNE est le relief de l'entrée (I moins sa médiane : qui reçoit plus que les autres) moyenné sur `tau_scene` : non plus
    « qui dépasse en ce moment » (les îlots, τ_c) mais « qui est resté haut depuis une minute » : de quoi ça parle, pas quels mots.
    L'ÉPISODE n'écrit la scène qu'au prorata de ce que la boucle vient de creuser (`dm` : les accroissements de m et de m_long à
    ce pas) : ce qui n'est pas chéri ne laisse pas de souvenir, et attachement éteint, rien n'est jamais reconnu.
    Quand le silence propre de la boucle tient `tenue_silence`, l'épisode se CONSOLIDE dans le souvenir (τ_consolide) et la
    scène se vide au même rythme : elle lâche, doucement, ce qu'elle a rangé.
    La LECTURE est la corrélation (centrée) de la scène présente au souvenir, pleine dès `corr_pleine` ; 0 en silence ou sans
    souvenir.
    `poids` : 'cheri' (défaut) pèse l'épisode par ce que la boucle creuse ; 'uniforme' l'écrit à égalité dès que le monde parle :
    le témoin qui dit si la boucle CHOISIT ce qu'elle retient ou si elle n'est qu'une porte. Idée reprise d'une des cinq propositions lues le 10/12 (celle qui part de la trace de m, pas de l'entrée)."""
    x = np.asarray(In_t, dtype=float); x = x - float(np.median(x))
    st['scene'] += min(1.0, dt / max(float(tau_scene), dt)) * (x - st['scene'])
    g = float(np.sum(np.maximum(np.asarray(dm, dtype=float), 0.0)))
    if poids == 'uniforme':                                   # (10/12, témoin) l'épisode s'écrit à égalité dès que le monde parle : la boucle ne choisit plus
        g = 1.0 if float(np.max(np.abs(x))) > 0.0 else 0.0
    if g > 0.0:
        st['episode'] += g * x; st['episode_poids'] += g
    st['silence_tenu'] = st['silence_tenu'] + dt if quiet else 0.0
    if st['silence_tenu'] >= float(tenue_silence):
        a = min(1.0, dt / max(float(tau_consolide), dt))
        if st['episode_poids'] > 0.0:
            st['souvenir'] += a * st['episode']; st['souvenir_poids'] += a * st['episode_poids']
            st['episode'] -= a * st['episode']; st['episode_poids'] -= a * st['episode_poids']
        st['scene'] -= a * st['scene']
    if quiet or st['souvenir_poids'] <= 0.0:
        st['valeur'] = 0.0
        return st['valeur']
    a_ = st['scene'] - float(np.mean(st['scene'])); b_ = st['souvenir'] - float(np.mean(st['souvenir']))
    den = float(np.linalg.norm(a_) * np.linalg.norm(b_))
    c = float(a_ @ b_) / den if den > 1e-300 else 0.0
    st['valeur'] = float(np.clip(c / max(float(corr_pleine), 1e-9), 0.0, 1.0))
    return st['valeur']


def init_liens_state(N: int) -> Dict[str, Any]:
    """(20/12) Les LIENS entre lieux, en lecture seule : ce qui a été creusé dans le même épisode (entre deux silences tenus) est lié.
    `lien` (N × N, symétrique) ne fait que monter, comme m_long : ce qui a été vécu ensemble reste lié (Andréa : « les liens sont une
    forme de compagnon »). `episode` : ce que m et m_long ont creusé depuis le dernier silence tenu. `famille` : la famille de chaque
    strate (−1 : aucune), recalculée à chaque consolidation."""
    N = int(N)
    return {'lien': np.zeros((N, N)), 'episode': np.zeros(N), 'silence_tenu': 0.0, 'famille': np.full(N, -1.0), 'n_liens': 0.0, 'n_familles': 0.0}


def liens_familles(L: np.ndarray, proportion: float = 0.3, cohesion: float = 0.5) -> np.ndarray:
    """Les familles : un lien est rappelable à `proportion` du lien le plus fort ; une strate rejoint une famille si elle est liée à au
    moins `cohesion` de ses membres (une famille, pas une chaîne : « ce n'est pas parce qu'il y a un lien avec un membre qu'il faut
    forcer le lien avec le tout », Andréa, 19/12). Strates prises par degré décroissant ; −1 pour celles qui n'ont aucun lien rappelable."""
    N = L.shape[0]; fam = np.full(N, -1.0); Lm = float(L.max())
    if Lm <= 0.0:
        return fam
    # (20/12, midi) rappelable LOCALEMENT : un lien compte s'il est, pour CHACUNE des deux strates, parmi ses plus forts (≥ `proportion`
    # de son propre lien le plus fort). Relatif au lien le plus fort du monde entier, la famille d'un texte s'effaçait dès qu'un second
    # texte doublait le maximum sur les strates partagées (A puis D : la famille de A disparaissait) ; local, chaque texte garde la sienne.
    rmax = L.max(1, keepdims=True)
    R = (L >= proportion * rmax) & (L >= proportion * rmax.T) & (L > 0.0); np.fill_diagonal(R, False)
    deg = R.sum(1); ordre = [int(i) for i in np.argsort(-deg) if deg[i] > 0]
    familles: list = []
    for i in ordre:
        placee = False
        for k, membres in enumerate(familles):
            if np.mean([R[i, j] for j in membres]) >= cohesion:
                membres.append(i); fam[i] = k; placee = True; break
        if not placee:
            familles.append([i]); fam[i] = len(familles) - 1
    # une famille d'une seule strate n'en est pas une : elle n'a personne avec qui être
    tailles = {k: len(m) for k, m in enumerate(familles)}
    for i in range(N):
        if fam[i] >= 0 and tailles[int(fam[i])] < 2: fam[i] = -1.0
    # renuméroter dans l'ordre
    vus = {}; out = np.full(N, -1.0)
    for i in range(N):
        if fam[i] >= 0:
            k = int(fam[i]); vus.setdefault(k, len(vus)); out[i] = vus[k]
    return out


def liens_step(st: Dict[str, Any], dm: np.ndarray, quiet: bool, dt: float, tenue_silence: float = 20.0,
               proportion: float = 0.3, cohesion: float = 0.5) -> None:
    """Un pas des liens : l'épisode accumule ce qui se creuse ; au silence tenu, l'épisode normalisé lie toutes ses paires, et les
    familles sont relues. Lecture seule : rien d'autre ne lit `lien`."""
    g = np.maximum(np.asarray(dm, dtype=float), 0.0)
    st['episode'] += g
    st['silence_tenu'] = st['silence_tenu'] + dt if quiet else 0.0
    if st['silence_tenu'] >= float(tenue_silence):
        n = float(np.linalg.norm(st['episode']))
        if n > 1e-12:
            e = st['episode'] / n; st['lien'] += np.outer(e, e); np.fill_diagonal(st['lien'], 0.0)
            st['famille'] = liens_familles(st['lien'], proportion, cohesion)
            _rm = st['lien'].max(1, keepdims=True); st['n_liens'] = float(np.triu((st['lien'] >= proportion * _rm) & (st['lien'] >= proportion * _rm.T) & (st['lien'] > 0.0), 1).sum())
            st['n_familles'] = float(st['famille'].max() + 1) if (st['famille'] >= 0).any() else 0.0
        st['episode'] = np.zeros_like(st['episode']); st['silence_tenu'] = 0.0   # un épisode consolidé est clos ; le silence qui continue n'en ouvre pas un autre tant que rien ne se creuse


def cherished_recall(st: Dict[str, Any], t: float, m_min: float = 0.3, res_min: float = 0.2,
                     sig_width=(0.2, 0.1)) -> Optional[np.ndarray]:
    """
    Le souvenir que le présent appelle. Renvoie le contexte interne c (N) ou None. Remplit
    st['recall_center'], st['recall_res'], st['recall_comp'].
    """
    m = cherished_m_read(st); N = len(m)
    ok = (m >= float(m_min)) & (st['refract_until'] <= float(t))
    st['recall_center'] = None; st['recall_res'] = float('nan'); st['recall_comp'] = None; st['recall_appel'] = float('nan')
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    res = np.zeros(len(idx)); have = np.zeros(len(idx), dtype=bool)
    if st['g'] is not None and np.all(np.isfinite(st['g'])):
        wdt = np.asarray(sig_width, dtype=float)
        for i, n in enumerate(idx):
            gk = st['sig'][n]
            if np.all(np.isfinite(gk)):
                z = (st['g'] - gk) / (wdt * np.abs(gk) + 1e-9)
                res[i] = float(np.exp(-0.5 * float(np.sum(z ** 2)))); have[i] = True
    if have.any() and float(res[have].max()) >= float(res_min):
        score = np.where(have, res * m[idx], -1.0); st['recall_appel'] = 1.0            # le présent appelle (2 : visite du tour du rêve, 3 : substrat ; posés par cherished_tour / cherished_dream_substrate)
    else:
        score = m[idx].copy(); st['recall_appel'] = 0.0                                  # rien ne ressemble : le plus chéri
    ties = np.flatnonzero(np.isclose(score, score.max(), rtol=1e-9, atol=1e-12))            # un îlot apprend le même m partout :
    i_best = int(ties[len(ties) // 2]); res_best = float(res[i_best]) if have[i_best] else float('nan')   # au milieu des ex æquo
    n_star = int(idx[i_best])
    lo = n_star
    while lo - 1 >= 0 and ok[lo - 1]:
        lo -= 1
    hi = n_star
    while hi + 1 < N and ok[hi + 1]:
        hi += 1
    comp = np.arange(lo, hi + 1)
    c = np.zeros(N); c[comp] = np.clip(m[comp] / max(float(m[n_star]), 1e-9), 0.0, 1.0)
    st['recall_center'] = n_star; st['recall_res'] = res_best; st['recall_comp'] = comp
    return c


def cherished_tour(st: Dict[str, Any], t: float, dt: float, dwell: float = 10.0, m_min: float = 0.3, res_min: float = 0.2,
                   sig_width=(0.2, 0.1), tau: Optional[float] = None):
    """
    RÊVER, la seule forme gardée (28/09, Andréa : « par bribes ») : en silence, le système passe par TOUS ses lieux
    chéris, souvenirs du monde et parts de soi sans distinction, celui que le présent appelle en premier, puis les
    autres par m décroissant, puis un tour au substrat, et il recommence. Chaque visite dure `dwell` u.t.
    Renvoie (k, comps, c) : l'indice du tour, la liste ordonnée des composantes chéries (m ≥ m_min, non réfractaires)
    et le contexte interne du lieu visité (None quand k == len(comps) : le tour du substrat). Le tour compte le temps
    de SILENCE accumulé (st['tour_t'], 07/10, lecture de Gepetto) : une visite interrompue par le monde reprend où elle
    en était, et des silences hachés plus courts que `dwell` finissent quand même par donner son tour à chacun ; avant,
    le compteur repartait de zéro à chaque silence et revenait toujours sur le premier lieu. Deux lieux ou dix, c'est
    le même tour, seulement plus long : ce qui distingue le monde du soi n'est pas ici, c'est le degré de chaque lieu.
    `tau` (07/10, « ne rêver que du présent ») : `dwell` devient un MAXIMUM. Un lieu a sa chance le temps d'un lissage de
    la cohérence (tau, la constante qui existe déjà : observé, un lieu visité devient présent dans les 5 premières u.t.
    quand il le devient) ; passé ce temps, s'il n'est pas présent (`cherished_self_present`), la visite s'arrête et le
    tour passe au suivant. Une visite vide ne dure plus dix unités. Le substrat garde sa place dans le tour.
    Décision d'Andréa (07/10, soir) : ceci ne vaut que pour ce qui vient du substrat, les lieux À SOI (degré > 0.5, le
    seuil qui distingue déjà l'état 9 de l'état 6) ; un souvenir du MONDE est absent par nature, c'est le geste qui le
    fait revenir, et il garde son temps plein. Considérer l'absent reste le sens de cette mémoire.
    """
    c1 = cherished_recall(st, t, m_min, res_min, sig_width)
    comps = []
    if c1 is not None:
        comps.append(st['recall_comp'])
        m = cherished_m_read(st)
        ok = (m >= float(m_min)) & (st['refract_until'] <= float(t)); ok[st['recall_comp']] = False
        others = [comp for comp in attention_islands(ok.astype(float), 0.5)]
        comps = [comps[0]] + sorted(others, key=lambda c_: -float(m[c_].mean()))
    st['tour_t'] = float(st.get('tour_t', 0.0)) + float(dt)
    dw = max(float(dwell), 1e-9); slot = int(st['tour_t'] // dw); k = slot % (len(comps) + 1)
    if (k < len(comps) and tau is not None and (st['tour_t'] - slot * dw) >= float(tau)
            and float(st['soi'][comps[k]].mean()) > 0.5 and not cherished_self_present(st, comps[k])):
        st['tour_t'] = (slot + 1) * dw; slot += 1; k = slot % (len(comps) + 1)          # un lieu à soi qui n'est pas là : on passe au suivant
    if k < len(comps):
        comp = comps[k]; m = cherished_m_read(st); n_star = int(comp[len(comp) // 2])
        c = np.zeros(len(m)); c[comp] = np.clip(m[comp] / max(float(m[comp].max()), 1e-9), 0.0, 1.0)
        st['recall_comp'] = comp; st['recall_center'] = n_star
        if k > 0: st['recall_res'] = float('nan'); st['recall_appel'] = 2.0                # (14/11, lecture de Codex) visite du tour : ni appelé, ni repli
        return k, comps, c
    st['recall_comp'] = None; st['recall_center'] = None; st['recall_res'] = float('nan'); st['recall_appel'] = float('nan')
    return k, comps, None


def cherished_update_rloc(st: Dict[str, Any], rloc: np.ndarray, dt: float, tau: float = 5.0) -> np.ndarray:
    """La cohérence locale lissée sur tau, à chaque pas : ce que le substrat produit et qui reste."""
    r = np.asarray(rloc, dtype=float)
    if st.get('rloc_bar') is None or len(st['rloc_bar']) != len(r):
        st['rloc_bar'] = r.copy()
    else:
        k = min(1.0, dt / max(float(tau), dt)); st['rloc_bar'] = st['rloc_bar'] + k * (r - st['rloc_bar'])
    return st['rloc_bar']


def cherished_self_present(st: Dict[str, Any], comp: Optional[np.ndarray]) -> bool:
    """
    (28/09) Une part de soi n'est PRÉSENTE que quand sa cohérence reste : la cohérence lissée de sa région dépasse la
    médiane du chœur d'au moins la moitié de l'écart (le critère même par lequel le substrat la propose). Sinon, la
    rappeler n'est pas la vivre, et m ne bouge pas. Symétrique du monde : présent quand son entrée reste.
    """
    rb = st.get('rloc_bar')
    if rb is None or comp is None or len(comp) == 0:
        return False
    med = float(np.median(rb)); spread = float(np.std(rb))
    return bool(spread > 1e-9 and float(np.mean(rb[comp])) > med + 0.5 * spread)


def cherished_dream_substrate(st: Dict[str, Any], rloc: np.ndarray, dt: float, tau: float = 5.0,
                              min_size: int = 3, t: float = 0.0, dwell: float = 0.0) -> Optional[np.ndarray]:
    """
    RÊVER, seconde forme (26/09, Andréa : les motifs propres à la structure, eux aussi des rêves légitimes) :
    en silence, se poser sur ce que le substrat produit de lui-même : la plus grande région où la cohérence
    locale, lissée sur tau, dépasse la médiane du chœur d'au moins la moitié de son écart. Renvoie le contexte
    interne c (N) sur cette région (Rloc lissé, normalisé), None si rien ne se détache. Met st['dream_center'].
    """
    r = np.asarray(rloc, dtype=float)
    if st.get('rloc_bar') is None or len(st['rloc_bar']) != len(r):
        cherished_update_rloc(st, r, dt, tau)                                # (sinon : mis à jour à chaque pas par l'appelant)
    rb = st['rloc_bar']; med = float(np.median(rb)); spread = float(np.std(rb))
    # retenir un motif le temps qu'il s'installe (Andréa, 26/09) : la région choisie est tenue `dwell` u.t.
    if dwell > 0 and st.get('hold_comp') is not None and float(t) < float(st.get('hold_until', -np.inf)):
        comp = st['hold_comp']; c = np.zeros(len(r))
        c[comp] = np.clip((rb[comp] - med) / max(float(rb[comp].max() - med), 1e-9), 0.0, 1.0) if rb[comp].max() > med else 0.3
        st['dream_center'] = int(comp[len(comp) // 2]); st['recall_comp'] = comp; st['recall_center'] = st['dream_center']; st['recall_res'] = float('nan'); st['recall_appel'] = 3.0   # (14/11) le substrat
        return c
    st['dream_center'] = None; st['hold_comp'] = None
    if spread <= 1e-9:
        return None
    on = rb > med + 0.5 * spread
    comps = [c_ for c_ in attention_islands(on.astype(float), 0.5) if len(c_) >= int(min_size)]
    if not comps:
        return None
    comp = max(comps, key=len)
    c = np.zeros(len(r)); c[comp] = np.clip((rb[comp] - med) / max(float(rb[comp].max() - med), 1e-9), 0.0, 1.0)
    st['dream_center'] = int(comp[len(comp) // 2]); st['recall_comp'] = comp; st['recall_center'] = st['dream_center']; st['recall_res'] = float('nan'); st['recall_appel'] = 3.0
    if dwell > 0:
        st['hold_comp'] = comp; st['hold_until'] = float(t) + float(dwell)
    return c


def cherished_gate(st: Dict[str, Any], w: Optional[float], t: float, dt: float, tau: float = 5.0,
                   floor: float = 0.5, refractory: float = 30.0) -> bool:
    """
    La porte, pendant un rappel : le bien-être lissé (τ) ; sous floor, le souvenir (sa composante) est
    reposé pour `refractory` u.t. Renvoie True si le rappel est relâché. m n'est jamais touché.
    """
    comp = st.get('recall_comp')
    if comp is None or w is None or not np.isfinite(w):
        return False
    center = st.get('recall_center')
    if st['gate'] is None or st['gate_center'] != center:
        st['gate'] = float(w); st['gate_center'] = center
    else:
        k = min(1.0, dt / max(float(tau), dt)); st['gate'] += k * (float(w) - st['gate'])
    if st['gate'] < float(floor):
        st['refract_until'][comp] = float(t) + float(refractory)
        st['gate'] = None; st['gate_center'] = None
        st['recall_center'] = None; st['recall_res'] = float('nan'); st['recall_comp'] = None
        return True
    return False


# ============== SPIRALISATION ==============

def compute_r(t: float, phi: float, epsilon: float, omega: float, theta: float) -> float:
    """
    Calcule le ratio spiralé.
    
    r(t) = φ + ε · sin(2π·ω·t + θ)
    
    Args:
        t: temps actuel
        phi: nombre d'or
        epsilon: amplitude de variation
        omega: fréquence de modulation
        theta: phase initiale
    
    Returns:
        float: ratio spiralé
    """
    return phi + epsilon * np.sin(2 * np.pi * omega * t + theta)


def compute_C(t: float, phi_n_array: np.ndarray) -> float:
    """
    Calcule le coefficient d'accord spiralé selon FPS_Paper.
    
    C(t) = (1/(N-1)) · Σ cos(φₙ₊₁ - φₙ)
    
    Pour phases spiralantes (sans modulo), normalise les différences
    pour mesurer la cohérence locale plutôt que l'alignement absolu.
    
    Args:
        t: temps actuel
        phi_n_array: phases de toutes les strates (peuvent dépasser 2π)
    
    Returns:
        float: coefficient d'accord entre -1 et 1
    """
    N = len(phi_n_array)
    if N <= 1:
        return 1.0
    
    # Somme des cosinus entre phases adjacentes  
    cos_sum = 0.0
    for n in range(N - 1):
        # Différence de phase brute (peut être > 2π)
        phase_diff = phi_n_array[n + 1] - phi_n_array[n]
        
        # Pour phases spiralantes : mesurer cohérence locale
        # en normalisant la différence modulo 2π
        normalized_diff = ((phase_diff + np.pi) % (2 * np.pi)) - np.pi
        
        cos_sum += np.cos(normalized_diff)
    
    return cos_sum / (N - 1)


def compute_A(t: float, delta_fn_array: np.ndarray) -> float:
    """
    Calcule la modulation moyenne selon FPS Paper.
    
    A(t) = (1/N) · Σ Δfₙ(t)
    
    Args:
        t: temps actuel
        delta_fn_array: modulations de fréquence
    
    Returns:
        float: modulation moyenne
    """
    if len(delta_fn_array) == 0:
        return 0.0
    return np.mean(delta_fn_array)


def compute_A_spiral(t: float, C_t: float, A_t: float) -> float:
    """
    Calcule l'amplitude harmonisée.
    
    A_spiral(t) = C(t) · A(t)
    
    Args:
        t: temps actuel
        C_t: coefficient d'accord
        A_t: modulation moyenne
    
    Returns:
        float: amplitude spiralée
    """
    return C_t * A_t


# ============== SATURANTE ==============

def _saturante(x):
    """Saturante douce, plafond 1 (asymptote, jamais atteinte).
    Règle la CONCENTRATION de l'attention dans S(t) ; n'affecte pas la
    conservation d'énergie — la couche de recentrage renormalise à mean=1."""
    x = np.asarray(x, dtype=float)
    return x / (1.0 + x)


def _echelle_attention(err: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """
    Échelle d'attention recentrée à partir d'une erreur relative par strate.

    Gabarit PERCEPTION réutilisable : c'est la mécanique commune à tous les
    filtres FPS (S(t) aujourd'hui ; innovation, résilience, fluidité… demain).
    Seul change ce qui entre dans `err` — l'inverse du score de la métrique
    concernée, par strate. La fonction, elle, ne change pas.

    Deux couches :
      2. Poids BORNÉ [0.1, 1] : poids_n = 0.1 + 0.9·saturante(err_n / échelle),
         échelle = max(médiane(err), eps) — seuil ADAPTATIF robuste ("combien
         de fois plus loin que la norme du groupe à cet instant"). Le plafond 1
         empêche une strate très éloignée de manger toute la lumière ; le
         plancher 0.1 garantit que personne n'est jamais réduit au silence.
      3. Recentrage sur 1 : echelle_n = poids_n / moyenne(poids). La moyenne
         des poids devient exactement 1 → REDISTRIBUTION d'attention à énergie
         conservée, ni amplification ni atténuation.

    Args:
        err: erreur relative par strate (≥ 0), shape (N,)
        eps: plancher numérique (évite la division par une médiane ~0)

    Returns:
        np.ndarray (N,) : échelle d'attention, de moyenne 1.
    """
    err = np.asarray(err, dtype=float)
    echelle = max(float(np.median(err)), eps)
    poids = 0.1 + 0.9 * _saturante(err / echelle)
    return poids / np.mean(poids)


# ============== SIGNAL GLOBAL ==============

def compute_S(t: float, An_array: np.ndarray, fn_array: np.ndarray, 
              phi_n_array: np.ndarray, phase_inst, config: Dict, gamma_n_t: np.ndarray = None) -> float:
    """
    Calcule les filtres perceptifs du système selon le Notebook.
    
    Args:
        t: temps actuel
        An_array: amplitudes
        fn_array: fréquences
        phi_n_array: phases
        config: configuration (pour modes avancés)
        gamma_n_t: latence par strate pré-calculée (si None, recalculé en interne)
    
    Returns:
        float: signal global S(t)
    
    Filtre perceptif S(t) — agrégation pondérée de O(t) qui met en exergue
    les strates en peine, SANS jamais les désigner ni leur imposer de cible.

    Mode "simple" (neutre)   : S(t) = O(t), aucune loupe.
    Mode "extended"          : pondéré par l'erreur de régulation (ci-dessous).

    Principe (séparation perception / action) :
        S(t) appartient à la couche PERCEPTION. Elle ne corrige rien — elle
        attend simplement plus fort là où ça pèche. Les outils d'ACTION
        (γₙ, G_adaptive_aware) n'ont donc rien à faire ici : ils vivent dans
        le feedback. S(t) ne porte qu'une PONDÉRATION, jamais une correction.

    Mécanique — trois couches aux rôles indépendants :

    1. Erreur RELATIVE     err_n = |Eₙ − Oₙ| / Aₙ
       Divisée par l'amplitude : juste pour les grandes comme les petites
       strates (une grosse voix a de grosses erreurs sans être "en peine").

    2. Poids BORNÉ [0.1, 1]   poids_n = 0.1 + 0.9 · saturante(err_n / échelle)
       échelle = max(médiane(err), ε) : seuil ADAPTATIF — "combien de fois
       plus loin que la norme du groupe à cet instant" (médiane robuste).
       La saturante (plafond 1) empêche une strate très éloignée de manger
       toute la lumière ; le plancher 0.1 garantit que personne n'est jamais
       réduit au silence (on préserve les chemins discrets, anti-rigidité).

    3. Recentrage sur 1    echelle_n = poids_n / moyenne(poids)
       La moyenne des poids devient exactement 1 : S(t) garde la même
       intensité globale que O(t). Les métriques n'ont donc pas à zoomer /
       dézoomer — c'est une REDISTRIBUTION d'attention à énergie conservée,
       ni amplification ni atténuation.

    S(t) = Σₙ  Aₙ · sin(2π·∫fₙ·dt + φₙ) · echelle_n

    Ce qui remonte aux contrôleurs n'est qu'un SCORE GLOBAL calculé sur S(t) :
    ils ignorent que le signal est pondéré et quelles strates pèchent. En
    cherchant à "améliorer ce signal", ils soulagent naturellement là où ça
    pèse — sans cible imposée. Conditions de l'émergence, pas directive.

    Généralisation : les autres filtres (innovation, résilience, fluidité…)
    suivent EXACTEMENT ce gabarit. On change seulement ce qui entre dans err_n
    (l'inverse du score de la métrique concernée, par strate). Le choix du
    filtre actif se fait par un switch piloté par la métrique la plus en peine,
    mesurée sur O(t) — repère neutre.
    """
    mode = config.get('system', {}).get('signal_mode', 'simple')
    N = len(An_array)

    if mode == "simple":
        # S(t) = Σₙ  Aₙ · sin(2π·∫fₙ·dt + φₙ)
        S_t = 0.0
        for n in range(N):
            S_t += An_array[n] * np.sin(phase_inst[n])
        return S_t
    
    elif mode == "extended":
        # ================== CARTE DES PERCEPTIONS (lisibilité, 15/07) ==========
        # Tu cherches les filtres innovation/stabilite/fluidite/effort ? Ils
        # existent et passent TOUS par ICI — pas en branches de mode, mais en
        # POIDS injectés dans cette unique formule (une formule, six oreilles) :
        #   - les six déficits par strate : compute_perception_deficit (~l.1906)
        #   - le switch qui choisit et fabrique les poids : simulate.py (~l.600-655)
        #   - leur entrée unique dans S : perception_weights, quelques lignes plus bas
        # Pourquoi une seule formule ? La leçon des scoreurs dupliqués : six
        # branches divergeraient ; ici le contrat (bornes, plancher, énergie)
        # vit en UN endroit. 'erreur' = l'extended historique (échelle d'erreur
        # native) ; 'neutre' = poids uniformes = ΣOₙ, LE doublon de O(t), prouvé
        # exact au bit près. La docstring de _echelle_attention raconte le plan.
        # ========================================================================
        # S(t) = Σₙ Oₙ · echelle_n   (Oₙ = Aₙ·sin(phase_inst[n]))
        # 3 couches : err relative → poids borné [0.1,1] → recentrage sur 1.
        # γₙ et G ne vivent PLUS ici : S(t) ne porte qu'une pondération
        # à énergie conservée, jamais une correction.
        state   = config.get('state', [])
        history = config.get('history', [])
        if not state or len(state) != N:               # fallback prudent
            return compute_S(t, An_array, fn_array, phi_n_array, phase_inst,
                             {'system': {'signal_mode': 'simple'}})

        eps  = config.get('regulation', {}).get('epsilon_S', 1e-9)
        # UNIFICATION On (15/07 soir) : le On OFFICIEL du pas s'il est fourni
        # (celui de l'history), repli interne sinon — même vérité que le En.
        On_t = config.get('On_ext') if config.get('On_ext') is not None else \
            compute_On(t, state, An_array, fn_array, phi_n_array, phase_inst, config)
        # RÉORDONNANCEMENT (15/07/2026) : même vérité que compute_An — le Eₙ
        # officiel du pas s'il est fourni, repli interne sinon.
        En_t = config.get('En_ext') if config.get('En_ext') is not None else compute_En(t, state, history, config)

        # 1. erreur RELATIVE (juste entre grandes et petites strates)
        amp = np.maximum(np.abs(np.asarray(An_array, float)), eps)
        err = np.abs(np.asarray(En_t, float) - np.asarray(On_t, float)) / amp

        # 2-3. poids borné [0.1,1] + recentrage sur 1 (gabarit réutilisable)
        # FILTRES DE PERCEPTION (15/07/2026) : si simulate a fourni des poids
        # de perception (filtre stabilite/fluidite/innovation/effort gelés
        # entre deux évaluations du switch, ou neutre = uniformes), ils
        # remplacent l'échelle d'erreur. Sinon : chemin natif 'erreur'
        # strictement inchangé (continuité d'oracle).
        # Porte auto-protégée (15/07) : trois cas EXPLICITES, zéro ambiguïté.
        #  - clé ABSENTE  -> aucun système de perception configuré : chemin
        #    historique (échelle d'erreur native), continuité d'oracle.
        #  - 'erreur'     -> l'erreur est CHOISIE (par le switch ou en static) :
        #    échelle vivante recalculée à chaque pas (c'est sa nature).
        #  - tableau      -> poids d'un filtre (neutre/stabilite/fluidite/
        #    innovation/effort), gelés entre deux évaluations du switch.
        # Un None accidentel ne peut plus imposer l'erreur en silence.
        _pw = config.get('perception_weights', 'erreur')
        if _pw is None:
            # Fallback-NEUTRE (Andréa, 15/07) : si un None passe malgré la
            # sentinelle, on retombe sur le repos cohérent (poids uniformes,
            # S = ΣOₙ) — jamais sur une erreur imposée en silence.
            echelle_n = np.ones(N)
        elif isinstance(_pw, str):
            echelle_n = _echelle_attention(err, eps)   # 'erreur' choisie (ou clé absente)
        else:
            echelle_n = np.asarray(_pw, dtype=float)

        return float(np.sum(np.asarray(On_t, float) * echelle_n))
    
    else:
        # Par défaut, mode simple
        return compute_S(t, An_array, fn_array, phi_n_array, phase_inst, {'system': {'signal_mode': 'simple'}})


# ============== MÉTRIQUES GLOBALES ==============

def compute_E(t: float, signal_array: Union[np.ndarray, List[float]]) -> float:
    """
    Calcule l'énergie totale du système.
    
    E(t) = sqrt(Σₙ Aₙ²(t)) / sqrt(N)
    
    Représente l'énergie totale distribuée dans le système,
    utilisée pour évaluer la capacité du système à maintenir
    une activité cohérente.
    
    Args:
        t: temps actuel
        signal_array: amplitudes Aₙ(t) de chaque strate
    
    Returns:
        float: énergie totale normalisée
    """
    if len(signal_array) == 0:
        return 0.0
    
    # Convertir en array numpy si nécessaire
    amplitudes = np.asarray(signal_array)
    
    # Énergie comme norme L2 des amplitudes
    energy = np.sqrt(np.sum(np.square(amplitudes)))
    
    # Normaliser par sqrt(N) pour avoir une mesure comparable
    # indépendamment du nombre de strates
    N = len(amplitudes)
    if N > 0:
        energy = energy / np.sqrt(N)
    
    return energy


def compute_L(t: float, An_history: List[np.ndarray], dt: float = 0.1) -> int:
    """
    Calcule L(t) selon FPS_Paper.md : argmaxₙ |dAₙ(t)/dt|
    
    Retourne l'indice de la strate avec la variation d'amplitude maximale.
    "Latence maximale de variation d'une strate" - quelle strate change le plus vite.
    
    Args:
        t: temps actuel (pour compatibilité, pas utilisé dans cette version)
        An_history: historique des amplitudes [An(t-dt), An(t), ...]
        dt: pas de temps pour calcul dérivée
    
    Returns:
        int: indice de la strate avec |dAₙ/dt| maximal
    """
    if len(An_history) < 2:
        # Pas assez d'historique pour dérivée
        return 0
    
    # Derniers états pour calcul dérivée
    An_current = np.asarray(An_history[-1])  # An(t)
    An_previous = np.asarray(An_history[-2])  # An(t-dt)
    
    if len(An_current) == 0 or len(An_previous) == 0:
        return 0
    
    # Calcul dérivées : dAₙ/dt ≈ (An(t) - An(t-dt)) / dt
    derivatives = np.abs((An_current - An_previous) / dt)
    
    # Retourner indice de variation maximale
    return int(np.argmax(derivatives))


def compute_L_legacy(t: float, signal_array: Union[np.ndarray, List[float]]) -> int:
    """
    Version legacy de compute_L (pour compatibilité si besoin).
    
    Args:
        t: temps actuel
        signal_array: signaux ou amplitudes
    
    Returns:
        int: indice de la strate avec amplitude max
    """
    if len(signal_array) == 0:
        return 0
    
    # Indice de la strate dominante
    return int(np.argmax(np.abs(signal_array)))


# ============== FONCTIONS UTILITAIRES ==============

def update_state(state: List[Dict], An_t: np.ndarray, fn_t: np.ndarray,
                 phi_n_t: np.ndarray, gamma_n_t: np.ndarray, F_n_t_fn: np.ndarray, F_n_t_An: np.ndarray) -> List[Dict]:
    """
    Met à jour l'état complet du système.
    
    Args:
        state: état actuel
        An_t: amplitudes calculées
        fn_t: fréquences calculées
        phi_n_t: phases calculées
        gamma_n_t: latences calculées
        F_n_t: feedbacks calculés
    
    Returns:
        État mis à jour
    """
    N = len(state)
    
    for n in range(N):
        # Mise à jour des valeurs courantes
        state[n]['current_An'] = An_t[n] if n < len(An_t) else state[n].get('A0', 1.0)
        state[n]['current_fn'] = fn_t[n] if n < len(fn_t) else state[n].get('f0', 1.0)
        state[n]['current_phi'] = phi_n_t[n] if n < len(phi_n_t) else state[n].get('phi', 0.0)
        state[n]['current_gamma'] = gamma_n_t[n] if n < len(gamma_n_t) else 1.0
        state[n]['current_Fn_fn'] = F_n_t_fn[n] if n < len(F_n_t_fn) else 0.0
        state[n]['current_Fn_An'] = F_n_t_An[n] if n < len(F_n_t_An) else 0.0
        
        # NOUVEAU : Mise à jour des valeurs de base pour la prochaine itération
        # Ceci permet l'évolution temporelle du système
        # Adaptation progressive de A0 (activée — alignement notebook)
        adaptation_rate = 0.01
        min_amplitude = 0.1
        if 'current_An' in state[n] and state[n]['current_An'] != 0:
            new_A0 = state[n]['A0'] * (1 - adaptation_rate) + state[n]['current_An'] * adaptation_rate
            state[n]['A0'] = max(min_amplitude, new_A0)
        
        # Adaptation de f0 désactivée (volontaire — alignement notebook)
        # adaptation_rate = 0.005
        # state[n]['f0'] = state[n]['f0'] * (1 - adaptation_rate) + state[n]['current_fn'] * adaptation_rate
        
        # NOUVEAU : Mise à jour des phases si mode dynamique
        # if 'current_phi' in state[n]:
            # state[n]['phi'] = state[n]['current_phi']
    
    return state


# ============== TESTS ET VALIDATION ==============

if __name__ == "__main__":
    """
    Tests basiques pour valider les fonctions.
    """
    print("=== Tests du module dynamics.py ===\n")
    
    # Test 1: Fonction sigmoïde
    print("Test 1 - Sigmoïde:")
    x_test = np.linspace(-5, 5, 11)
    sigma_test = compute_sigma(x_test, k=2.0, x0=0.0)
    print(f"  σ(0) = {compute_sigma(0, 2.0, 0.0):.4f} (attendu: 0.5)")
    print(f"  σ(-∞) → {compute_sigma(-10, 2.0, 0.0):.4f} (attendu: ~0)")
    print(f"  σ(+∞) → {compute_sigma(10, 2.0, 0.0):.4f} (attendu: ~1)")
    
    # Test 2: Input contextuel
    print("\nTest 2 - Input contextuel:")
    pert_config = {'type': 'choc', 't0': 5.0, 'amplitude': 2.0}
    print(f"  Choc à t=5: {compute_In(5.0, pert_config)}")
    print(f"  Choc à t=6: {compute_In(6.0, pert_config)}")
    
    # Test 3: Latence
    print("\nTest 3 - Latence:")
    print(f"  γ(t) statique = {compute_gamma(50, mode='static')}")
    print(f"  γ(t=50) dynamique = {compute_gamma(50, mode='dynamic', T=100):.4f}")
    print(f"  γ(t=0) dynamique = {compute_gamma(0, mode='dynamic', T=100):.4f}")
    
    # Test 4: Ratio spiralé
    print("\nTest 4 - Ratio spiralé:")
    r_test = compute_r(0, phi=1.618, epsilon=0.05, omega=0.1, theta=0)
    print(f"  r(0) = {r_test:.4f}")
    
    print("\n✅ Module dynamics.py prêt à l'emploi!")

# ============================================================================
# FILTRES DE PERCEPTION S(t) (dernier chantier, spec 15/07/2026)
# Un gabarit (_echelle_attention), six déficits. Exergue au manque : chaque
# filtre amplifie les voix qui PÈCHENT sur sa dimension, la régulation résorbe
# sans savoir explicitement sur quoi elle agit (diversité des solutions).
# ============================================================================

def compute_perception_deficit(kind: str, On_win: np.ndarray, An_win: np.ndarray,
                               fn_win: np.ndarray, dt: float,
                               fn_long_win: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Déficit par strate pour un filtre de perception (entrée du gabarit).

    Args:
        kind: 'stabilite' | 'fluidite' | 'innovation' | 'effort'
              ('erreur' garde son chemin natif par pas ; 'neutre' = poids 1)
        On_win, An_win, fn_win: fenêtres (T_w, N) des dernières valeurs
        dt: pas de temps
        fn_long_win: fenêtre LONGUE (≥200, N) de fₙ pour 'innovation' (C_JS a
                     besoin de beaucoup de points) ; absente ou trop courte →
                     déficit nul (aucun verdict, aucun poids)

    Returns:
        np.ndarray (N,) de déficits >= 0 (le gabarit auto-normalise par la
        médiane du chœur : « combien de fois plus loin que la norme »)
    """
    N = On_win.shape[1]
    eps = 1e-9
    if kind == 'stabilite':
        return np.std(On_win, axis=0)
    if kind == 'effort':
        dA = np.abs(np.diff(An_win, axis=0)) / (np.abs(An_win[1:]) + eps)
        dF = np.abs(np.diff(fn_win, axis=0)) / (np.abs(fn_win[1:]) + eps)
        return (dA + dF).mean(axis=0)
    if kind == 'resilience':
        # Résilience-EXCURSION locale (métrique d'attention, New_Attention.md) :
        # profondeur d'excursion de la voix en unités de son PROPRE IQR fenêtré.
        # Signal de PONDÉRATION rapide par strate ; le verdict global de résilience
        # est le ralentissement critique (metrics.compute_resilience_csd).
        med = np.median(On_win, axis=0)
        q75, q25 = np.percentile(On_win, [75, 25], axis=0)
        iqr = np.maximum(q75 - q25, 1e-9)
        return np.abs(On_win[-1] - med) / iqr
    if kind == 'fluidite':
        # MÊME métrique que le score de référence (metrics.compute_fluidity =
        # jerk de l'enveloppe fₙ), par strate : déficit = 1 − fluidité.
        return np.array([1.0 - metrics.compute_fluidity(fn_win[:, n]) for n in range(N)])
    if kind == 'innovation':
        # MÊME métrique que le score de référence (metrics.compute_innovation_cjs,
        # complexité statistique C_JS de l'enveloppe fₙ), par strate, sur la
        # fenêtre LONGUE : déficit = metrics.innovation_deficit(C_JS_n).
        # NB (Attention.md) : lier n'enrichit pas — ce déficit informe la
        # saillance ; le geste « relâcher » reste à câbler.
        src_win = fn_long_win if fn_long_win is not None else fn_win
        return np.array([metrics.innovation_deficit(metrics.compute_innovation_cjs(src_win[:, n], dt))
                         for n in range(N)])
    raise ValueError(f"filtre de perception inconnu : {kind}")
