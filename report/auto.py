"""Deux agents de Q-learning (memoire 1) apprennent l'un contre l'autre. 30 graines par reglage."""
import numpy as np, pickle, sys
sys.path.insert(0, '..')          # prisonnier.py est dans le dossier parent
from multiprocessing import Pool
import prisonnier as pr
C, D = pr.C, pr.D
def etat(m, s, k): return tuple(zip(m[-k:], s[-k:]))
def valeur(Q, s, a): return Q.get((s, a), 0.0)
def choisir_action(Q, s, eps):
    if np.random.rand() < eps: return np.random.rand() < 0.5
    return valeur(Q, s, C) >= valeur(Q, s, D)
def mise_a_jour(Q, s, a, g, s2, alpha, gamma):
    cible = g + gamma * max(valeur(Q, s2, C), valeur(Q, s2, D))
    Q[(s, a)] = valeur(Q, s, a) + alpha * (cible - valeur(Q, s, a))
def une_experience(args):
    gamma, mode, graine = args
    np.random.seed(graine)
    Q1, Q2 = {}, {}; k, alpha = 1, 0.1
    for n in range(1000):
        eps = 0.1 if mode == 'constant' else max(0.01, 1 / np.sqrt(n + 1))
        m1, m2 = [], []
        for t in range(100):
            s1 = etat(m1, m2, k); s2 = etat(m2, m1, k)
            a = choisir_action(Q1, s1, eps); b = choisir_action(Q2, s2, eps)
            m1.append(a); m2.append(b)
            mise_a_jour(Q1, s1, a, pr.gain(a, b), etat(m1, m2, k), alpha, gamma)
            mise_a_jour(Q2, s2, b, pr.gain(b, a), etat(m2, m1, k), alpha, gamma)
    m1, m2 = [], []; tot = 0
    for t in range(50):
        a = choisir_action(Q1, etat(m1, m2, k), 0); b = choisir_action(Q2, etat(m2, m1, k), 0)
        m1.append(a); m2.append(b); tot += pr.gain(a, b) + pr.gain(b, a)
    pol = lambda Q: ''.join('C' if choisir_action(Q, ((x, y),), 0) else 'D' for x in (C, D) for y in (C, D))
    return gamma, mode, graine, (np.mean(m1) + np.mean(m2)) / 2, tot / 100, pol(Q1), pol(Q2)
if __name__ == '__main__':
    taches = [(g, m, s) for g in [0.5, 0.8, 0.9, 0.95] for m in ['constant', 'decroissant'] for s in range(30)]
    with Pool(4) as p: res = p.map(une_experience, taches)
    pickle.dump(res, open('auto.pkl', 'wb')); print('OK')
