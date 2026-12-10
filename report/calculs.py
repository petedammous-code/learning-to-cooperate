"""Execute le notebook complet (sans affichage) et sauvegarde toutes les donnees
necessaires aux figures du rapport dans donnees.pkl. Long (~5 min).
A lancer depuis le dossier Rapport :  python calculs.py  puis  python figures.py
(la bibliotheque axelrod doit etre installee pour la figure du tournoi de 1980)."""
import json, io, sys, pickle, contextlib, copy
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
plt.show = lambda *a, **k: plt.close('all')
import os
sys.path.insert(0, '..')          # prisonnier.py est dans le dossier parent
# Le notebook complet : on le cherche a ses emplacements possibles
for chemin in ['notebook_complet.ipynb', '../figures/BanditsRenforcement_ProjetFinal.ipynb', '../BanditsRenforcement_ProjetFinal.ipynb']:
    if os.path.exists(chemin): break
nb = json.load(open(chemin, encoding='utf-8'))
g = {'np': np, 'plt': plt}
D = {}
log = io.StringIO()
for c in nb['cells']:
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source'])
    if 'css_styling' in s: continue
    s = '\n'.join(l for l in s.split('\n') if not l.strip().startswith('%'))
    with contextlib.redirect_stdout(log):
        print('\n##### CELL:', s.strip().split('\n')[0][:70])
        exec(s, g)
    if 'TiragePiFeCi(0.6, 0.2, 0.2)' in s and 'for t in range(T)' in s:
        D['pfc_iid'] = dict(PropX=g['PropX'].copy(), GainX=g['GainX'].copy())
    if 'HistoriqueY' in s and 'for t in range(T)' in s:
        D['pfc_xy'] = dict(PropX=g['PropX'].copy(), PropY=g['PropY'].copy(), GainX=g['GainX'].copy())
    if 'def GainMoyen' in s:
        D['eps_opt'] = {k: np.array(g[k]) for k in ['ValeursEpsilon','moyennes','erreurs','ValeursEpsilonFin','moyennesFin','erreursFin']}
    if 'tournoi(TOUS_LES_ROBOTS' in s:
        D['tournoi'] = dict(noms=list(g['noms']), M=g['M'].copy(), train=list(g['ROBOTS_ENTRAINEMENT']))
    if 'valeurs_gamma = np.linspace' in s:
        D['gamma'] = dict(x=np.array(g['valeurs_gamma']), y=np.array(g['taux_moyens']))
    if 'courbes_train = np.zeros' in s:
        D['phase2'] = dict(x=np.array(g['abscisses']), train=g['courbes_train'].copy(), test=g['courbes_test'].copy())
    if 'res_train, res_test = [], []' in s:
        D['phase3'] = dict(noms=list(g['candidats']), train=list(g['res_train']), test=list(g['res_test']))
    if 'strategies_axelrod = axl.axelrod_first_strategies' in s:
        D['axelrod'] = copy.deepcopy(g.get('resultats'))
    sys.stderr.write('.'); sys.stderr.flush()
open('log_notebook.txt', 'w').write(log.getvalue())

pr = g['pr']; C, Dd = pr.C, pr.D
# --- bandit : trajectoires eps = 0.001 (meme graine que le notebook)
np.random.seed(1)
D['bandit_traj'] = np.array([g['TrajectoireEpsExploration'](0.6, 0.4, 5000, 0.001) for _ in range(10)])
# --- bandit : suites eps_i
np.random.seed(3)
D['suites'] = [np.array([g['TrajectoireEpsVariable'](0.4, 0.6, 1000, suite) for _ in range(8)]) for suite, nom in g['Suites']]
# --- bruit : exact + simulations
ve = np.linspace(0.01, 0.3, 30); np.random.seed(13); br = {}
for nom in ["Tit-for-tat", "Pavlov", "TFT genereux"]:
    exact = [g['gains_exacts'](g['VECTEURS'][nom], g['VECTEURS'][nom], e)[0] for e in ve]
    pts = []
    for e in [0.05, 0.1, 0.2, 0.3]:
        r = g['avec_erreurs'](g['TOUS_LES_ROBOTS'][nom], e)
        pts.append((e, g['partie'](r, r, T=20000)[2]))
    br[nom] = dict(exact=np.array(exact), pts=pts)
D['bruit'] = dict(e=ve, courbes=br)
# --- convergence de la table Q contre tit-for-tat (gamma = 0.9)
np.random.seed(16); Q = {}; rec = []
S0 = (); SCC = ((C, C),); SDC = ((Dd, C),)
for n in range(401):
    rec.append((n, g['valeur'](Q, S0, C), g['valeur'](Q, S0, Dd), g['valeur'](Q, SCC, C), g['valeur'](Q, SCC, Dd), g['valeur'](Q, SDC, C)))
    g['jouer_et_apprendre'](Q, pr.tit_for_tat, T=100, eps=0.1, alpha=0.1, gamma=0.9, k=1)
D['qconv'] = np.array(rec)
# --- deux agents Q qui apprennent l'un contre l'autre
def autoapprentissage(gamma, mode, nb_parties=1000, T=100, k=1, alpha=0.1):
    Q1, Q2 = {}, {}
    for n in range(nb_parties):
        eps = 0.1 if mode == 'constant' else max(0.01, 1 / np.sqrt(n + 1))
        m1, m2 = [], []
        for t in range(T):
            s1 = g['etat'](m1, m2, k); s2 = g['etat'](m2, m1, k)
            a = g['choisir_action'](Q1, s1, eps); b = g['choisir_action'](Q2, s2, eps)
            m1.append(a); m2.append(b)
            g['mise_a_jour'](Q1, s1, a, pr.gain(a, b), g['etat'](m1, m2, k), alpha, gamma)
            g['mise_a_jour'](Q2, s2, b, pr.gain(b, a), g['etat'](m2, m1, k), alpha, gamma)
    c1, c2, g1, g2 = g['partie'](g['agent_Q'](Q1, k), g['agent_Q'](Q2, k), T=50)
    pol = lambda Q: ''.join('C' if g['choisir_action'](Q, ((x, y),), 0) else 'D' for x in (C, Dd) for y in (C, Dd))
    return (np.mean(c1) + np.mean(c2)) / 2, (g1 + g2) / 2, pol(Q1), pol(Q2)
auto = {}
for gamma in [0.5, 0.9, 0.95]:
    for mode in ['constant', 'decroissant']:
        res = []
        for graine in range(10):
            np.random.seed(100 + graine); res.append(autoapprentissage(gamma, mode))
        auto[(gamma, mode)] = res
        sys.stderr.write('a'); sys.stderr.flush()
D['auto'] = auto
pickle.dump(D, open('donnees.pkl', 'wb'))
print('OK')
