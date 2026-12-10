import pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = pickle.load(open('donnees.pkl', 'rb'))
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Latin Modern Roman', 'CMU Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'cm', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
    'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'lines.linewidth': 1.0, 'legend.frameon': False, 'figure.dpi': 150,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'axes.grid': True,
    'grid.linewidth': 0.3, 'grid.alpha': 0.5,
})
BLEU, ORANGE, VERT, ROUGE, GRIS = '#2a6f9e', '#d98324', '#4a8f5a', '#b5473c', '#7a7a7a'
L = 6.3
ACC = {"Toujours C": "Toujours C", "Toujours D": "Toujours D", "Aleatoire": "Aléatoire", "Tit-for-tat": "Tit-for-tat",
       "Tit-for-two-tats": "Tit-for-two-tats", "Grim trigger": "Grim trigger", "Mechant": "Méchant",
       "TFT genereux": "TFT généreux", "Pavlov": "Pavlov", "TFT mefiant": "TFT méfiant", "Joss": "Joss",
       "Sondeur": "Sondeur", "Extorqueur": "Extorqueur", "Alternateur": "Alternateur"}

# ---------- Figure 1 : bandit, epsilon fixe
fig, ax = plt.subplots(1, 2, figsize=(L, 2.35))
i = np.arange(1, 5001)
for G in D['bandit_traj']: ax[0].plot(i, G / i, lw=0.6)
ax[0].axhline(0.6, color='k', ls='--', lw=0.8); ax[0].axhline(0.4, color=GRIS, ls=':', lw=0.8)
ax[0].set_xscale('log'); ax[0].set_ylim(0.2, 0.8); ax[0].set_xlim(10, 5000)
ax[0].set_xlabel('nombre de clients $i$'); ax[0].set_ylabel(r'$(X_1+\cdots+X_i)/i$')
ax[0].set_title(r'(a) dix trajectoires, $\varepsilon=0{,}001$')
E = D['eps_opt']
ax[1].errorbar(E['ValeursEpsilonFin'], E['moyennesFin'], yerr=2 * E['erreursFin'], fmt='s-', ms=3, capsize=2, color=ORANGE, lw=0.8, label='raffinement')
ax[1].errorbar(E['ValeursEpsilon'], E['moyennes'], yerr=2 * E['erreurs'], fmt='o-', ms=3, capsize=2, color=BLEU, lw=0.8, label="grille initiale")
ax[1].set_xlabel(r'$\varepsilon$'); ax[1].set_ylabel(r'estimation de $\mathbb{E}[X_1+\cdots+X_{100}]$')
ax[1].set_title(r'(b) gain moyen à horizon $n=100$'); ax[1].legend()
fig.tight_layout(); fig.savefig('figs/bandit_eps_fixe.pdf'); plt.close(fig)

# ---------- Figure 2 : suites eps_i
fig, ax = plt.subplots(1, 3, figsize=(L, 2.0), sharey=True)
i = np.arange(1, 1001)
for a, S, nom in zip(ax, D['suites'], [r'$\varepsilon_i=1/i^2$', r'$\varepsilon_i=1/\sqrt{i}$', r'$\varepsilon_i=1/\log i$']):
    for G in S: a.plot(i, G / i, lw=0.6)
    a.axhline(0.6, color='k', ls='--', lw=0.8); a.axhline(0.4, color=GRIS, ls=':', lw=0.8)
    a.set_title(nom); a.set_xlabel('$i$'); a.set_ylim(0.15, 0.85)
ax[0].set_ylabel(r'$(X_1+\cdots+X_i)/i$')
fig.tight_layout(); fig.savefig('figs/bandit_suites.pdf'); plt.close(fig)

# ---------- Figure 3 : Pierre-Feuille-Ciseaux
fig, ax = plt.subplots(1, 3, figsize=(L, 2.1))
t = np.arange(1, 2001); coul = [BLEU, VERT, ORANGE]; noms = ['Pierre', 'Feuille', 'Ciseaux']
for j in range(3): ax[0].plot(t, D['pfc_iid']['PropX'][:, j], color=coul[j], label=noms[j])
ax[0].axhline(1 - 2 * 0.05 / 3, color='k', ls='--', lw=0.7)
ax[0].set_title('(a) coups de $X$, $Y$ i.i.d.'); ax[0].set_xlabel('$t$'); ax[0].set_ylabel('proportion cumulée'); ax[0].legend(loc='center right')
ax[1].plot(t, D['pfc_iid']['GainX'] / t, color=BLEU); ax[1].axhline(0.38, color='k', ls='--', lw=0.7); ax[1].axhline(0, color=GRIS, lw=0.5)
ax[1].set_title('(b) gain moyen de $X$, $Y$ i.i.d.'); ax[1].set_xlabel('$t$'); ax[1].set_ylim(-0.3, 0.6)
ax[1].text(1150, 0.41, r'$0{,}4\,(1-\varepsilon)$', fontsize=7.5)
for j in range(3): ax[2].plot(t, D['pfc_xy']['PropX'][:, j], color=coul[j])
ax[2].axhline(1 / 3, color='k', ls='--', lw=0.7); ax[2].set_ylim(0, 0.8)
ax[2].set_title('(c) coups de $X$, $Y$ apprend aussi'); ax[2].set_xlabel('$t$')
fig.tight_layout(); fig.savefig('figs/pfc.pdf'); plt.close(fig)

# ---------- Figure 4 : tournoi
T = D['tournoi']; M = T['M']; noms = T['noms']; n = len(noms)
sc = M.mean(axis=1); o = np.argsort(sc)[::-1]
fig, ax = plt.subplots(1, 2, figsize=(L, 3.25), gridspec_kw={'width_ratios': [1.55, 1]})
Mo = M[np.ix_(o, o)]
im = ax[0].imshow(Mo, cmap='RdYlGn', vmin=0, vmax=5)
ax[0].set_xticks(range(n)); ax[0].set_xticklabels([ACC[noms[k]] for k in o], rotation=55, ha='right', fontsize=6.5)
ax[0].set_yticks(range(n)); ax[0].set_yticklabels([ACC[noms[k]] for k in o], fontsize=6.5)
for a in range(n):
    for b in range(n): ax[0].text(b, a, f"{Mo[a, b]:.1f}".replace('.', ','), ha='center', va='center', fontsize=5)
ax[0].grid(False); ax[0].set_title('(a) gain moyen par tour (ligne contre colonne)')
for s in ax[0].spines.values(): s.set_visible(False)
cols = [BLEU if noms[k] in T['train'] else ORANGE for k in o]
ax[1].barh(range(n), sc[o], color=cols, height=0.7); ax[1].set_yticks(range(n)); ax[1].set_yticklabels([ACC[noms[k]] for k in o], fontsize=6.5)
ax[1].invert_yaxis(); ax[1].set_xlim(1.5, 2.6); ax[1].set_xlabel('score moyen'); ax[1].set_title('(b) classement'); ax[1].grid(axis='y', visible=False)
for k, v in enumerate(sc[o]): ax[1].text(v + 0.01, k, f"{v:.2f}".replace('.', ','), va='center', fontsize=6)
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=BLEU, label="entraînement"), Patch(color=ORANGE, label='nouveaux')], loc='lower right', fontsize=6.5)
fig.tight_layout(); fig.savefig('figs/tournoi.pdf'); plt.close(fig)

# ---------- Figure 5 : erreurs
B = D['bruit']; fig, ax = plt.subplots(figsize=(3.9, 2.35))
for nom, c in [("TFT genereux", VERT), ("Pavlov", BLEU), ("Tit-for-tat", ROUGE)]:
    ax.plot(B['e'], B['courbes'][nom]['exact'], color=c, label=ACC[nom])
    for e, v in B['courbes'][nom]['pts']: ax.plot(e, v, 'o', color=c, ms=3.5, mfc='white', mew=1)
ax.axhline(3, color=GRIS, ls='--', lw=0.7); ax.set_ylim(2.1, 3.1); ax.set_xlim(0, 0.31)
ax.set_xlabel("probabilité d'erreur $e$"); ax.set_ylabel('gain moyen par tour'); ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.93))
fig.tight_layout(); fig.savefig('figs/erreurs.pdf'); plt.close(fig)

# ---------- Figure 6 : seuils en gamma + convergence de Q
fig, ax = plt.subplots(1, 2, figsize=(L, 2.4))
G = D['gamma']
ax[0].step([0, 0.25, 2 / 3, 1], [0, 0.5, 1, 1], where='post', color='k', ls='--', lw=0.8, label='prédiction')
ax[0].plot(G['x'], G['y'], 'o', color=BLEU, ms=4, label='Q-learning (5 agents)')
ax[0].set_xlabel(r"facteur d'actualisation $\gamma$"); ax[0].set_ylabel('taux de coopération appris')
ax[0].set_xticks([0, 0.25, 0.5, 2 / 3, 1]); ax[0].set_xticklabels(['0', '1/4', '1/2', '2/3', '1']); ax[0].set_yticks([0, 0.5, 1]); ax[0].set_yticklabels(['0', '1/2', '1'])
ax[0].set_title('(a) politique apprise contre tit-for-tat'); ax[0].legend(loc='upper left')
Qc = D['qconv']
for col, lab, c, ls in [(3, r'$Q(CC,C)$', BLEU, '-'), (1, r'$Q(\varnothing,C)$', VERT, '-'), (4, r'$Q(CC,D)$', ORANGE, '-'), (2, r'$Q(\varnothing,D)$', ROUGE, '-')]:
    ax[1].plot(Qc[:, 0], Qc[:, col], color=c, ls=ls, label=lab)
ax[1].axhline(30, color='k', ls=':', lw=0.6); ax[1].axhline(29.3, color='k', ls=':', lw=0.6)
ax[1].set_xlabel('parties jouées (100 tours chacune)'); ax[1].set_ylabel('valeur apprise'); ax[1].set_ylim(0, 33)
ax[1].set_title(r'(b) convergence de la table $Q$, $\gamma=0{,}9$'); ax[1].legend(loc='lower right', ncol=1, fontsize=7, borderaxespad=0.2)
fig.tight_layout(); fig.savefig('figs/qlearning.pdf'); plt.close(fig)

# ---------- Figure 7 : phases 2 et 3
P2, P3 = D['phase2'], D['phase3']
fig, ax = plt.subplots(1, 2, figsize=(L, 2.75), gridspec_kw={'width_ratios': [1, 1.25]})
for cb, lab, c in [(P2['train'], "robots d'entraînement", BLEU), (P2['test'], 'robots nouveaux', ORANGE)]:
    ax[0].plot(P2['x'], cb.mean(axis=0), 'o-', ms=3, color=c, label=lab)
    ax[0].fill_between(P2['x'], cb.min(axis=0), cb.max(axis=0), color=c, alpha=0.18, lw=0)
ax[0].set_xlabel('parties jouées en ligne'); ax[0].set_ylabel('gain moyen par tour'); ax[0].set_ylim(1.5, 3.0)
ax[0].set_title("(a) phase 2 : scores en cours d'apprentissage"); ax[0].legend(loc='lower left', ncol=1); ax[0].set_ylim(1.15, 3.0)
lab3 = {"Agent Q adaptatif": "Q adaptatif", "Agent Q fige (phases 1+2)": "Q figé", "Agent Q (phase 1 seule)": "Q phase 1",
        "Apprenant myope (partie 2)": "Myope", "Tit-for-tat": "Tit-for-tat", "TFT genereux": "TFT généreux", "Pavlov": "Pavlov",
        "Grim trigger": "Grim trigger", "Toujours D": "Toujours D"}
x = np.arange(len(P3['noms']))
ax[1].bar(x - 0.2, P3['train'], width=0.38, color=BLEU, label="robots d'entraînement")
ax[1].bar(x + 0.2, P3['test'], width=0.38, color=ORANGE, label='robots nouveaux')
ax[1].set_xticks(x); ax[1].set_xticklabels([lab3[k] for k in P3['noms']], rotation=40, ha='right', fontsize=7)
ax[1].set_ylim(1.5, 3.2); ax[1].grid(axis='x', visible=False); ax[1].set_title('(b) phase 3 : comparaison finale'); ax[1].legend(loc='upper right', ncol=2, fontsize=6.5)
ax[1].axvline(2.5, color=GRIS, lw=0.5, ls=':')
fig.tight_layout(); fig.savefig('figs/protocole.pdf'); plt.close(fig)

# ---------- Figure 8 : tournoi d'Axelrod
A = D['axelrod']
fr = lambda s: s.replace('First by ', '').replace(' and ', ' et ')
strs = list(A['Tit-for-tat']); a = np.array([A['Agent Q adaptatif'][s] for s in strs]); b = np.array([A['Tit-for-tat'][s] for s in strs])
o = np.argsort(a - b)
fig, ax = plt.subplots(figsize=(4.4, 2.9))
y = np.arange(len(strs))
for k, j in enumerate(o): ax.plot([a[j], b[j]], [k, k], color=GRIS, lw=0.6)
ax.plot(b[o], y, 's', color=GRIS, ms=4, label='tit-for-tat'); ax.plot(a[o], y, 'o', color=BLEU, ms=4, label='agent Q adaptatif')
ax.set_yticks(y); ax.set_yticklabels([fr(strs[j]) for j in o], fontsize=7); ax.set_xlabel('gain moyen par tour'); ax.set_xlim(0.4, 4.3)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2); ax.grid(axis='y', visible=False)
fig.tight_layout(); fig.savefig('figs/axelrod.pdf'); plt.close(fig)
print('figures OK')
print({k: round(float(np.mean(list(v.values()))), 2) for k, v in A.items()})
