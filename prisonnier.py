"""
prisonnier.py -- Dilemme du prisonnier repete : le jeu et les robots.

Ce fichier contient tout ce qui est "fixe" dans le projet :
  * les regles du jeu (table des gains),
  * les strategies des robots (tit-for-tat, grim trigger, Pavlov, ...),
  * une fonction pour faire jouer une partie entre deux joueurs,
  * une fonction pour organiser un tournoi.

Les agents qui APPRENNENT (apprenant myope, Q-learning) sont dans le notebook,
car ce sont eux qu'on etudie.

Conventions (les memes partout) :
  * un coup est un booleen : True = je coopere, False = je vole ("steal") ;
  * un joueur est une fonction  joueur(mes_coups, ses_coups) -> bool
      - mes_coups : liste de MES coups passes (du plus ancien au plus recent)
      - ses_coups : liste des coups passes de mon ADVERSAIRE
    Chaque joueur voit donc la partie de SON point de vue : la meme fonction
    peut jouer a gauche ou a droite.
"""

import numpy as np

C = True    # cooperer
D = False   # voler

# 1. Regles du jeu

# Valeurs classiques d'Axelrod : T > R > P > S et 2R > T + S.
T_ = 5   # Tentation : je vole quelqu'un qui coopere
R_ = 3   # Recompense : on coopere tous les deux
P_ = 1   # Punition : on vole tous les deux
S_ = 0   # "Sucker" : je coopere et je me fais voler

# GAINS[(mon coup, son coup)] = (mon gain, son gain)
GAINS = {
    (C, C): (R_, R_),
    (C, D): (S_, T_),
    (D, C): (T_, S_),
    (D, D): (P_, P_),
}


def gain(mon_coup, son_coup):
    """Mon gain pour un tour."""
    return GAINS[(mon_coup, son_coup)][0]


# ---------------------------------------------------------------------------
# 2. Les robots "d'entrainement" (ceux qui forment l'historique)
# ---------------------------------------------------------------------------

def toujours_cooperer(mes_coups, ses_coups):
    return C


def toujours_voler(mes_coups, ses_coups):
    return D


def aleatoire(mes_coups, ses_coups):
    """Coopere avec probabilite 1/2."""
    return np.random.rand() < 0.5


def tit_for_tat(mes_coups, ses_coups):
    """Coopere au premier tour, puis recopie le dernier coup de l'adversaire."""
    if len(ses_coups) == 0:
        return C
    return ses_coups[-1]


def tit_for_two_tats(mes_coups, ses_coups):
    """Ne se venge que si l'adversaire a vole DEUX fois de suite."""
    if len(ses_coups) >= 2 and ses_coups[-1] == D and ses_coups[-2] == D:
        return D
    return C


def grim_trigger(mes_coups, ses_coups):
    """'Tit for infinite tat' : coopere tant que l'adversaire n'a jamais vole,
    puis vole pour toujours."""
    if D in ses_coups:
        return D
    return C


def mechant(mes_coups, ses_coups):
    """Fait le contraire de l'adversaire : vole s'il a coopere, coopere s'il a vole.
    Commence par voler."""
    if len(ses_coups) == 0:
        return D
    return not ses_coups[-1]


def tit_for_tat_genereux(mes_coups, ses_coups, g=1/3):
    """Comme tit-for-tat, mais pardonne un vol avec probabilite g.
    (g = 1/3 est la valeur 'optimale' classique pour les gains 5, 3, 1, 0.)"""
    if len(ses_coups) == 0 or ses_coups[-1] == C:
        return C
    return np.random.rand() < g


def avec_erreurs(joueur, e=0.1):
    """Fabrique un nouveau joueur qui suit `joueur`, mais joue au hasard
    avec probabilite e (un joueur 'humain' qui se trompe parfois)."""
    def joueur_bruite(mes_coups, ses_coups):
        if np.random.rand() < e:
            return aleatoire(mes_coups, ses_coups)
        return joueur(mes_coups, ses_coups)
    return joueur_bruite


# ---------------------------------------------------------------------------
# 3. Les robots "nouveaux" (jamais vus pendant l'entrainement)
# ---------------------------------------------------------------------------

def pavlov(mes_coups, ses_coups):
    """'Gagnant je reste, perdant je change' : je recoopere si on a joue
    la meme chose au tour precedent (CC ou DD), sinon je vole."""
    if len(mes_coups) == 0:
        return C
    return mes_coups[-1] == ses_coups[-1]


def tit_for_tat_mefiant(mes_coups, ses_coups):
    """Tit-for-tat qui commence par voler."""
    if len(ses_coups) == 0:
        return D
    return ses_coups[-1]


def joss(mes_coups, ses_coups):
    """Tit-for-tat sournois : vole au hasard 10 % du temps."""
    if np.random.rand() < 0.1:
        return D
    return tit_for_tat(mes_coups, ses_coups)


def sondeur(mes_coups, ses_coups):
    """Joue D, C, C pour tester l'adversaire. S'il ne s'est pas venge
    (il a coopere aux tours 2 et 3), on l'exploite en volant toujours.
    Sinon on joue tit-for-tat."""
    t = len(mes_coups)
    if t < 3:
        return [D, C, C][t]
    if ses_coups[1] == C and ses_coups[2] == C:
        return D
    return tit_for_tat(mes_coups, ses_coups)


def extorqueur(mes_coups, ses_coups):
    """Strategie 'zero-determinant' de Press & Dyson (2012), memoire 1.
    Probabilite de cooperer apres CC, CD, DC, DD = 8/9, 1/2, 1/3, 0.
    Elle s'assure toujours au moins autant de points que son adversaire."""
    if len(mes_coups) == 0:
        return C
    proba = {(C, C): 8/9, (C, D): 1/2, (D, C): 1/3, (D, D): 0}
    return np.random.rand() < proba[(mes_coups[-1], ses_coups[-1])]


def alternateur(mes_coups, ses_coups):
    """C, D, C, D, ..."""
    return len(mes_coups) % 2 == 0


# 4. Jouer une partie, organiser un tournoi

def partie(joueur1, joueur2, T=100):
    """Fait jouer T tours entre joueur1 et joueur2.
    Renvoie (coups1, coups2, gain moyen par tour de joueur1, de joueur2)."""
    coups1, coups2 = [], []
    total1, total2 = 0, 0
    for t in range(T):
        a = joueur1(coups1, coups2)      # joueur1 voit (ses coups, ceux de joueur2)
        b = joueur2(coups2, coups1)      # joueur2 voit la partie de SON point de vue
        coups1.append(a)
        coups2.append(b)
        g1, g2 = GAINS[(a, b)]
        total1 += g1
        total2 += g2
    return coups1, coups2, total1 / T, total2 / T


def score_moyen(joueur, adversaires, T=100, nb_parties=20):
    """Gain moyen par tour de `joueur` contre chaque adversaire
    (moyenne sur nb_parties parties de T tours).
    `adversaires` est un dictionnaire {nom: fonction}.
    Renvoie un dictionnaire {nom: gain moyen}."""
    scores = {}
    for nom, adv in adversaires.items():
        s = [partie(joueur, adv, T)[2] for _ in range(nb_parties)]
        scores[nom] = np.mean(s)
    return scores


def tournoi(joueurs, T=200, nb_parties=5):
    """Chaque joueur affronte tous les joueurs (y compris lui-meme).
    Renvoie la matrice M avec M[i, j] = gain moyen par tour de i contre j."""
    noms = list(joueurs)
    n = len(noms)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            gains_ij = [partie(joueurs[noms[i]], joueurs[noms[j]], T)[2]
                        for _ in range(nb_parties)]
            M[i, j] = np.mean(gains_ij)
    return noms, M


# Les deux familles de robots, rangees dans des dictionnaires {nom: fonction}.
ROBOTS_ENTRAINEMENT = {
    "Toujours C": toujours_cooperer,
    "Toujours D": toujours_voler,
    "Aleatoire": aleatoire,
    "Tit-for-tat": tit_for_tat,
    "Tit-for-two-tats": tit_for_two_tats,
    "Grim trigger": grim_trigger,
    "Mechant": mechant,
    "TFT genereux": tit_for_tat_genereux,
}

ROBOTS_NOUVEAUX = {
    "Pavlov": pavlov,
    "TFT mefiant": tit_for_tat_mefiant,
    "Joss": joss,
    "Sondeur": sondeur,
    "Extorqueur": extorqueur,
    "Alternateur": alternateur,
}
