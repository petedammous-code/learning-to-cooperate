# Learning to cooperate

From the two-armed bandit to the iterated prisoner's dilemma.

1. **Two-armed bandit**: ε-exploration with fixed and decreasing ε
2. **Rock-paper-scissors**: a player that estimates its opponent's behaviour from the history and plays the best response
3. **Iterated prisoner's dilemma**: the best-response learner fails because it only maximizes its immediate gain and always defects. It is replaced by a **Q-learning** agent that accounts for future gains. Against tit-for-tat, the optimal policy depends on the discount factor γ (defect if γ < 1/4, alternate if 1/4 < γ < 2/3, cooperate above), and the simulation finds both thresholds. Also: an Axelrod-style tournament of classic strategies, exact payoffs with noise via a 4-state Markov chain, and tests against strategies the agent has never seen

## Files
- [`report.pdf`](report.pdf): full write-up (15 pages, in French)
- [`bandits_prisoners_dilemma.ipynb`](bandits_prisoners_dilemma.ipynb): notebook with all experiments
- `prisonnier.py`: strategies and game engine for the prisoner's dilemma
- `report/`: LaTeX source and the scripts that produce the report figures (`calculs.py` runs the simulations, `figures.py` draws them, `auto.py` runs the self-play experiment)

## Run
```bash
pip install numpy matplotlib jupyter
jupyter notebook bandits_prisoners_dilemma.ipynb
```
