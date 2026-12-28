import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from h5py import File
from keras.optimizers import Adam
from keras.utils import set_random_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Agent.policy_agent import PolicyAgent
from Common.game_state import GameState
from Common.player import Player
from Experience.base import ExperienceBuffer
from Scripts.create_agent import create_agent

ORDER = 5
CLIQUE_ORDERS = (3, 3)


def play_games(agent, num_games):
    """
    Play an agent against itself in num_games games at once.
    Returns the experience, the share red wins and the share both win
    """
    games = [GameState.new_game(ORDER, CLIQUE_ORDERS) for _ in range(num_games)]
    states, actions, players, game_ids = [], [], [], []
    active = list(range(num_games))
    while active:
        choices = agent.choose_edges([games[i] for i in active])
        for i, (board_tensor, edge_idx) in zip(active, choices):
            states.append(board_tensor)
            actions.append(edge_idx)
            players.append(games[i].active)
            game_ids.append(i)
            games[i] = games[i].apply_move(agent.edge_move(edge_idx, games[i]))
        active = [i for i in active if not games[i].is_over()]
    winners = [game.win() for game in games]
    rewards = [1 if player in winners[i] else -1 for player, i in zip(players, game_ids)]
    experience = ExperienceBuffer(np.array(states), np.array(actions), np.array(rewards))
    red_wins = np.mean([Player.red in w for w in winners])
    both_win = np.mean([len(w) == 2 for w in winners])
    return experience, red_wins, both_win


def plot_progress(history, filename):
    red, both = np.array(history).T * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(red, color='tab:red', label='Red wins')
    ax.plot(both, color='tab:purple', label='Both win')
    ax.axhline(400 / 21, color='tab:red', linestyle=':', label='Red wins, random play')
    ax.axhline(100 / 21, color='tab:purple', linestyle=':', label='Both win, random play')
    ax.set(xlabel='Training round', ylabel='Games (%)', ylim=(0, 102))
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=150)


def main():
    parser = argparse.ArgumentParser(description='Train an agent by repeated self-play')
    parser.add_argument('--rounds', type=int, default=120)
    parser.add_argument('--games', type=int, default=1000, help='games per round')
    parser.add_argument('--eval-games', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default='trained_model.h5')
    parser.add_argument('--plot', default='results/self_play.png')
    args = parser.parse_args()

    set_random_seed(args.seed)
    agent = create_agent(ORDER)
    agent.compile(Adam(learning_rate=args.lr, global_clipnorm=1))
    history = []
    for i in range(args.rounds):
        experience, red_wins, both_win = play_games(agent, args.games)
        history.append((red_wins, both_win))
        print(f'Round {i + 1}/{args.rounds}: red wins {red_wins:.1%}, both win {both_win:.1%}', flush=True)
        agent.train(experience, batch_size=args.batch_size, verbose=0)

    _, red_wins, both_win = play_games(agent, args.eval_games)
    print(f'Trained agent, {args.eval_games} games: red wins {red_wins:.2%}, both win {both_win:.2%}')
    with File(args.output, 'w') as f:
        agent.serialize(f)
    plot_progress(history, args.plot)


if __name__ == '__main__':
    main()
