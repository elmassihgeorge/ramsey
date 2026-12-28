import os
import random
import sys
from fractions import Fraction
from functools import lru_cache
from itertools import combinations

import h5py
import networkx as nx
import numpy as np
import pytest
from keras import Sequential
from keras.layers import Dense, Flatten, InputLayer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Agent.policy_agent import PolicyAgent
from Agent.random_bot import RandomBot
from Common.board import Board
from Common.game_state import GameState
from Common.player import Player
from Encoder.k3_encoder import K3Encoder
from Encoder.k4_encoder import K4Encoder
from Encoder.two_color_encoder import TwoColorEncoder

EDGES = list(combinations(range(5), 2))
TRIANGLES = [frozenset(combinations(t, 2)) for t in combinations(range(5), 3)]


def random_play_odds():
    """Exact chance that red wins, and that both win, when both sides play randomly on K5"""
    def has_triangle(edges):
        return any(t <= edges for t in TRIANGLES)

    @lru_cache(None)
    def odds(red, blue):
        full = len(red) + len(blue) == 10
        if full or has_triangle(red) or has_triangle(blue):
            red_wins = full and not has_triangle(red)
            return Fraction(red_wins), Fraction(red_wins and not has_triangle(blue))
        free = [e for e in EDGES if e not in red | blue]
        red_to_move = len(red) == len(blue)
        after = [odds(red | {e}, blue) if red_to_move else odds(red, blue | {e}) for e in free]
        return tuple(sum(x) / len(free) for x in zip(*after))

    return odds(frozenset(), frozenset())


def test_random_play_odds():
    assert random_play_odds() == (Fraction(4, 21), Fraction(1, 21))


def test_random_bots_match_exact_odds():
    random.seed(0)
    games = 4000
    red = both = 0
    for _ in range(games):
        game = GameState.new_game(5, (3, 3))
        while not game.is_over():
            game = game.apply_move(RandomBot().select_move(game))
        winners = game.win()
        red += Player.red in winners
        both += len(winners) == 2
    assert red / games == pytest.approx(4 / 21, abs=0.03)
    assert both / games == pytest.approx(1 / 21, abs=0.02)


def test_cannot_recolor_an_edge():
    board = Board(5)
    board.color_edge((0, 1), 'blue')
    with pytest.raises(Exception):
        board.color_edge((0, 1), 'red')


def test_clique_number():
    board = Board(5)
    assert board.get_monochromatic_clique_number('red') == 1
    for edge in combinations(range(4), 2):
        board.color_edge(edge, 'red')
    assert board.get_monochromatic_clique_number('red') == 4


def test_k4_encoder_keeps_triangles_inside_a_4_clique():
    board = Board(5)
    for edge in combinations(range(4), 2):
        board.color_edge(edge, 'red')
    planes = K4Encoder(5).encode(GameState(board, (5, 5)))
    k4 = nx.to_numpy_array(nx.complete_graph(4))
    assert np.array_equal(planes[3][:4, :4], k4)
    assert np.array_equal(planes[5][:4, :4], k4)


@pytest.mark.parametrize('encoder_type', [TwoColorEncoder, K3Encoder, K4Encoder])
def test_agent_keeps_its_encoder_when_saved(encoder_type, tmp_path):
    encoder = encoder_type(5)
    model = Sequential([InputLayer(shape=encoder.shape()), Flatten(), Dense(25, activation='softmax')])
    with h5py.File(tmp_path / 'model.h5', 'w') as f:
        PolicyAgent(model, encoder).serialize(f)
    with h5py.File(tmp_path / 'model.h5') as f:
        agent = PolicyAgent.load_policy_agent(f)
    assert type(agent.encoder) is encoder_type
    game = GameState.new_game(5, (3, 3))
    assert game.is_valid_move(agent.select_move(game))
