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
from Experience.base import ExperienceBuffer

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


def test_agent_picks_between_legal_moves_by_probability():
    # Nearly all of the probability is on an illegal move, and one legal move is preferred
    encoder = K3Encoder(5)
    agent = PolicyAgent(None, encoder)
    probs = np.full(25, 1e-9)
    probs[0] = 1
    probs[encoder.encode_edge((0, 1))] = 1e-6
    legal = encoder.legal_moves([encoder.encode(GameState.new_game(5, (3, 3)))])[0]
    assert legal.sum() == 10
    chosen = agent.legal_probs(probs, legal)
    assert chosen[~legal].sum() == 0
    assert chosen[encoder.encode_edge((0, 1))] > 0.9


def test_training_stays_finite_when_legal_moves_have_tiny_probability():
    encoder = K3Encoder(5)
    output = Dense(25, activation='softmax')
    model = Sequential([InputLayer(shape=encoder.shape()), Flatten(), output])
    bias = np.zeros(25)
    bias[0] = 60
    output.set_weights([output.get_weights()[0], bias])
    agent = PolicyAgent(model, encoder)
    state = encoder.encode(GameState.new_game(5, (3, 3)))
    edge = encoder.encode_edge((0, 1))
    before = agent.legal_probs(model(state[None])[0].numpy(), encoder.legal_moves([state])[0])[edge]
    experience = ExperienceBuffer(np.array([state] * 8), np.array([edge] * 8), np.ones(8))
    agent.train(experience, lr=0.1, clipnorm=1, batch_size=8, verbose=0)
    after = agent.legal_probs(model(state[None])[0].numpy(), encoder.legal_moves([state])[0])[edge]
    assert after > before


@pytest.mark.parametrize('reward', [1, -1])
def test_training_follows_the_reward(reward):
    encoder = K3Encoder(5)
    output = Dense(25, activation='softmax')
    model = Sequential([InputLayer(shape=encoder.shape()), Flatten(), output])
    output.set_weights([np.zeros((125, 25)), np.zeros(25)])
    agent = PolicyAgent(model, encoder)
    state = encoder.encode(GameState.new_game(5, (3, 3)))
    edge = encoder.encode_edge((0, 1))
    experience = ExperienceBuffer(np.array([state] * 8), np.array([edge] * 8), np.full(8, reward))
    agent.train(experience, lr=0.1, clipnorm=1, batch_size=8, verbose=0)
    legal = encoder.legal_moves([state])[0]
    after = agent.legal_probs(model(state[None])[0].numpy(), legal)
    others = after[legal & (np.arange(25) != edge)]
    assert np.all(reward * (after[edge] - others) > 0)
    assert np.allclose(others, others[0], atol=1e-4)
    # The other moves' scores move the opposite way
    assert reward * output.get_weights()[1][encoder.encode_edge((0, 2))] < 0
