import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Common.game_state import GameState
from Common.move import Move
from Common.player import Player
from Encoder.k3_encoder import K3Encoder
from Experience.base import ExperienceBuffer, ExperienceCollector


def play(edges):
    game = GameState.new_game(5, (3, 3))
    for edge in edges:
        game = game.apply_move(Move.play(edge, game.active.name))
    return game


def test_players_alternate_and_moves_do_not_change_earlier_states():
    start = GameState.new_game(5, (3, 3))
    after = start.apply_move(Move.play((0, 1), 'red'))
    assert after.active == Player.blue
    assert start.board.get_edge_color((0, 1)) == 'black'
    assert after.board.get_edge_color((0, 1)) == 'red'


def test_colored_edge_is_not_a_valid_move():
    game = play([(0, 1)])
    assert not game.is_valid_move(Move.play((0, 1), 'blue'))
    assert game.is_valid_move(Move.play((0, 2), 'blue'))


def test_triangle_ends_the_game_without_a_winner():
    game = play([(0, 1), (0, 3), (0, 2), (0, 4)])
    assert not game.is_over()
    game = game.apply_move(Move.play((1, 2), 'red'))
    assert game.is_over()
    assert game.win() == []


def test_two_five_cycles_let_both_players_win():
    # K5 splits into two 5-cycles, neither containing a triangle
    red = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    blue = [(0, 2), (2, 4), (1, 4), (1, 3), (0, 3)]
    game = play([edge for pair in zip(red, blue) for edge in pair])
    assert game.is_over()
    assert set(game.win()) == {Player.red, Player.blue}


def test_encoder_planes():
    planes = K3Encoder(5).encode(play([(0, 1), (2, 3)]))
    assert planes.shape == (5, 5, 5)
    assert planes[1].sum() == planes[1][0, 1] + planes[1][1, 0] == 2
    assert planes[2].sum() == planes[2][2, 3] + planes[2][3, 2] == 2
    assert planes[0].sum() == 16


def test_edge_index_round_trip():
    encoder = K3Encoder(5)
    for index in range(25):
        assert encoder.encode_edge(encoder.decode_edge_index(index)) == index


def test_experience_round_trip(tmp_path):
    collector = ExperienceCollector()
    for reward in (1, -1):
        collector.begin_episode()
        for action in (3, 7):
            collector.record_decision(np.full((5, 5, 5), action), action)
        collector.complete_episode(reward)
    with h5py.File(tmp_path / 'experience.h5', 'w') as f:
        collector.to_buffer().serialize(f)
    with h5py.File(tmp_path / 'experience.h5') as f:
        loaded = ExperienceBuffer.load_experience(f)
    assert loaded.actions.tolist() == [3, 7, 3, 7]
    assert loaded.rewards.tolist() == [1, 1, -1, -1]
    assert loaded.states.shape == (4, 5, 5, 5)


def test_custom_rewards_must_match_the_number_of_moves():
    collector = ExperienceCollector()
    collector.begin_episode()
    collector.record_decision(np.zeros((5, 5, 5)), 1)
    with pytest.raises(AssertionError):
        collector.complete_episode(None, custom_rewards=[1, 2])
