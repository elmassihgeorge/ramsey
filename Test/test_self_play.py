import os
import sys

import numpy as np
import pytest
from keras.optimizers import Adam
from keras.utils import set_random_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Scripts.create_agent import create_agent
from Scripts.self_play import play_games, plot_progress


@pytest.fixture(scope='module')
def played():
    set_random_seed(0)
    agent = create_agent(5)
    return (agent, *play_games(agent, 200))


def test_every_recorded_move_is_legal(played):
    agent, experience, _, _ = played
    legal = agent.encoder.legal_moves(experience.states)
    assert legal[np.arange(len(experience.actions)), experience.actions].all()


def test_rewards_match_the_results(played):
    _, experience, red_wins, both_win = played
    assert set(experience.rewards) <= {1, -1}
    # A win needs all ten edges, so each winner is rewarded for five moves
    assert (experience.rewards == 1).sum() == 5 * 200 * (red_wins + both_win)


def test_untrained_agent_plays_close_to_random(played):
    _, _, red_wins, both_win = played
    assert red_wins == pytest.approx(4 / 21, abs=0.12)
    assert both_win == pytest.approx(1 / 21, abs=0.07)


def test_training_changes_the_network_and_stays_finite(played, tmp_path):
    agent, experience, red_wins, both_win = played
    before = [w.copy() for w in agent.model.get_weights()]
    agent.compile(Adam(learning_rate=3e-3, global_clipnorm=1))
    agent.train(experience, batch_size=512, verbose=0)
    after = agent.model.get_weights()
    assert all(np.isfinite(w).all() for w in after)
    assert any(not np.allclose(a, b) for a, b in zip(before, after))
    plot_progress([(red_wins, both_win)] * 2, tmp_path / 'plot.png')
    assert (tmp_path / 'plot.png').exists()
