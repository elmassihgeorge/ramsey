from Agent.base import Agent
from Common.game_state import GameState
from Common.move import Move
from Encoder.base import Encoder
from keras import Input, Model, ops
import numpy as np
from h5py import File
from Common.util import Util
from Encoder.k3_encoder import K3Encoder
from Encoder.k4_encoder import K4Encoder
from Encoder.two_color_encoder import TwoColorEncoder
from Experience.base import ExperienceCollector
from keras.optimizers import SGD

class PolicyAgent(Agent):
    """
    An agent that implements a policy (model)
    """
    def __init__(self, model: Model, encoder: Encoder, collector: ExperienceCollector = None):
        self.model = model
        self.encoder = encoder
        self.collector = collector
        self.trainer = None

    def select_move(self, game_state: GameState):
        """
        Encode a game state and predict a best move using the model
        """
        board_tensor, edge_idx = self.choose_edges([game_state])[0]
        if edge_idx is None:
            return Move.pass_turn()
        if self.collector is not None:
            self.collector.record_decision(
                state=board_tensor,
                action=edge_idx
            )
        return self.edge_move(edge_idx, game_state)

    def edge_move(self, edge_idx, game_state):
        """
        The move that colors an edge index for the active player
        """
        return Move.play(self.encoder.decode_edge_index(edge_idx), game_state.active.name)

    def choose_edges(self, game_states):
        """
        Sample an edge index for each game state, predicting them all at once.
        Returns (encoded board, edge index) pairs; the index is None if no edge is left
        """
        board_tensors = np.array([self.encoder.encode(state) for state in game_states])
        legal_moves = self.encoder.legal_moves(board_tensors)
        predictions = np.asarray(self.model(board_tensors.astype('float32'), training=False))
        choices = []
        for board_tensor, probs, legal in zip(board_tensors, predictions, legal_moves):
            edge_idx = None
            if legal.any():
                edge_idx = int(np.random.choice(len(probs), p=self.legal_probs(probs, legal)))
            choices.append((board_tensor, edge_idx))
        return choices
    
    def compile(self, optimizer):
        """
        Set the optimizer. Training only compares legal moves with each other;
        masking the log probabilities stays finite when the legal ones are tiny
        """
        states = Input(shape=self.encoder.shape())
        legal = Input(shape=(self.encoder.num_edges(),), dtype='bool')
        logits = ops.where(legal, ops.log(self.model(states) + 1e-30), -1e9)
        self.trainer = Model([states, legal], ops.softmax(logits))
        self.trainer.compile(loss='categorical_crossentropy', optimizer=optimizer)

    def train(self, experience, lr=None, clipnorm=None, batch_size=2000, verbose='auto'):
        """
        Train the policy agent's model using experience data.
        Uses the optimizer given to compile, or SGD if lr is given
        NOTE: legacy.SGD outperforms SGD on M2 Macbook
        """
        if lr is not None:
            self.compile(SGD(learning_rate=lr, clipnorm=clipnorm))

        # Rewards are passed as weights: Keras computes the wrong gradient for
        # softmax cross-entropy when the target itself is negative
        actions = np.eye(self.encoder.num_edges())[experience.actions]
        legal_moves = self.encoder.legal_moves(experience.states)
        self.trainer.fit(
            [experience.states.astype('float32'), legal_moves], actions,
            sample_weight=experience.rewards.astype('float32'),
            batch_size=batch_size,
            epochs=1,
            verbose=verbose
        )
    
    def serialize(self, h5file: File):
        """
        Store policy agent to disk as h5file
        """
        h5file.create_group('encoder')
        h5file['encoder'].attrs['name'] = self.encoder.name()
        h5file['encoder'].attrs['order'] = self.encoder.order
        h5file.create_group('model')
        Util.save_model_to_hdf5_group(self.model, h5file['model'])
    
    @classmethod
    def load_policy_agent(cls, h5file: File) -> "PolicyAgent":
        """
        Load policy agent from h5file
        """
        model = Util.load_model_from_hdf5_group(h5file['model'])
        encoder_name = h5file['encoder'].attrs['name']
        order = h5file['encoder'].attrs['order']
        encoders = {
            'two_color_encoder': TwoColorEncoder,
            'k3_encoder': K3Encoder,
            'k4_encoder': K4Encoder
        }
        encoder = encoders[encoder_name](int(order))
        return PolicyAgent(model, encoder)
    
    def legal_probs(self, probs, legal):
        """
        Restricts a probability distribution to legal moves, then clips it to prevent extrema.
        Clipping first would leave every legal move equally likely whenever the model
        puts nearly all of its probability on illegal ones
        """
        min_p = 1e-5
        probs = np.where(legal, probs.astype('float64'), 0)
        if probs.sum() > 0:
            probs = probs / probs.sum()
        probs = np.where(legal, np.clip(probs, min_p, 1), 0)
        return probs / probs.sum()
    
    def set_collector(self, collector: ExperienceCollector):
        """
        Set an experience collector
        """
        self.collector = collector

    def prepare_experience_data(self, experience, order):
        """
        Convert experience data into trainable vectors
        """
        experience_size = experience.actions.shape[0]
        target_vectors = np.zeros((experience_size, order ** 2))
        for i in range(experience_size):
            action = experience.actions[i]
            reward = experience.rewards[i]
            target_vectors[i][action] = reward
        return target_vectors
