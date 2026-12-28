import sys, os

file_dir = os.path.dirname('ramsey')
sys.path.append(file_dir)
from Encoder.k4_encoder import K4Encoder
import h5py
from Agent.policy_agent import PolicyAgent
from Common.board import Board
from Common.game_state import GameState
from Encoder.k3_encoder import K3Encoder
from keras import Sequential
from keras.layers import Dense, Dropout, Flatten, InputLayer


def create_agent(order):
    """
    Create a policy agent with an untrained neural network
    """
    encoder = K3Encoder(order)
    model = Sequential()
    model.add(InputLayer(shape=encoder.shape()))
    model.add(Dense(108, activation='sigmoid'))
    model.add(Dropout(rate=0.5))
    model.add(Flatten())
    model.add(Dense(108, activation='sigmoid'))
    model.add(Dropout(rate=0.5))
    model.add(Dense(order ** 2, activation='softmax'))
    return PolicyAgent(model, encoder)


def main():
    ORDER = 5
    CLIQUE_ORDERS = (3, 3)
    policy_agent = create_agent(ORDER)

    # Serialize policy agent to an h5 file:
    filename = "model.h5"
    with h5py.File(filename, 'w') as outf:
        policy_agent.serialize(outf)

    # Reconstruct a policy agent:
    my_new_agent = PolicyAgent.load_policy_agent(h5py.File(filename))

    # Produce a move from this new agent:
    game_state = GameState(Board(ORDER), CLIQUE_ORDERS)
    print(my_new_agent.select_move(game_state))


if __name__ == "__main__":
    main()
