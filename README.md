# Deep Learning on Ramsey Graphs

Senior project, Northeastern University. Two players take turns coloring the edges of K5, one red and one blue. The game ends when either color forms a triangle, and a player wins if every edge is colored and their color has no triangle.

## Naive Policy Agent

Install the requirements with `pip install -r requirements.txt`, then run the scripts from the repository root, e.g. `python Scripts/create_agent.py`

- Create a new neural network with create_agent.py
- Create game experience to learn from with create_experience.py
- Train the agent with train_agent.py
- Evaluate the agent with eval_agent.py

Upon playing 10,000 games against itself, the trained policy agent showed the results:

- Red wins (all edges colored, no red 3-clique): 1885/10000
- Red and blue both win (no red or blue 3-cliques): 254/10000

Random selection of edges gives 4/21 (19.05%) and 1/21 (4.76%), so these results do not suggest an improvement over random selection of edges

Run the tests with `python -m pytest Test`

## Repeated Self-Play

Train the same network by alternating games and training with self_play.py

Playing 10,000 games against itself after 120 rounds of 1,000 games, over five random seeds:

- Red wins: 98.98% to 99.44%
- Red and blue both win: 94.77% to 99.05%

![Win rates during training, seed 0](results/self_play.png)

Against a random opponent (600 games per color and seed), the agent wins 8% to 22% of games as red and 3% to 6% as blue, which is no better than random play. It learns to complete a triangle-free coloring of K5 with itself, not to respond to other play.

Three things would have kept the original agent from learning:

- 15 of the network's 25 outputs are never legal moves. Training moved the probability onto them, and clipping then made every legal move equally likely.
- Rewards of -1 were used as cross-entropy targets, for which Keras computes the wrong gradient.
- The learning rate of 1e-6 was too small to change the network noticeably.
