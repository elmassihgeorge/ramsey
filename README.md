# Deep Learning on Ramsey Graphs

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
