# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium
# Name: p sowmiya
# Reg no: 212225240152
## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement:
To train an agent using the SARSA algorithm in the FrozenLake-v1 environment to learn an optimal policy for reaching the goal while avoiding holes.

## Software Requirements:
1. Python 3.x
2. Gymnasium
3. NumPy
4. Jupyter Notebook / Google Colab

## Environment Description
- Environment: FrozenLake-v1
- State space: 16 states (4 × 4 grid)
- Action space: 4 actions (Left, Down, Right, Up)
- Start state: S
- Goal state: G
- Holes: H
- Reward: 1 for reaching the goal, otherwise 0.


## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---


## Algorithm
1. Initialize the Q-table with zeros.
2. Set learning rate, discount factor and epsilon.
3. Select an action using the epsilon-greedy policy.
4. Perform the action and observe the next state and reward.
5. Select the next action using epsilon-greedy policy.
6. Update the Q-value using the SARSA update rule.
7. Repeat until the episode ends.
8. Reduce epsilon gradually.
9. Repeat for multiple episodes.
10. Display the final Q-table, state values and learned policy.


## Python Program
```
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create FrozenLake Environment
# -------------------------------------------------

custom_map = [
    "FFFG",
    "FHFH",
    "FFFF",
    "SFFF"
]

env = gym.make(
    "FrozenLake-v1",
    desc=custom_map,
    is_slippery=False
)

start_state = 12
goal_state = 3

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 50000
max_steps_per_episode = 100

alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9999

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

n_states = env.observation_space.n
n_actions = env.action_space.n

Q = np.zeros((n_states, n_actions))

# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):

    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state])

# -------------------------------------------------
# SARSA Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, _ = env.reset()

    action = epsilon_greedy_action(
        state,
        epsilon
    )

    total_reward = 0

    for step in range(max_steps_per_episode):

        next_state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward

        if terminated or truncated:

            Q[state, action] += alpha * (
                reward - Q[state, action]
            )

            break

        next_action = epsilon_greedy_action(
            next_state,
            epsilon
        )

        # SARSA update
        Q[state, action] += alpha * (
            reward
            + gamma * Q[next_state, next_action]
            - Q[state, action]
        )

        state = next_state
        action = next_action

    # Epsilon decay
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    episode_rewards.append(total_reward)

# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):

    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))


def print_policy(policy):

    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\nLearned Policy:")
    print(policy_grid)

# -------------------------------------------------
# Output
# -------------------------------------------------

state_values = np.max(Q, axis=1)

learned_policy = np.argmax(Q, axis=1)

print("\nStart State:", start_state)
print("Goal State:", goal_state)

print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)

print_policy(learned_policy)

average_reward = np.mean(
    episode_rewards[-1000:]
)

print(
    "\nAverage reward over last 1000 episodes:",
    average_reward
)

print("Name: sowmiya p")
print("Reg no:212225240152")

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)

plt.xlabel("Episode")
plt.ylabel("Average Reward")

plt.title("SARSA Learning Curve - FrozenLake")

plt.grid(True)
plt.show()

env.close()
```

## Output
<img width="411" height="506" alt="Screenshot 2026-12-17 114241" src="https://github.com/user-attachments/assets/546ee488-61fe-48ea-af68-4f7e8aaaa7b9" />

<img width="462" height="357" alt="Screenshot 2026-12-17 114257" src="https://github.com/user-attachments/assets/4c7c93bd-5567-4864-9bd4-7654ea7d1986" />
<img width="931" height="618" alt="Screenshot 2026-12-17 114307" src="https://github.com/user-attachments/assets/b27affe2-3333-4f8e-a8ea-1112a213dc94" />



## Result
The SARSA control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment. The agent learned an action-value function using the epsilon-greedy policy and improved its ability to reach the goal while avoiding holes.

## Inference
SARSA successfully learns the Q-values using the epsilon-greedy policy. It balances exploration and exploitation and learns a better policy to reach the goal while avoiding holes.


