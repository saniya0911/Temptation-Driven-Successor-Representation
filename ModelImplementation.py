import numpy as np
import matplotlib.pyplot as plt
import random
import time

class GridEnvironment:
    def __init__(self, height=5, width=5, layout=None,
                 rewards=None, goal=(4,4)):

        self.height = height
        self.width = width
        if layout is not None:
            self.grid = np.array(layout)
            self.height, self.width = self.grid.shape
        else:
            # fallback to empty grid
            self.grid = np.zeros((height, width))
        self.n_states = self.height * self.width
        # obstacles from layout
        self.obstacles = set()
        for r in range(self.height):
            for c in range(self.width):
                if self.grid[r][c] == 'X':
                    self.obstacles.add((r, c))
        self.rewards = rewards if rewards else {}
        self.goal = goal
        # action space
        self.actions = [0, 1, 2, 3]
        self.n_actions = len(self.actions)
        # Action effects (row, col)
        self.action_effects = {
            0: (-1, 0),  # up
            1: (0, 1),   # right
            2: (1, 0),   # down
            3: (0, -1)   # left
        }

    def state_to_pos(self, state):
        return (state // self.width, state % self.width)

    def pos_to_state(self, row, col):
        return row * self.width + col

    def is_valid_pos(self, row, col):
        if row < 0 or row >= self.height or col < 0 or col >= self.width:
            return False
        if (row, col) in self.obstacles:
            return False
        return True

    def get_next_state(self, state, action):
        row, col = self.state_to_pos(state)
        dr, dc = self.action_effects[action]

        new_row, new_col = row + dr, col + dc

        if not self.is_valid_pos(new_row, new_col):
            return state

        return self.pos_to_state(new_row, new_col)

    def get_reward(self, state):
        pos = self.state_to_pos(state)
        return self.rewards.get(pos, 0.0)

    def reset(self):
        while True:
            state = np.random.randint(0, self.n_states)
            pos = self.state_to_pos(state)
            if pos not in self.obstacles and pos not in self.rewards:
                return state

    def is_terminal(self, state):
        pos = self.state_to_pos(state)
        return pos == self.goal
    

class ModelBasedAgent:
    def __init__(self, env, gamma=0.9, epsilon=0.3, planning_steps=10):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.planning_steps = planning_steps
        # Model: Transition probabilities T[s, a, s'] 
        self.transition_counts = np.zeros((env.n_states, env.n_actions, env.n_states))
        self.transition_model = np.zeros((env.n_states, env.n_actions, env.n_states))
        self.V = np.zeros(env.n_states)
        self.Q = np.zeros((env.n_states, env.n_actions)) # derived via planning
        self.freeze = False
        
    def get_action(self, state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.choice(self.env.actions)
        else:
            return np.argmax(self.Q[state])
    
    def update_model(self, state, action, next_state, reward):
        # Update transition model
        self.transition_counts[state, action, next_state] += 1
        total_counts = np.sum(self.transition_counts[state, action])
        if total_counts > 0:
            self.transition_model[state, action] = (self.transition_counts[state, action] / total_counts) 
        
    def value_iteration(self, n_iterations=None):
        if n_iterations is None:
            n_iterations = self.planning_steps
        for iteration in range(n_iterations):
            V_old = self.V.copy()
            # Update Q-values for all state-action pairs
            for s in range(self.env.n_states):
                for a in range(self.env.n_actions):
                    if self.env.is_terminal(s):
                        self.V[s] = 0
                        self.Q[s, :] = 0
                        continue
                    expected_value = np.sum(self.transition_model[s, a] * V_old)
                    expected_reward = 0
                    for s_prime in range(self.env.n_states):
                        prob = self.transition_model[s, a, s_prime]
                        reward = self.env.get_reward(s_prime)
                        expected_reward += prob * reward
                    # Bellman equation
                    self.Q[s, a] = expected_reward + self.gamma * expected_value
            # Update value function
            self.V = np.max(self.Q, axis=1)
    
    def train(self, n_episodes=1000, max_steps=100, greedy = False, verbose=True):
        episode_rewards = []
        episode_steps = []
        for episode in range(n_episodes):
            state = self.env.reset()
            total_reward = 0
            total_steps = 0
            for step in range(max_steps):
                # Select action using current policy
                action = self.get_action(state, greedy = greedy)
                # Take action in environment
                next_state = self.env.get_next_state(state, action)
                reward = self.env.get_reward(next_state)
                # Update model with real experience
                if not getattr(self, "freeze", False):
                    self.update_model(state, action, next_state, reward)
                total_reward += reward
                total_steps += 1
                state = next_state
                if self.env.is_terminal(state):
                    break
            # Planning: use model to improve policy via value iteration
            self.value_iteration(n_iterations=self.planning_steps)
            episode_rewards.append(total_reward)
            episode_steps.append(total_steps)
            if verbose and (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode + 1}/{n_episodes}, Avg Reward: {avg_reward:.2f}")
        return episode_rewards, episode_steps
    
    def get_value_function(self):
        return self.V.copy()
    
    def get_policy(self):
        return np.argmax(self.Q, axis=1)
    


class TDAgent:
    def __init__(self, env, gamma=0.9, lr=0.1, epsilon=0.3):
        self.env = env
        self.gamma = gamma
        self.lr = lr
        self.epsilon = epsilon
        self.Q = np.zeros((env.n_states, env.n_actions)) # derived from experience
        self.freeze = False
        
    def get_action(self, state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.choice(self.env.actions)
        return np.argmax(self.Q[state])
    
    def update(self, state, action, reward, next_state, done):
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])
        self.Q[state, action] = ((1 - self.lr) * self.Q[state, action]) + (self.lr * target)
        
    def train(self, n_episodes=1000, max_steps=100, greedy = False, verbose=True):
        episode_rewards = []
        episode_steps = []
        for episode in range(n_episodes):
            state = self.env.reset()
            total_reward = 0
            total_steps = 0
            for step in range(max_steps):
                action = self.get_action(state, greedy = greedy)
                next_state = self.env.get_next_state(state, action)
                reward = self.env.get_reward(next_state)
                done = self.env.is_terminal(next_state)
                if not getattr(self, "freeze", False):
                    self.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                total_steps += 1
                if done:
                    break
            episode_rewards.append(total_reward)
            episode_steps.append(total_steps)
            if verbose and (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode + 1}/{n_episodes}, Avg Reward: {avg_reward:.2f}")
        return episode_rewards, episode_steps
    
    def get_value_function(self):
        return np.max(self.Q, axis=1)

    def get_policy(self):
        return np.argmax(self.Q, axis=1)
    

class SRAgent:
    def __init__(self, env, gamma=0.9, lr_sr=0.1, lr_w=0.1, epsilon=0.3):
        self.env = env
        self.gamma = gamma
        self.lr_sr = lr_sr
        self.lr_w = lr_w
        self.epsilon = epsilon
        # At t=0, the agent is in state s, so M is initialized to identity matrix
        self.M = np.eye(env.n_states)
        # Initialize reward weights
        self.w = np.zeros(env.n_states)
        self.freeze = False
        
    def get_action(self, state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.choice(self.env.actions)
        else:
            q_values = np.zeros(self.env.n_actions)
            for a in self.env.actions:
                next_state = self.env.get_next_state(state, a)
                curr_reward = self.env.get_reward(state)
                future_value = self.M[next_state] @ self.w
                q_values[a] = curr_reward + self.gamma * future_value
            return np.argmax(q_values)

    # Learns transition dynamics
    def update_sr(self, state, next_state, done):
        one_hot = np.zeros(self.env.n_states)
        one_hot[state] = 1.0
        if done:
            # Terminal state's SR is just itself — visited once, no future transitions
            terminal_sr = np.zeros(self.env.n_states)
            terminal_sr[next_state] = 1.0
            self.M[next_state] = terminal_sr 
            next_sr = terminal_sr
        else:
            next_sr = self.M[next_state]
        target = one_hot + self.gamma * next_sr
        td_error = target - self.M[state]
        self.M[state] += self.lr_sr * td_error

     # Learns reward structure
    def update_reward_weights(self, state, reward):
        self.w[state] += self.lr_w * (reward - self.w[state])
    
    def train(self, n_episodes=1000, max_steps=100, greedy = False, verbose=True):
        episode_rewards = []
        episode_steps = []
        for episode in range(n_episodes):
            state = self.env.reset()
            total_reward = 0
            total_steps = 0
            for step in range(max_steps):
                # Select action
                action = self.get_action(state, greedy = greedy)
                # Take action
                next_state = self.env.get_next_state(state, action)
                reward = self.env.get_reward(next_state)
                done = self.env.is_terminal(next_state)
                # Update SR 
                if not getattr(self, "freeze", False):
                    self.update_sr(state, next_state, done)
                # Update reward weights
                self.update_reward_weights(next_state, reward)
                total_reward += reward
                total_steps += 1
                state = next_state
                if self.env.is_terminal(state):
                    break
            episode_rewards.append(total_reward)
            episode_steps.append(total_steps)
            if verbose and (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode + 1}/{n_episodes}, Avg Reward: {avg_reward:.2f}")
        return episode_rewards, episode_steps
    
    def get_value_function(self):
        return self.M @ self.w
    

class TemptationSRAgent:
    def __init__(self, env, gamma=0.9, lr_sr=0.1, lr_w=0.1, epsilon=0.3, 
                 base_noise=0.01, explore_noise=0.2, decay_tau=0.05, temptation_prob = 0.3):
        self.env = env
        self.gamma = gamma
        self.lr_sr = lr_sr
        self.lr_w = lr_w
        self.epsilon = epsilon
        self.M = np.eye(env.n_states)
        self.w = np.zeros(env.n_states)
        self.visit_counts = np.zeros(env.n_states)
        self.temptation_prob = temptation_prob
        self.current_temptation_state = -1
        self.base_noise = base_noise        # Constant baseline noise
        self.explore_noise = explore_noise  # Initial temptation to explore 
        self.decay_tau = decay_tau          # Rate at which temptation fades with visits
        self.freeze = False
        
    def get_temporary_reward(self, state):
        # Higher visits = lower noise
        if state == self.current_temptation_state:
            sigma = self.base_noise + self.explore_noise * np.exp(-self.decay_tau * self.visit_counts[state])
            return np.random.normal(0, sigma)
        return 0

    def get_action(self, state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.choice(self.env.actions)
        else:
            q_values = np.zeros(self.env.n_actions)
            for a in self.env.actions:
                next_state = self.env.get_next_state(state, a)
                curr_reward = self.env.get_reward(state)
                temp_reward = self.get_temporary_reward(next_state)
                temp_w = self.w.copy()
                temp_w[next_state] += temp_reward
                future_value = self.M[next_state] @ temp_w
                q_values[a] = curr_reward + self.gamma * future_value
            return np.argmax(q_values)
            
    def update_sr(self, state, next_state, done):
        self.visit_counts[state] += 1
        one_hot = np.zeros(self.env.n_states)
        one_hot[state] = 1.0
        if done:
            # Terminal state's SR is just itself — visited once, no future transitions
            terminal_sr = np.zeros(self.env.n_states)
            terminal_sr[next_state] = 1.0
            self.M[next_state] = terminal_sr 
            next_sr = terminal_sr
        else:
            next_sr = self.M[next_state]
        target = one_hot + self.gamma * next_sr
        td_error = target - self.M[state]
        self.M[state] += self.lr_sr * td_error

    def update_reward_weights(self, state, reward):
        self.w[state] += self.lr_w * (reward - self.w[state])

    def train(self, n_episodes=1000, max_steps=100, greedy = False, verbose=True):
        episode_rewards = []
        episode_steps = []
        for episode in range(n_episodes):
            state = self.env.reset()
            # randomly select a state to be the temptation
            if np.random.rand() < self.temptation_prob:
                temp_state = np.random.randint(self.env.n_states)
                r, c = self.env.state_to_pos(temp_state)
                if self.env.is_valid_pos(r, c):
                    self.current_temptation_state = temp_state
            else:
                self.current_temptation_state = -1
            total_reward = 0
            total_steps = 0
            for step in range(max_steps):
                action = self.get_action(state, greedy = greedy)
                next_state = self.env.get_next_state(state, action)
                reward = self.env.get_reward(next_state)
                done = self.env.is_terminal(next_state)
                # Updates
                if not getattr(self, "freeze", False):
                    self.update_sr(state, next_state, done)
                self.update_reward_weights(next_state, reward)
                total_reward += reward
                total_steps += 1
                state = next_state
                if self.env.is_terminal(state):
                    break
            episode_rewards.append(total_reward)
            episode_steps.append(total_steps)
            if verbose and (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f"Episode {episode + 1}/{n_episodes}, Avg Reward: {avg_reward:.2f}")
        return episode_rewards, episode_steps

    def get_value_function(self):
        return self.M @ self.w
    


def visualize_training(agent, episode_rewards, agent_name, reval = "goal"):
    env = agent.env
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    # Plot 1: Training progress
    axes[0].plot(episode_rewards, alpha=0.6)
    axes[0].plot(np.convolve(episode_rewards, np.ones(20)/20, mode='valid'), 
                 'r-', linewidth=2, label='Moving Average')
    axes[0].axvline(x=500, color='r', linestyle='--', label='Revaluation Point')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_title(f'{agent_name} - Training Progress')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Learned value function
    values = agent.get_value_function().reshape(env.height, env.width)
    im2 = axes[1].imshow(values, cmap='hot', interpolation='nearest')
    axes[1].set_title(f'{agent_name} - Value Function')
    axes[1].set_xlabel('Column')
    axes[1].set_ylabel('Row')
    plt.colorbar(im2, ax=axes[1], label='Value')
    # Mark obstacles and goal
    for obs in env.obstacles:
        axes[1].plot(obs[1], obs[0], 'wx', markersize=15, markeredgewidth=3)
    for goal_pos, _ in env.rewards.items():
        axes[1].plot(goal_pos[1], goal_pos[0], 'g*', markersize=20)
    
    # Plot 3: Policy or SR Matrix Visualization
    if hasattr(agent, 'M'):
        # For SR agent: show SR from start state
        start_state = env.pos_to_state(0, 0)
        sr_map = agent.M[start_state].reshape(env.height, env.width)
        im3 = axes[2].imshow(sr_map, cmap='viridis', interpolation='nearest')
        axes[2].set_title(f'SR from state (0,0)\nExpected Occupancy')
        plt.colorbar(im3, ax=axes[2], label='Occupancy')
    else:
        policy = agent.get_policy().reshape(env.height, env.width)
        im3 = axes[2].imshow(policy, cmap='Set3', interpolation='nearest', vmin=0, vmax=3)
        axes[2].set_title(f'Learned Policy\n(0=up, 1=right, 2=down, 3=left)')
        action_arrows = {0: '↑', 1: '→', 2: '↓', 3: '←'}
        for i in range(env.height):
            for j in range(env.width):
                state = env.pos_to_state(i, j)
                if not env.is_valid_pos(i, j) or env.is_terminal(state):
                    continue
                action = agent.get_policy()[state]
                axes[2].text(j, i, action_arrows[action], 
                           ha='center', va='center', fontsize=16, color='black')
    # Mark obstacles and goal
    for obs in env.obstacles:
        axes[2].plot(obs[1], obs[0], 'wx', markersize=12, markeredgewidth=2)
    for goal_pos, _ in env.rewards.items():
        axes[2].plot(goal_pos[1], goal_pos[0], 'g*', markersize=15)
    
    axes[2].set_xlabel('Column')
    axes[2].set_ylabel('Row')
    plt.tight_layout()
    fig.suptitle(f"{agent_name} training in {reval} revaluation")
    # fig.savefig(f'Results/training_{agent_name}_{reval}_reval.png', dpi=300, bbox_inches='tight')
    plt.show()


def build_layout(h, w, obstacles):
    layout = [['.' for _ in range(w)] for _ in range(h)]
    for (r, c) in obstacles:
        layout[r][c] = 'X'
    return layout


def reward_revaluation(agent_class, env_params, pre_episodes=500, post_episodes=200):
    h, w = env_params['height'], env_params['width']
    obs = env_params['initial_obstacles']
    goal_a = env_params['initial_goal_pos']
    goal_b = env_params['new_goal_pos']
    layout = build_layout(h, w, obs)

    # Grid with Goal A
    env = GridEnvironment(height=h, width=w, layout=layout, rewards={goal_a: 10}, goal=goal_a)
    
    if agent_class == ModelBasedAgent:
        agent = agent_class(env, planning_steps=50)
    else:
        agent = agent_class(env)

    # Phase 1: Train on Goal A
    print(f"Phase 1: Training {agent_class.__name__} on Goal A {goal_a}")
    rewards_phase1, steps_phase1 = agent.train(n_episodes=pre_episodes, verbose=False)
    
    # Phase 2: Reward Revaluation to Goal B
    env.rewards = {goal_b: 10}
    env.goal = goal_b
    print(f"Phase 2: Goal moved to {goal_b}. Testing adaptation")
    # freeze learning temporarily
    agent.freeze = True
    # short evaluation window (no learning)
    eval_rewards, eval_steps = agent.train(n_episodes=50, greedy=True, verbose=False)
    # allow models to adapt
    agent.freeze = False
    # continue learning
    rewards_phase2, steps_phase2 = agent.train(n_episodes=post_episodes, verbose=False)
    
    return agent, rewards_phase1 + eval_rewards + rewards_phase2, steps_phase1 + eval_steps + steps_phase2


def transition_revaluation(agent_class, env_params, pre_episodes=500, post_episodes=200):
    h, w = env_params['height'], env_params['width']
    initial_obs = env_params['initial_obstacles']
    goal = env_params['initial_goal_pos']
    new_obs = env_params['new_obstacles']
    layout = build_layout(h, w, initial_obs)

    env = GridEnvironment(height=h, width=w, layout=layout, rewards={goal: 10}, goal=goal)
    
    if agent_class == ModelBasedAgent:
        agent = agent_class(env, planning_steps=20)
    else:
        agent = agent_class(env)

    # Phase 1: Train on initial layout
    print(f"Phase 1: Training {agent_class.__name__} with obstacles {initial_obs}")
    rewards_phase1, steps_phase1 = agent.train(n_episodes=pre_episodes, verbose=False)
    
    # Phase 2: Transition Revaluation
    new_layout = build_layout(h, w, new_obs)
    env.grid = np.array(new_layout)
    env.obstacles = set()
    # if hasattr(agent, "visit_counts"):
        # agent.visit_counts = np.zeros(env.n_states)
        # agent.temptation_prob = 0.4
    for r in range(h):
        for c in range(w):
            if env.grid[r][c] == 'X':
                env.obstacles.add((r, c))
    print(f"Phase 2: Obstacles changed to {new_obs}. Testing adaptation")
    # freeze learning temporarily
    agent.freeze = True
    # short evaluation window (no learning)
    eval_rewards, eval_steps = agent.train(n_episodes=50, greedy=True, verbose=False)
    # allow models to adapt
    agent.freeze = False
    # continue learning
    rewards_phase2, steps_phase2 = agent.train(n_episodes=post_episodes, greedy=True, verbose=False)
    
    return agent, rewards_phase1 + eval_rewards + rewards_phase2, steps_phase1 + eval_steps + steps_phase2



env_cfg = {
    'height': 5, 'width': 5, 
    'initial_obstacles': [(0, 3)],
    'new_obstacles': [(1,0), (2, 1), (2, 3),(3, 3)],
    'initial_goal_pos': (0, 0),
    'new_goal_pos': (1, 4),
}

agent_list = [ModelBasedAgent, TDAgent, SRAgent, TemptationSRAgent]

step_goal_reval = {}
step_obs_reval = {}
r_goal_reval = {}
r_obs_reval = {}

for agent in agent_list:
    agent_ins_g, r_goal_reval[agent.__name__], step_goal_reval[agent.__name__] = reward_revaluation(agent, env_cfg)
    agent_ins_o, r_obs_reval[agent.__name__], step_obs_reval[agent.__name__] = transition_revaluation(agent, env_cfg)
    visualize_training(agent_ins_g, r_goal_reval[agent.__name__], agent.__name__, reval = "reward")
    visualize_training(agent_ins_o, r_obs_reval[agent.__name__], agent.__name__, reval = "transition")


# Plotting the results
# Reward revaluation comparison
plt.figure(figsize=(8,4))
for name, s in step_goal_reval.items():
    plt.plot(np.convolve(s, np.ones(20)/20, mode='valid'), label=name)
plt.axvline(x=500, color='r', linestyle='--', label='Revaluation Point')
plt.title("Reward Revaluation Comparison")
plt.xlabel("Episodes")
plt.ylabel("Moving Average Steps per Episode (window = 20)")
plt.legend()
# plt.savefig(f"Results/Goal Revaluation")
plt.show()

# Transition revaluation comparison
plt.figure(figsize=(8,4))
for name, s in step_obs_reval.items():
    plt.plot(np.convolve(s, np.ones(20)/20, mode='valid'), label=name)
plt.axvline(x=500, color='r', linestyle='--', label='Revaluation Point')
plt.title("Transition Revaluation Comparison")
plt.xlabel("Episodes")
plt.ylabel("Moving Average Steps per Episode (window = 20)")
plt.legend()
# plt.savefig(f"Results/Obstacles Revaluation")
plt.show()