import gymnasium as gym
import numpy as np
import random

seed=15
random.seed(seed)
np.random.seed(seed)

#creating cartpole environment for training
env=gym.make("CartPole-v1")
env.action_space.seed(seed)

number_of_bins=(6,6,6,6)
#creating Q table and assigning Q values as zeros
q_table = np.zeros(number_of_bins + (env.action_space.n, ))

lower_bounds=env.observation_space.low.copy()
upper_bounds=env.observation_space.high.copy()

#setting values for cart velocity and angular velocity
#velocity
lower_bounds[1]=-3.0
upper_bounds[1]=3.0
#angular velocity
lower_bounds[3]=-3.0
upper_bounds[3]=3.0

#creating bins for each states
bins=[]
for i in range(len(number_of_bins)):
    bins.append(np.linspace(lower_bounds[i],upper_bounds[i], number_of_bins[i]-1))

#discretization of states (continuous to integer values)
def discretize(state):
    discrete_state = []
    for i in range(len(state)):
        #finding the bin number/index for each state variable
        bin_index = np.digitize(state[i], bins[i])
        discrete_state.append(bin_index)
    return tuple(discrete_state)

#hypertuning parameters
alpha = 0.1
gamma = 0.99

epsilon = 1.0
#amount by which epsilon reduces after each episode
epsilon_decay = 0.995
#minimum value of epsilon
epsilon_min = 0.01

# to choose action
def choose_action(state):
    #randomly selecting action or exploration
    if random.uniform(0,1)<epsilon:
        return env.action_space.sample()
    # if epsilon is smaller, that is after a number of episodes
    # exploitation, choosing the best action from q table
    return np.argmax(q_table[state])

reward_history = []

print("****Cartpole Game****")
print("**Training Details**")
print("*********************")
print("")

episodes = 15000
steps = 500

#training
for episode in range(episodes):
    #getting state at the beginning of an episode
    state, _ = env.reset(seed=seed+episode)
    current_discretized_state=discretize(state)

    total_reward = 0

    for step in range(steps):
        # passing discretized current state
        action=choose_action(current_discretized_state)

        #terminated-episode ended due to failure
        #truncated-episode ended due to step limit

        next_state, reward, terminated, truncated, _=env.step(action)
        next_state_discretized=discretize(next_state)

        # finding out the q value corresponds to state and action
        old_q_value=q_table[current_discretized_state + (action,)]
        # to learn from future reward
        # finding the maximum q value for the next state
        next_max_q_value = np.max(q_table[next_state_discretized])

        # Update Q-value using reward and future reward
        new_value=old_q_value + alpha * (reward + gamma * next_max_q_value - old_q_value)
        # storing new q-value in table
        q_table[current_discretized_state + (action,)] = new_value

        state = next_state
        current_discretized_state = next_state_discretized
        total_reward += reward

        if terminated or truncated:
            break

    reward_history.append(total_reward)

    # epsilon decay
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
        #to keep epsilon going below minimum value
        epsilon = max(epsilon, epsilon_min)

    #printing episode number, average reward for 100 episodes, and epsilon value
    if (episode + 1) % 100 == 0:
        avg_reward = np.mean(reward_history[-100:])
        print(f"Episode {episode + 1}, Average Reward: {avg_reward:.2f}, Epsilon: {epsilon:.3f}")

env.close()
print("\nTraining finished & testing begins")
print("")
print("Testing Details are given, please see the rendering as well")
print("*********************\n")


#for testing
test_env = gym.make("CartPole-v1", render_mode="human")
test_env.action_space.seed(seed)

for test_episode in range(10):
    state, _ = test_env.reset(seed=seed+test_episode)
    discretized_state =discretize(state)
    total_reward = 0

    for _ in range(500):
        #exploitation
        action=np.argmax(q_table[discretized_state])
        next_state, reward, terminated, truncated, _ = test_env.step(action)
        next_discretized_state=discretize(next_state)

        total_reward += reward

        # update state for next step
        state = next_state
        discretized_state = next_discretized_state

        if terminated or truncated:
            break

    print(f"Test Episode {test_episode + 1}, Reward: {total_reward}, Epsilon: {epsilon:.3f}")

test_env.close()