# from collections import UserDict
# import gym
# import gym.envs.registration as reg

# # Patch gym's registry so pybullet_envs finds `env_specs`
# if isinstance(reg.registry, dict):
#     reg.registry = UserDict(reg.registry)
#     reg.registry.env_specs = reg.registry

from collections import UserDict
import gym
import gym.envs.registration as reg
import gym.wrappers.time_limit as time_limit

# existing registry patch (if you still have it)
if isinstance(reg.registry, dict):
    reg.registry = UserDict(reg.registry)
    reg.registry.env_specs = reg.registry


def _compat_time_limit_step(self, action):
    """Make TimeLimit work with both old (4-tuple) and new (5-tuple) step APIs."""
    result = self.env.step(action)
    if isinstance(result, tuple):
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated or truncated
            return obs, reward, done, info
        elif len(result) == 4:
            # old API: (obs, reward, done, info)
            return result
    return result

time_limit.TimeLimit.step = _compat_time_limit_step

import pybullet_envs
import numpy as np
from sac_torch import Agent
import matplotlib.pyplot as plt
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

def plot_learning_curve(scores, filename):
    x = [i + 1 for i in range(len(scores))]
    running_avg = np.zeros(len(scores))
    for i in range(len(scores)):
        running_avg[i] = np.mean(scores[max(0, i - 100):(i + 1)])

    plt.plot(x, running_avg)
    plt.xlabel('Episode')
    plt.ylabel('Running Average Score')
    plt.title('Training Performance')
    plt.savefig(filename)
    plt.close()


if __name__ == "__main__":
    env = gym.make('InvertedPendulumBulletEnv-v0')
    agent = Agent(
        input_dims=env.observation_space.shape,
        env=env,
        n_actions=env.action_space.shape[0],
    )

    n_games = 250
    filename = 'inverted_pendulum.png'
    figure_file = 'plots/' + filename
    best_score = env.reward_range[0]
    score_history = []
    load_checkpoint = False

    if load_checkpoint:
        agent.load_models()
        env.render(mode='human')

    for i in range(n_games):
        observation = env.reset()
        done = False
        score = 0

        while not done:
            action = agent.choose_action(observation)
            observation_, reward, done, info = env.step(action)
            score += reward
            agent.remember(observation, action, reward, observation_, done)

            if not load_checkpoint:
                agent.learn()

            observation = observation_

        score_history.append(score)
        avg_score = np.mean(score_history[-100:])

        if avg_score > best_score:
            best_score = avg_score
            if not load_checkpoint:
                agent.save_models()

        print(
            "episode", i,
            "score %.1f" % score,
            "avg_score %.1f" % avg_score,
        )

    if not load_checkpoint:
        plot_learning_curve(score_history, figure_file)
