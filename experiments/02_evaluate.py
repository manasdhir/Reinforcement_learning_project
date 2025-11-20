import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, DQN
from scipy import stats


def compute_confidence_interval(data, confidence=0.95):
    mean = np.mean(data)
    sem = stats.sem(data)
    interval = stats.t.interval(confidence, len(data) - 1, loc=mean, scale=sem)
    return interval


def compute_summary_statistics(data):
    return {
        "mean": np.mean(data),
        "std": np.std(data, ddof=1),
        "min": np.min(data),
        "max": np.max(data),
    }


def evaluate_model(model, env_name="CartPole-v1", n_episodes=50):
    env = gym.make(env_name)
    rewards = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        rewards.append(episode_reward)

    env.close()
    return np.array(rewards)


def run_evaluation(model_path, algorithm="PPO", env_name="CartPole-v1", n_episodes=50):
    if algorithm == "PPO":
        model = PPO.load(model_path)
    else:
        model = DQN.load(model_path)

    rewards = evaluate_model(model, env_name, n_episodes)
    stats_summary = compute_summary_statistics(rewards)
    ci_lower, ci_upper = compute_confidence_interval(rewards)

    print("Evaluation Results")
    print("Mean Reward:", stats_summary["mean"])
    print("Std Reward:", stats_summary["std"])
    print("Min Reward:", stats_summary["min"])
    print("Max Reward:", stats_summary["max"])
    print("95% CI:", (ci_lower, ci_upper))

    return {
        "mean_reward": stats_summary["mean"],
        "std_reward": stats_summary["std"],
        "min_reward": stats_summary["min"],
        "max_reward": stats_summary["max"],
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


results = run_evaluation("models/DQN_best/best_model.zip", algorithm="DQN")

print(results)
