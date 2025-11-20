import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO, DQN
import os


def generate_video(model_path, algorithm="PPO", out_folder="videos", episode_len=500):

    # Load model
    model = PPO.load(model_path) if algorithm == "PPO" else DQN.load(model_path)

    # Video output directory
    video_dir = os.path.join(out_folder, algorithm)
    os.makedirs(video_dir, exist_ok=True)

    # Create environment with video recording
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_dir, episode_trigger=lambda ep: True)

    obs, _ = env.reset()
    done = False
    trunc = False

    for _ in range(episode_len):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, trunc, info = env.step(action)
        if done or trunc:
            break

    env.close()
    print(f"Video saved in: {video_dir}")


if __name__ == "__main__":
    generate_video("models/PPO_best/best_model.zip", "PPO")
    generate_video("models/DQN_best/best_model.zip", "DQN")
