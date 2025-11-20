import os
import gymnasium as gym
import torch
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed


PPO_CFG = {
    "env_name": "CartPole-v1",
    "n_envs": 4,
    "learning_rate": 2e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "clip_range_vf": None,
    "normalize_advantage": True,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": None,
    "net_arch": [128, 128],
    "activation_fn": torch.nn.Tanh,
    "total_timesteps": 200000,
    "save_freq": 10000,
    "eval_freq": 5000,
    "n_eval_episodes": 100,
}


DQN_CFG = {
    "env_name": "CartPole-v1",
    "n_envs": 1,
    "learning_rate": 5e-4,
    "buffer_size": 10000,
    "learning_starts": 1000,
    "batch_size": 64,
    "tau": 1.0,
    "gamma": 0.99,
    "train_freq": 4,
    "gradient_steps": 1,
    "target_update_interval": 1000,
    "exploration_fraction": 0.1,
    "exploration_initial_eps": 1.0,
    "exploration_final_eps": 0.05,
    "max_grad_norm": 10,
    "net_arch": [128, 128],
    "activation_fn": torch.nn.ReLU,
    "total_timesteps": 200000,
    "save_freq": 10000,
    "eval_freq": 5000,
    "n_eval_episodes": 100,
}


def make_env(env_id, seed=0):
    def _init():
        env = gym.make(env_id)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def build_env(name, n_envs):
    if n_envs > 1:
        return SubprocVecEnv([make_env(name, seed=i) for i in range(n_envs)])
    return DummyVecEnv([make_env(name, seed=0)])


def create_model(algo):
    if algo == "PPO":
        cfg = PPO_CFG
        env = build_env(cfg["env_name"], cfg["n_envs"])

        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=cfg["learning_rate"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            n_epochs=cfg["n_epochs"],
            gamma=cfg["gamma"],
            gae_lambda=cfg["gae_lambda"],
            clip_range=cfg["clip_range"],
            clip_range_vf=cfg["clip_range_vf"],
            normalize_advantage=cfg["normalize_advantage"],
            ent_coef=cfg["ent_coef"],
            vf_coef=cfg["vf_coef"],
            max_grad_norm=cfg["max_grad_norm"],
            target_kl=cfg["target_kl"],
            policy_kwargs=dict(
                net_arch=cfg["net_arch"],
                activation_fn=cfg["activation_fn"],
            ),
            verbose=1,
            tensorboard_log="./tensorboard_logs/",
        )
        return model, env, cfg

    else:
        cfg = DQN_CFG
        env = build_env(cfg["env_name"], cfg["n_envs"])

        model = DQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=cfg["learning_rate"],
            buffer_size=cfg["buffer_size"],
            learning_starts=cfg["learning_starts"],
            batch_size=cfg["batch_size"],
            tau=cfg["tau"],
            gamma=cfg["gamma"],
            train_freq=cfg["train_freq"],
            gradient_steps=cfg["gradient_steps"],
            target_update_interval=cfg["target_update_interval"],
            exploration_fraction=cfg["exploration_fraction"],
            exploration_initial_eps=cfg["exploration_initial_eps"],
            exploration_final_eps=cfg["exploration_final_eps"],
            max_grad_norm=cfg["max_grad_norm"],
            policy_kwargs=dict(
                net_arch=cfg["net_arch"],
                activation_fn=cfg["activation_fn"],
            ),
            verbose=1,
            tensorboard_log="./tensorboard_logs/",
        )
        return model, env, cfg


def train(algo):
    model, env, cfg = create_model(algo)
    num = 1 if algo == "DQN" else 4
    eval_env = build_env(cfg["env_name"], num)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"./models/{algo}_best/",
        log_path=f"./eval_logs/{algo}/",
        eval_freq=cfg["eval_freq"],
        n_eval_episodes=cfg["n_eval_episodes"],
        deterministic=True,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=cfg["save_freq"],
        save_path=f"./checkpoints/{algo}/",
        name_prefix=f"{algo}_model",
        save_replay_buffer=True,
    )

    model.learn(
        total_timesteps=cfg["total_timesteps"],
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )

    model.save(f"./models/{algo}_final")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    ALGO = "DQN"
    train(ALGO)
