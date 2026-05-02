from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from .trading_env import PortfolioTradingEnv


def train_ppo_agent(
    env: PortfolioTradingEnv,
    model_path: Path,
    total_timesteps: int = 25_000,
    seed: int = 42,
) -> PPO:
    model_path.parent.mkdir(parents=True, exist_ok=True)

    vec_env = DummyVecEnv([lambda: env])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        verbose=1,
        seed=seed,
        learning_rate=1e-4,      # Lower LR for stable financial training (was 3e-4)
        n_steps=1024,            # Larger rollouts for better temporal context (was 512)
        batch_size=128,          # Larger batches for stable gradient estimates (was 64)
        gamma=0.95,              # Shorter horizon focus for trading (was 0.99)
        gae_lambda=0.95,
        ent_coef=0.005,          # Less random exploration once policy converges (was 0.01)
        clip_range=0.2,
        n_epochs=10,
    )

    model.learn(total_timesteps=total_timesteps)
    model.save(str(model_path))

    return model


def load_ppo_agent(model_path: Path, env: PortfolioTradingEnv) -> PPO:
    vec_env = DummyVecEnv([lambda: env])
    return PPO.load(str(model_path), env=vec_env)
