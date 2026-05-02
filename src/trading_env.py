from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class PortfolioTradingEnv(gym.Env):
    """
    Portfolio allocation environment.

    Action:
        A continuous vector representing target portfolio weights.

    Observation:
        Current point-in-time features + current weights + current drawdown.

    Reward:
        Daily portfolio return net of transaction costs.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        prices: pd.DataFrame,
        features: pd.DataFrame,
        initial_cash: float = 100_000.0,
        transaction_cost_pct: float = 0.001,
        max_position_weight: float = 0.35,
    ):
        super().__init__()

        if len(prices) != len(features):
            raise ValueError("prices and features must have the same length.")

        if not prices.index.equals(features.index):
            raise ValueError("prices and features must have the same datetime index.")

        self.prices = prices.astype(float)
        self.features = features.astype(float)

        self.initial_cash = float(initial_cash)
        self.transaction_cost_pct = float(transaction_cost_pct)
        self.max_position_weight = float(max_position_weight)

        self.assets = list(prices.columns)
        self.n_assets = len(self.assets)

        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.n_assets,), dtype=np.float32)

        obs_dim = self.features.shape[1] + self.n_assets + 1
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.current_step = 0
        self.weights = np.ones(self.n_assets) / self.n_assets
        self.portfolio_value = self.initial_cash
        self.history = []

    def normalize_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, 0.0, 1.0)

        if action.sum() <= 1e-12:
            weights = np.ones(self.n_assets) / self.n_assets
        else:
            weights = action / action.sum()

        weights = np.minimum(weights, self.max_position_weight)
        weights = weights / weights.sum()

        return weights

    def current_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.prices.index[self.current_step])

    def feature_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.features.index[self.current_step])

    def _current_drawdown(self) -> float:
        if not self.history:
            return 0.0

        values = [h["portfolio_value"] for h in self.history] + [self.portfolio_value]
        peak = max(values)

        if peak <= 0:
            return 0.0

        return float(self.portfolio_value / peak - 1.0)

    def _get_obs(self) -> np.ndarray:
        feature_values = self.features.iloc[self.current_step].values.astype(np.float32)
        drawdown = np.array([self._current_drawdown()], dtype=np.float32)

        obs = np.concatenate(
            [
                feature_values,
                self.weights.astype(np.float32),
                drawdown,
            ]
        )

        return obs.astype(np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        self.current_step = 0
        self.weights = np.ones(self.n_assets) / self.n_assets
        self.portfolio_value = self.initial_cash
        self.history = []

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        old_weights = self.weights.copy()
        new_weights = self.normalize_action(action)

        current_prices = self.prices.iloc[self.current_step].values
        next_prices = self.prices.iloc[self.current_step + 1].values

        asset_returns = next_prices / current_prices - 1.0

        turnover = float(np.abs(new_weights - old_weights).sum())
        transaction_cost = turnover * self.transaction_cost_pct

        portfolio_return = float(np.dot(new_weights, asset_returns) - transaction_cost)

        self.portfolio_value *= 1.0 + portfolio_return
        self.weights = new_weights

        next_date = self.prices.index[self.current_step + 1]

        self.history.append(
            {
                "date": str(pd.Timestamp(next_date).date()),
                "portfolio_value": float(self.portfolio_value),
                "daily_return": portfolio_return,
                "turnover": turnover,
                "transaction_cost": float(transaction_cost),
                **{f"weight_{asset}": float(w) for asset, w in zip(self.assets, self.weights)},
            }
        )

        self.current_step += 1

        terminated = self.current_step >= len(self.prices) - 2
        truncated = False

        reward = portfolio_return

        return self._get_obs(), reward, terminated, truncated, {}

    def render(self):
        print(
            f"Step={self.current_step}, "
            f"Date={self.current_date().date()}, "
            f"Value={self.portfolio_value:.2f}, "
            f"Weights={dict(zip(self.assets, self.weights.round(3)))}"
        )

    def get_history(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)
