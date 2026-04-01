"""
PPO Agent Implementation untuk CARLA Environment

Menggunakan Stable-Baselines3 PPO algorithm dengan policy gradient approach
untuk optimasi kebijakan dalam continuous action space.
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import logging

logger = logging.getLogger(__name__)


class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent untuk autonomous driving di CARLA.
    
    Konfigurasi:
    - Policy network: Multi-Layer Perceptron (MLP)
    - Learning rate: 3e-4
    - n_steps: 1024
    - batch_size: 128
    - n_epochs: 8
    - gamma: 0.99
    - gae_lambda: 0.95
    """
    
    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        n_steps: int = 1024,
        batch_size: int = 128,
        n_epochs: int = 8,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        model_save_path: str = "models/ppo/ppo_carla.zip",
        tensorboard_log: str = None,
        verbose: int = 0,
    ):
        """
        Initialize PPO Agent.
        
        Args:
            env: Gymnasium environment
            learning_rate: Learning rate untuk policy network
            n_steps: Number of steps untuk rollout
            batch_size: Batch size untuk training
            n_epochs: Number of training epochs per update
            gamma: Discount factor
            gae_lambda: Lambda parameter untuk GAE
            clip_range: Clipping range untuk PPO loss
            model_save_path: Path untuk menyimpan model
            tensorboard_log: Path untuk tensorboard logs
            verbose: Verbosity level
        """
        self.env = env
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.model_save_path = model_save_path
        self.verbose = verbose
        
        # Create PPO model
        self.model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
        )
        
        logger.info("PPO Agent initialized successfully")
    
    def train(self, total_timesteps: int, callback=None, tb_log_name: str = "PPO"):
        """
        Train the PPO agent.
        
        Args:
            total_timesteps: Total number of training steps
            callback: Custom callback untuk training
            tb_log_name: Name untuk tensorboard log
        """
        logger.info(f"Starting PPO training for {total_timesteps} timesteps")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name=tb_log_name,
            progress_bar=True,
        )
        
        logger.info("Training completed")
    
    def save(self, path: str = None):
        """
        Save trained model.
        
        Args:
            path: Path untuk menyimpan model (default: self.model_save_path)
        """
        save_path = path if path is not None else self.model_save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.model.save(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load(self, path: str):
        """
        Load trained model.
        
        Args:
            path: Path ke saved model
        """
        self.model = PPO.load(path, env=self.env)
        logger.info(f"Model loaded from {path}")
    
    def predict(self, observation, deterministic: bool = True):
        """
        Predict action dari observation.
        
        Args:
            observation: Current state observation
            deterministic: Use deterministic policy (no exploration)
        
        Returns:
            action: Predicted action
        """
        action, _states = self.model.predict(
            observation,
            deterministic=deterministic
        )
        return action
    
    def get_policy(self):
        """Get the policy network."""
        return self.model.policy


class PPOTrainingCallback(BaseCallback):
    """Custom callback untuk monitoring PPO training."""
    
    def __init__(self, log_freq: int = 100, verbose: int = 1):
        super().__init__(verbose)
        self.log_freq = log_freq
    
    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            logger.info(
                f"Training step: {self.n_calls} | "
                f"Mean reward: {self.model.last_mean_reward:.2f}"
            )
        return True
