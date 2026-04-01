"""
DQN Agent Implementation untuk CARLA Environment

Menggunakan Stable-Baselines3 DQN algorithm dengan value-based approach
untuk optimasi Q-function dalam discrete action space.
"""

import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import logging

logger = logging.getLogger(__name__)


class DQNAgent:
    """
    Deep Q-Network (DQN) Agent untuk autonomous driving di CARLA.
    
    Konfigurasi:
    - Policy network: Multi-Layer Perceptron (MLP)
    - Learning rate: 1e-4
    - Buffer size: 50000
    - Learning starts: 1000
    - Target update frequency: 1000
    - Exploration fraction: 0.1
    - Exploration initial epsilon: 1.0
    - Exploration final epsilon: 0.05
    - Gamma: 0.99
    """
    
    def __init__(
        self,
        env,
        learning_rate: float = 1e-4,
        buffer_size: int = 50000,
        learning_starts: int = 1000,
        target_update_frequency: int = 1000,
        exploration_fraction: float = 0.1,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        gamma: float = 0.99,
        model_save_path: str = "models/dqn/dqn_carla.zip",
        tensorboard_log: str = None,
        verbose: int = 0,
    ):
        """
        Initialize DQN Agent.
        
        Args:
            env: Gymnasium environment dengan discrete action space
            learning_rate: Learning rate untuk Q-network
            buffer_size: Size dari replay buffer
            learning_starts: Number of steps sebelum learning dimulai
            target_update_frequency: Frequency update target network
            exploration_fraction: Fraction dari total timesteps untuk exploration
            exploration_initial_eps: Initial epsilon untuk epsilon-greedy
            exploration_final_eps: Final epsilon untuk epsilon-greedy
            gamma: Discount factor
            model_save_path: Path untuk menyimpan model
            tensorboard_log: Path untuk tensorboard logs
            verbose: Verbosity level
        """
        self.env = env
        self.learning_rate = learning_rate
        self.buffer_size = buffer_size
        self.learning_starts = learning_starts
        self.target_update_frequency = target_update_frequency
        self.exploration_fraction = exploration_fraction
        self.exploration_initial_eps = exploration_initial_eps
        self.exploration_final_eps = exploration_final_eps
        self.gamma = gamma
        self.model_save_path = model_save_path
        self.verbose = verbose
        
        # Create DQN model
        self.model = DQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            target_update_frequency=target_update_frequency,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=exploration_initial_eps,
            exploration_final_eps=exploration_final_eps,
            gamma=gamma,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
        )
        
        logger.info("DQN Agent initialized successfully")
    
    def train(self, total_timesteps: int, callback=None, tb_log_name: str = "DQN"):
        """
        Train the DQN agent.
        
        Args:
            total_timesteps: Total number of training steps
            callback: Custom callback untuk training
            tb_log_name: Name untuk tensorboard log
        """
        logger.info(f"Starting DQN training for {total_timesteps} timesteps")
        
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
        self.model = DQN.load(path, env=self.env)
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
    
    def get_q_values(self, observation):
        """
        Get Q-values untuk observation.
        
        Args:
            observation: Current state observation
        
        Returns:
            q_values: Q-values untuk semua actions
        """
        with self.model.policy.q_net.no_grad():
            observation_tensor = self.model.policy.obs_to_tensor(observation)[0]
            q_values = self.model.policy.q_net(observation_tensor)
        return q_values.cpu().numpy()


class DQNTrainingCallback(BaseCallback):
    """Custom callback untuk monitoring DQN training."""
    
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
