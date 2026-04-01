"""
Evaluation script untuk PPO dan DQN agents

Script ini mengevaluasi performance dari trained models pada environment CARLA
dengan metrik-metrik seperti reward, collision rate, dan success rate.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Setup path untuk CARLA
CARLA_PATH = r"d:\KULIAH UMS\skripsi carla ppo dqn\CARLA_0.9.15\WindowsNoEditor"
sys.path.insert(0, os.path.join(CARLA_PATH, "PythonAPI", "carla"))

from environments import CarlaEnv
from agents import PPOAgent, DQNAgent

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EvaluationMetrics:
    """Container untuk evaluation metrics."""
    
    def __init__(self):
        self.episodes = []
        self.rewards = []
        self.episode_lengths = []
        self.collisions = []
        self.distances = []
    
    def add_episode(
        self,
        reward: float,
        length: int,
        collision: bool,
        distance: float
    ):
        """Add episode metrics."""
        self.episodes.append(len(self.episodes) + 1)
        self.rewards.append(reward)
        self.episode_lengths.append(length)
        self.collisions.append(1 if collision else 0)
        self.distances.append(distance)
    
    def get_summary(self) -> Dict:
        """Get summary statistics."""
        if not self.rewards:
            return {}
        
        return {
            "mean_reward": np.mean(self.rewards),
            "std_reward": np.std(self.rewards),
            "max_reward": np.max(self.rewards),
            "min_reward": np.min(self.rewards),
            "mean_episode_length": np.mean(self.episode_lengths),
            "std_episode_length": np.std(self.episode_lengths),
            "total_collisions": np.sum(self.collisions),
            "collision_rate": np.mean(self.collisions),
            "success_rate": 1.0 - np.mean(self.collisions),
            "mean_distance": np.mean(self.distances),
            "std_distance": np.std(self.distances),
            "total_episodes": len(self.episodes),
        }
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert metrics to pandas DataFrame."""
        return pd.DataFrame({
            "episode": self.episodes,
            "reward": self.rewards,
            "episode_length": self.episode_lengths,
            "collision": self.collisions,
            "distance": self.distances,
        })
    
    def save_to_csv(self, path: str):
        """Save metrics to CSV file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        logger.info(f"Metrics saved to {path}")


def evaluate_agent(
    agent,
    env: CarlaEnv,
    num_episodes: int,
    deterministic: bool = True,
) -> EvaluationMetrics:
    """
    Evaluate agent pada environment.
    
    Args:
        agent: Agent untuk dievaluasi (PPOAgent atau DQNAgent)
        env: CARLA environment
        num_episodes: Number of episodes untuk evaluation
        deterministic: Use deterministic policy
    
    Returns:
        EvaluationMetrics: Collected metrics dari evaluation
    """
    metrics = EvaluationMetrics()
    
    logger.info(f"Starting evaluation untuk {num_episodes} episodes...")
    
    for episode in range(num_episodes):
        observation, info = env.reset()
        episode_reward = 0.0
        episode_length = 0
        episode_collision = False
        
        done = False
        while not done:
            # Get action dari agent
            action = agent.predict(observation, deterministic=deterministic)
            
            # Step environment
            observation, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            episode_collision = episode_collision or info.get("collision", False)
            
            done = terminated or truncated
        
        # Add episode metrics
        metrics.add_episode(
            reward=episode_reward,
            length=episode_length,
            collision=episode_collision,
            distance=info.get("distance", 0.0),
        )
        
        logger.info(
            f"Episode {episode + 1}/{num_episodes} - "
            f"Reward: {episode_reward:.2f}, "
            f"Length: {episode_length}, "
            f"Collision: {episode_collision}, "
            f"Distance: {info.get('distance', 0.0):.2f}m"
        )
    
    return metrics


def plot_results(
    metrics_ppo: EvaluationMetrics,
    metrics_dqn: EvaluationMetrics,
    save_path: str = "results/comparison.png"
):
    """Plot comparison results dari PPO dan DQN."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("PPO vs DQN Evaluation Comparison", fontsize=16, fontweight='bold')
    
    # Rewards comparison
    axes[0, 0].plot(metrics_ppo.episodes, metrics_ppo.rewards, 'b-', label='PPO', alpha=0.7)
    axes[0, 0].plot(metrics_dqn.episodes, metrics_dqn.rewards, 'r-', label='DQN', alpha=0.7)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Episode length comparison
    axes[0, 1].plot(metrics_ppo.episodes, metrics_ppo.episode_lengths, 'b-', label='PPO', alpha=0.7)
    axes[0, 1].plot(metrics_dqn.episodes, metrics_dqn.episode_lengths, 'r-', label='DQN', alpha=0.7)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Episode Length (steps)')
    axes[0, 1].set_title('Episode Lengths')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Collision comparison
    axes[1, 0].bar(
        ['PPO', 'DQN'],
        [
            metrics_ppo.get_summary()['collision_rate'],
            metrics_dqn.get_summary()['collision_rate']
        ],
        color=['blue', 'red'],
        alpha=0.7
    )
    axes[1, 0].set_ylabel('Collision Rate')
    axes[1, 0].set_title('Collision Rate Comparison')
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Distance comparison
    axes[1, 1].plot(metrics_ppo.episodes, metrics_ppo.distances, 'b-', label='PPO', alpha=0.7)
    axes[1, 1].plot(metrics_dqn.episodes, metrics_dqn.distances, 'r-', label='DQN', alpha=0.7)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Distance (m)')
    axes[1, 1].set_title('Distance Traveled per Episode')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    logger.info(f"Comparison plot saved to {save_path}")
    plt.close()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained PPO and DQN agents on CARLA environment"
    )
    
    parser.add_argument(
        "--carla-host",
        type=str,
        default="localhost",
        help="CARLA server host"
    )
    parser.add_argument(
        "--carla-port",
        type=int,
        default=2000,
        help="CARLA server port"
    )
    parser.add_argument(
        "--town",
        type=str,
        default="Town05",
        help="CARLA town untuk evaluation"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes untuk evaluation"
    )
    parser.add_argument(
        "--ppo-model-path",
        type=str,
        default="models/ppo/ppo_carla.zip",
        help="Path ke trained PPO model"
    )
    parser.add_argument(
        "--dqn-model-path",
        type=str,
        default="models/dqn/dqn_carla.zip",
        help="Path ke trained DQN model"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory untuk menyimpan results"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed"
    )
    
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("Evaluation Script untuk PPO dan DQN Agents")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  CARLA Host: {args.carla_host}:{args.carla_port}")
    logger.info(f"  Town: {args.town}")
    logger.info(f"  Number of Episodes: {args.num_episodes}")
    logger.info(f"  PPO Model: {args.ppo_model_path}")
    logger.info(f"  DQN Model: {args.dqn_model_path}")
    logger.info("=" * 80)
    
    try:
        # Create environment untuk PPO
        logger.info("Creating CARLA environment untuk PPO evaluation...")
        env_ppo = CarlaEnv(
            host=args.carla_host,
            port=args.carla_port,
            town=args.town,
            max_steps=600,
            discrete_actions=False,  # PPO uses continuous actions
            render=True,
            seed=args.seed,
        )
        
        # Load and evaluate PPO agent
        logger.info("Loading trained PPO model...")
        ppo_agent = PPOAgent(env=env_ppo, verbose=0)
        ppo_agent.load(args.ppo_model_path)
        
        logger.info("Evaluating PPO agent...")
        metrics_ppo = evaluate_agent(
            ppo_agent,
            env_ppo,
            args.num_episodes,
            deterministic=True
        )
        
        env_ppo.close()
        
        # Create environment untuk DQN
        logger.info("Creating CARLA environment untuk DQN evaluation...")
        env_dqn = CarlaEnv(
            host=args.carla_host,
            port=args.carla_port,
            town=args.town,
            max_steps=600,
            discrete_actions=True,  # DQN uses discrete actions
            render=True,
            seed=args.seed,
        )
        
        # Load and evaluate DQN agent
        logger.info("Loading trained DQN model...")
        dqn_agent = DQNAgent(env=env_dqn, verbose=0)
        dqn_agent.load(args.dqn_model_path)
        
        logger.info("Evaluating DQN agent...")
        metrics_dqn = evaluate_agent(
            dqn_agent,
            env_dqn,
            args.num_episodes,
            deterministic=True
        )
        
        env_dqn.close()
        
        # Print results
        logger.info("=" * 80)
        logger.info("PPO Results:")
        logger.info("-" * 80)
        for key, value in metrics_ppo.get_summary().items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")
        
        logger.info("=" * 80)
        logger.info("DQN Results:")
        logger.info("-" * 80)
        for key, value in metrics_dqn.get_summary().items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")
        logger.info("=" * 80)
        
        # Save results to CSV
        os.makedirs(args.results_dir, exist_ok=True)
        metrics_ppo.save_to_csv(os.path.join(args.results_dir, "ppo_metrics.csv"))
        metrics_dqn.save_to_csv(os.path.join(args.results_dir, "dqn_metrics.csv"))
        
        # Plot comparison
        plot_results(metrics_ppo, metrics_dqn, os.path.join(args.results_dir, "comparison.png"))
        
        logger.info("Evaluation completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Evaluation interrupted by user")
    except Exception as e:
        logger.error(f"Error during evaluation: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
