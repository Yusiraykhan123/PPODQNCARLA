"""
Training script untuk DQN Agent di CARLA Environment

Script ini menjalankan training process untuk agen DQN dengan konfigurasi
yang sesuai dengan metodologi penelitian.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

# Setup path untuk CARLA
CARLA_PATH = r"d:\KULIAH UMS\skripsi carla ppo dqn\CARLA_0.9.15\WindowsNoEditor"
sys.path.insert(0, os.path.join(CARLA_PATH, "PythonAPI"))

from environments import CarlaEnv
from agents import DQNAgent, DQNTrainingCallback

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train DQN agent on CARLA environment"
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
        help="CARLA town untuk training"
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=500000,
        help="Total timesteps untuk training"
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=600,
        help="Max steps per episode"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate untuk Q-network"
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=50000,
        help="Size dari replay buffer"
    )
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=1000,
        help="Number of steps sebelum learning dimulai"
    )
    parser.add_argument(
        "--target-update-frequency",
        type=int,
        default=1000,
        help="Frequency update target network"
    )
    parser.add_argument(
        "--exploration-fraction",
        type=float,
        default=0.1,
        help="Fraction dari total timesteps untuk exploration"
    )
    parser.add_argument(
        "--exploration-initial-eps",
        type=float,
        default=1.0,
        help="Initial epsilon untuk epsilon-greedy"
    )
    parser.add_argument(
        "--exploration-final-eps",
        type=float,
        default=0.05,
        help="Final epsilon untuk epsilon-greedy"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor"
    )
    parser.add_argument(
        "--model-save-path",
        type=str,
        default="models/dqn/dqn_carla.zip",
        help="Path untuk menyimpan trained model"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=50000,
        help="Save model setiap N timesteps"
    )
    parser.add_argument(
        "--tensorboard-log",
        type=str,
        default="logs/dqn",
        help="Path untuk tensorboard logs"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed"
    )
    
    return parser.parse_args()


def main():
    """Main training loop."""
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("DQN Training Script untuk CARLA Environment")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  CARLA Host: {args.carla_host}:{args.carla_port}")
    logger.info(f"  Town: {args.town}")
    logger.info(f"  Total Timesteps: {args.total_timesteps}")
    logger.info(f"  Max Episode Steps: {args.max_episode_steps}")
    logger.info(f"  Learning Rate: {args.learning_rate}")
    logger.info(f"  Buffer Size: {args.buffer_size}")
    logger.info(f"  Learning Starts: {args.learning_starts}")
    logger.info(f"  Target Update Frequency: {args.target_update_frequency}")
    logger.info(f"  Exploration Fraction: {args.exploration_fraction}")
    logger.info(f"  Gamma: {args.gamma}")
    logger.info("=" * 80)
    
    try:
        # Create environment
        logger.info("Creating CARLA environment...")
        env = CarlaEnv(
            host=args.carla_host,
            port=args.carla_port,
            town=args.town,
            max_steps=args.max_episode_steps,
            discrete_actions=True,  # DQN uses discrete actions
            render=True,
            seed=args.seed,
        )
        
        # Create DQN agent
        logger.info("Initializing DQN agent...")
        agent = DQNAgent(
            env=env,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            target_update_frequency=args.target_update_frequency,
            exploration_fraction=args.exploration_fraction,
            exploration_initial_eps=args.exploration_initial_eps,
            exploration_final_eps=args.exploration_final_eps,
            gamma=args.gamma,
            model_save_path=args.model_save_path,
            tensorboard_log=args.tensorboard_log,
            verbose=1,
        )
        
        # Create callback untuk periodic saving
        callback = DQNTrainingCallback(log_freq=1000)
        
        # Train agent
        logger.info(f"Starting training for {args.total_timesteps} timesteps...")
        agent.train(
            total_timesteps=args.total_timesteps,
            callback=callback,
            tb_log_name="DQN",
        )
        
        # Save final model
        logger.info("Saving trained model...")
        agent.save()
        
        logger.info("=" * 80)
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {args.model_save_path}")
        logger.info(f"Tensorboard logs: {args.tensorboard_log}")
        logger.info("=" * 80)
        
        env.close()
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        env.close()
    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)
        env.close()
        raise


if __name__ == "__main__":
    main()
