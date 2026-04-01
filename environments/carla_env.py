"""
CARLA Environment Wrapper for RL Agents

Environment bertujuan untuk menyediakan interface yang kompatibel dengan gymnasium
untuk agen PPO dan DQN dalam simulasi self-driving car menggunakan CARLA 0.9.15.

State representation: [v_t, th_t, st_t, he_t, lo_t, pr_t]
- v_t: normalized velocity
- th_t: current throttle value
- st_t: current steer value
- he_t: heading error w.r.t. waypoint direction
- lo_t: lane offset from lane center
- pr_t: progress value representing vehicle displacement
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import carla
from typing import Tuple, Dict, Any, Optional
import math
import logging

logger = logging.getLogger(__name__)


class CarlaEnv(gym.Env):
    """
    CARLA Environment untuk training RL agents.
    
    Configuration:
    - Simulator: CARLA 0.9.15
    - Mode: Synchronous mode
    - Fixed delta time: 0.05 detik
    - Max steps per episode: 600
    - Ego vehicle: Tesla Model 3
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 2000,
        town: str = "Town05",
        max_steps: int = 600,
        frame_skip: int = 1,
        discrete_actions: bool = False,
        render: bool = False,
        seed: Optional[int] = None,
    ):
        """
        Args:
            host: CARLA server host
            port: CARLA server port
            town: CARLA town untuk simulasi
            max_steps: maximum steps per episode
            frame_skip: skip frames untuk action execution
            discrete_actions: True untuk DQN (5 discrete actions), False untuk PPO (continuous)
            render: Enable rendering
            seed: Random seed
        """
        super().__init__()
        
        self.host = host
        self.port = port
        self.town = town
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.discrete_actions = discrete_actions
        self.render_mode = "human" if render else None
        
        # CARLA client dan world
        self.client = None
        self.world = None
        self.map = None
        self.traffic_manager = None
        
        # Ego vehicle dan sensors
        self.ego_vehicle = None
        self.camera = None
        self.collision_sensor = None
        self.gnss_sensor = None
        self.imu_sensor = None
        
        # State tracking
        self.step_count = 0
        self.collision_detected = False
        self.episode_reward = 0.0
        self.episode_distance = 0.0
        
        # Previous state untuk menghitung progress
        self.prev_location = None
        self.current_location = None
        
        # Waypoints untuk navigation
        self.waypoints = []
        self.current_waypoint_index = 0
        
        # Configuration parameters
        self.max_velocity = 30.0  # m/s
        self.target_velocity = 15.0  # m/s
        
        # Define action/observation spaces
        if self.discrete_actions:
            # 5 discrete actions untuk DQN
            # 0: go straight with throttle
            # 1: turn left with throttle
            # 2: turn right with throttle
            # 3: brake
            # 4: emergency brake
            self.action_space = spaces.Discrete(5)
            self.discrete_action_map = {
                0: (0.0, 1.0),      # steer, throttle
                1: (-0.5, 1.0),     # turn left
                2: (0.5, 1.0),      # turn right
                3: (0.0, -0.5),     # brake
                4: (0.0, -1.0),     # emergency brake
            }
        else:
            # Continuous actions untuk PPO
            # [steer, throttle] dalam range [-1, 1]
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=np.float32
            )
        
        # Observation space: 6-dimensional state vector
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        
        self.seed_value = seed
        if seed is not None:
            np.random.seed(seed)
    
    def _connect_carla(self):
        """Connect ke CARLA server."""
        try:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)
            self.world = self.client.load_world(self.town)
            self.map = self.world.get_map()
            
            # Set synchronous mode
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            self.world.apply_settings(settings)
            
            # Initialize traffic manager
            self.traffic_manager = self.client.get_trafficmanager(8000)
            self.traffic_manager.set_synchronous_mode(True)
            
            logger.info(f"Connected to CARLA server at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to CARLA server: {e}")
            raise
    
    def _setup_ego_vehicle(self):
        """Setup ego vehicle (Tesla Model 3)."""
        # Spawn location
        spawn_points = self.map.get_spawn_points()
        spawn_point = spawn_points[0] if spawn_points else carla.Transform()
        
        # Get vehicle blueprint
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter("tesla")[0]
        vehicle_bp.set_attribute("role_name", "hero")
        
        # Spawn vehicle
        self.ego_vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
        logger.info(f"Ego vehicle spawned at {spawn_point.location}")
    
    def _setup_sensors(self):
        """Setup sensors untuk ego vehicle."""
        blueprint_library = self.world.get_blueprint_library()
        
        # GNSS sensor (untuk position tracking)
        gnss_bp = blueprint_library.find("sensor.gnss.gnss")
        gnss_transform = carla.Transform(carla.Location(x=0, y=0, z=0))
        self.gnss_sensor = self.world.spawn_actor(
            gnss_bp, gnss_transform, attach_to=self.ego_vehicle
        )
        self.gnss_sensor.listen(self._on_gnss_data)
        
        # Collision sensor
        collision_bp = blueprint_library.find("sensor.other.collision")
        collision_transform = carla.Transform(carla.Location(x=0, y=0, z=0))
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, collision_transform, attach_to=self.ego_vehicle
        )
        self.collision_sensor.listen(self._on_collision)
        
        # IMU sensor (untuk acceleration/rotation)
        imu_bp = blueprint_library.find("sensor.other.imu")
        imu_transform = carla.Transform(carla.Location(x=0, y=0, z=0))
        self.imu_sensor = self.world.spawn_actor(
            imu_bp, imu_transform, attach_to=self.ego_vehicle
        )
        self.imu_sensor.listen(self._on_imu)
        
        logger.info("Sensors setup complete")
    
    def _on_gnss_data(self, gnss_data):
        """GNSS callback untuk track position."""
        self.current_location = self.ego_vehicle.get_location()
    
    def _on_collision(self, event):
        """Collision callback."""
        self.collision_detected = True
        logger.info("Collision detected!")
    
    def _on_imu(self, imu_data):
        """IMU callback untuk acceleration data."""
        pass  # Could be used untuk advanced state representation
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation state.
        
        Returns:
            State vector [v_t, th_t, st_t, he_t, lo_t, pr_t]
        """
        # Get vehicle kinematics
        velocity = self.ego_vehicle.get_velocity()
        v_t = np.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        v_t_normalized = v_t / self.max_velocity  # Normalized velocity
        
        # Get control states
        control = self.ego_vehicle.get_control()
        th_t = control.throttle
        st_t = control.steer
        
        # Get heading and lane information
        heading = self._get_heading()
        waypoint_heading = self._get_waypoint_heading()
        he_t = self._normalize_angle(heading - waypoint_heading)
        
        # Get lane offset
        lo_t = self._get_lane_offset()
        
        # Get progress (distance traveled in this step)
        current_location = self.ego_vehicle.get_location()
        if self.prev_location is not None:
            pr_t = np.sqrt(
                (current_location.x - self.prev_location.x)**2 +
                (current_location.y - self.prev_location.y)**2
            )
        else:
            pr_t = 0.0
        self.prev_location = current_location
        
        # Construct observation
        observation = np.array(
            [v_t_normalized, th_t, st_t, he_t, lo_t, pr_t],
            dtype=np.float32
        )
        
        return observation
    
    def _get_heading(self) -> float:
        """Get current heading angle dari kendaraan."""
        transform = self.ego_vehicle.get_transform()
        yaw = transform.rotation.yaw
        return np.radians(yaw)
    
    def _get_waypoint_heading(self) -> float:
        """Get heading angle dari waypoint selanjutnya."""
        if not self.waypoints or self.current_waypoint_index >= len(self.waypoints):
            return self._get_heading()
        
        current_waypoint = self.waypoints[self.current_waypoint_index]
        vehicle_location = self.ego_vehicle.get_location()
        
        dx = current_waypoint.transform.location.x - vehicle_location.x
        dy = current_waypoint.transform.location.y - vehicle_location.y
        
        heading = np.arctan2(dy, dx)
        return heading
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle ke range [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def _get_lane_offset(self) -> float:
        """Get offset dari lane center."""
        vehicle_location = self.ego_vehicle.get_location()
        
        try:
            waypoint = self.map.get_waypoint(vehicle_location)
            if waypoint is None:
                return 0.0
            
            # Distance dari vehicle ke lane center
            lane_center_x = waypoint.transform.location.x
            lane_center_y = waypoint.transform.location.y
            
            offset = np.sqrt(
                (vehicle_location.x - lane_center_x)**2 +
                (vehicle_location.y - lane_center_y)**2
            )
            
            # Determine sign berdasarkan position relative to lane
            lane_normal_x = -np.sin(np.radians(waypoint.transform.rotation.yaw))
            lane_normal_y = np.cos(np.radians(waypoint.transform.rotation.yaw))
            
            cross_product = (
                (vehicle_location.x - lane_center_x) * lane_normal_x +
                (vehicle_location.y - lane_center_y) * lane_normal_y
            )
            
            offset = offset if cross_product >= 0 else -offset
            return offset
        except:
            return 0.0
    
    def _compute_reward(self) -> float:
        """
        Compute reward untuk current step.
        
        R_t = v_t + 0.5*max(pr_t, 0) - 0.05|st_t| - 0.1|he_t| - 0.1|lo_t| + R_t^col
        """
        obs = self._get_observation()
        v_t, th_t, st_t, he_t, lo_t, pr_t = obs
        
        # Reward components
        speed_reward = v_t
        progress_reward = 0.5 * max(pr_t, 0)
        steer_penalty = -0.05 * abs(st_t)
        heading_penalty = -0.1 * abs(he_t)
        lane_penalty = -0.1 * abs(lo_t)
        
        # Collision penalty
        collision_penalty = -20.0 if self.collision_detected else 0.0
        
        reward = (
            speed_reward +
            progress_reward +
            steer_penalty +
            heading_penalty +
            lane_penalty +
            collision_penalty
        )
        
        return float(reward)
    
    def _update_waypoints(self):
        """Update waypoints untuk navigation."""
        vehicle_location = self.ego_vehicle.get_location()
        
        try:
            waypoint = self.map.get_waypoint(vehicle_location)
            if waypoint is None:
                return
            
            # Get next waypoints
            self.waypoints = []
            current_wp = waypoint
            for i in range(50):  # Generate 50 waypoints ahead
                next_wp_list = current_wp.next(2.0)
                if next_wp_list:
                    current_wp = next_wp_list[0]
                    self.waypoints.append(current_wp)
                else:
                    break
            
            # Update current waypoint index
            if self.current_waypoint_index < len(self.waypoints):
                curr_wp = self.waypoints[self.current_waypoint_index]
                distance = vehicle_location.distance(curr_wp.transform.location)
                if distance < 5.0:
                    self.current_waypoint_index += 1
        except:
            pass
    
    def reset(self, seed: Optional[int] = None, **kwargs):
        """Reset environment untuk episode baru."""
        super().reset(seed=seed)
        
        if self.world is None:
            self._connect_carla()
        
        # Destroy previous actors
        if self.ego_vehicle is not None:
            self.ego_vehicle.destroy()
        if self.collision_sensor is not None:
            self.collision_sensor.destroy()
        if self.gnss_sensor is not None:
            self.gnss_sensor.destroy()
        if self.imu_sensor is not None:
            self.imu_sensor.destroy()
        
        # Setup ego vehicle dan sensors
        self._setup_ego_vehicle()
        self._setup_sensors()
        self._update_waypoints()
        
        # Reset state tracking
        self.step_count = 0
        self.collision_detected = False
        self.episode_reward = 0.0
        self.episode_distance = 0.0
        self.prev_location = self.ego_vehicle.get_location()
        self.current_waypoint_index = 0
        
        # Tick world
        self.world.tick()
        
        # Get initial observation
        observation = self._get_observation()
        
        info = {
            "collision": False,
            "step": self.step_count,
            "distance": 0.0,
        }
        
        return observation, info
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step dalam environment.
        
        Args:
            action: Action dari agen (continuous untuk PPO, discrete untuk DQN)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Convert action ke throttle dan steer
        if self.discrete_actions:
            steer, throttle = self.discrete_action_map[action]
        else:
            steer, throttle = action[0], action[1]
        
        # Clamp ke valid range
        steer = np.clip(steer, -1.0, 1.0)
        throttle = np.clip(throttle, -1.0, 1.0)
        
        # Apply action ke vehicle
        control = carla.VehicleControl()
        control.steer = float(steer)
        control.throttle = float(max(throttle, 0.0))
        control.brake = float(max(-throttle, 0.0))
        
        self.ego_vehicle.apply_control(control)
        
        # Advance simulation
        for _ in range(self.frame_skip):
            self.world.tick()
        
        # Get new state dan reward
        observation = self._get_observation()
        reward = self._compute_reward()
        
        # Update tracking
        self.step_count += 1
        self.episode_reward += reward
        
        current_location = self.ego_vehicle.get_location()
        if self.prev_location is not None:
            distance = current_location.distance(self.prev_location)
            self.episode_distance += distance
        
        # Check termination conditions
        terminated = self.collision_detected or self.step_count >= self.max_steps
        truncated = self.step_count >= self.max_steps
        
        # Update waypoints
        self._update_waypoints()
        
        info = {
            "collision": self.collision_detected,
            "step": self.step_count,
            "distance": self.episode_distance,
            "reward": reward,
        }
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """Render environment."""
        if self.render_mode == "human":
            pass  # CARLA renders by default
    
    def close(self):
        """Close environment dan cleanup."""
        if self.ego_vehicle is not None:
            self.ego_vehicle.destroy()
        if self.collision_sensor is not None:
            self.collision_sensor.destroy()
        if self.gnss_sensor is not None:
            self.gnss_sensor.destroy()
        if self.imu_sensor is not None:
            self.imu_sensor.destroy()
        
        if self.world is not None:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        
        logger.info("Environment closed")
    
    def __del__(self):
        """Cleanup on deletion."""
        self.close()
