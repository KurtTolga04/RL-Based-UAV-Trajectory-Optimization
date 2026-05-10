import gymnasium as gym
from gymnasium import spaces
import numpy as np

class UAVTimeDependentEnv(gym.Env):
    def __init__(self):
        super(UAVTimeDependentEnv, self).__init__()

        
        self.nodes = np.array([
            [20.0, 20.0], [80.0, 20.0], [50.0, 50.0], [20.0, 80.0], [80.0, 80.0]
        ], dtype=np.float32)
        
        self.action_space = spaces.Discrete(5)

        self.observation_space = spaces.Box(
            low=0.0, high=2000.0, shape=(12,), dtype=np.float32
        )

        
        self.uav_speed = 10.0 
        self.sensor_power_drain = 0.5 

        self.state = None
        self.steps = 0
        self.max_steps = 200

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.uav_pos = np.array([0.0, 0.0], dtype=np.float32)
        self.aois = np.zeros(5, dtype=np.float32)
        self.batteries = np.full(5, 100.0, dtype=np.float32)
        self.steps = 0
        self._update_state()
        return self.state, {}

    def _update_state(self):
        self.state = np.concatenate([self.uav_pos, self.aois, self.batteries]).astype(np.float32)

    def step(self, action):
        self.steps += 1
        
        target_node = self.nodes[action]
        distance = np.linalg.norm(self.uav_pos - target_node)
        time_elapsed = distance / self.uav_speed 
        
        self.uav_pos = np.copy(target_node) 
        self.aois += time_elapsed 
        self.batteries -= (self.sensor_power_drain * time_elapsed)
        self.aois[action] = 0.0 

        reward = -np.sum(self.aois) * 0.1 

        terminated = False
        if np.any(self.batteries <= 0):
            reward -= 500
            terminated = True 

        truncated = self.steps >= self.max_steps
        
        self._update_state()
        return self.state, reward, terminated, truncated, {}