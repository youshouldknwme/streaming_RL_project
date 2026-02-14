import metaworld
import gymnasium as gym
import numpy as np

class StepBasedContinualEnv(gym.Wrapper):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, task_names, steps_per_task=1_000_000):
        self.ml_all = metaworld.MT50()
        self.task_names = task_names
        self.num_tasks = len(task_names)
        self.steps_per_task = steps_per_task
        self.current_idx = 0
        self.total_steps = 0
        # 첫 번째 태스크 초기화
        self.env = self._load_env(self.current_idx)
        super().__init__(self.env)

        obs_shape = self.env.observation_space.shape
        self.observation_space = gym.spaces.Box( 
                low = -np.inf, high = np.inf, shape = obs_shape, dtype = np.float32)

    def _load_env(self, idx):
        name = self.task_names[idx]
        env_cls = self.ml_all.train_classes[name]
        env = env_cls()
        env.max_path_length = 150

        task = [t for t in self.ml_all.train_tasks if t.env_name == name][0]
        env.set_task(task)
        return env

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total_steps += 1
        
        if self.total_steps % self.steps_per_task == 0:
            if self.current_idx < self.num_tasks - 1:
                self.current_idx += 1
                self.env = self._load_env(self.current_idx)
                
                truncated = True 
        
        return obs.astype(np.float32), reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs.astype(np.float32), info
