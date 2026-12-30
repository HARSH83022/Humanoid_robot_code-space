import gymnasium as gym
import numpy as np
import mujoco

class HumanoidEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("humanoid_control.xml")
        self.data = mujoco.MjData(self.model)

        self.action_space = gym.spaces.Box(-1, 1, (6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)

    def reset(self, seed=None):
        mujoco.mj_resetData(self.model, self.data)
        return self._obs(), {}

    def step(self, action):

        # 🔥 CONTROL SCALING (IMPORTANT)
        self.data.ctrl[:] = action * 0.3

        # simulate
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        obs = self._obs()
        reward = self._reward()
        done = self.data.qpos[2] < 0.4

        return obs, reward, done, False, {}

    def _obs(self):
        return np.concatenate([
            self.data.qpos[:6],
            self.data.qvel[:6]
        ])

    def _reward(self):
        forward = self.data.qvel[0]
        height = self.data.qpos[2]

        reward = 2 * forward
        reward += 1.5 * height

        # energy penalty
        reward -= 0.01 * np.sum(self.data.ctrl**2)

        return np.clip(reward, -10, 10)