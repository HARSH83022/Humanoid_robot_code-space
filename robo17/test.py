from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize
)
from agum_env import AgumEnv

import mujoco.viewer
import time

env = DummyVecEnv([
    lambda: AgumEnv()])

env = VecNormalize.load(
    "vec_normalize.pkl",
    env)

env.training = False
env.norm_reward = False

model = SAC.load("agum_walk")

obs = env.reset()

real_env = env.envs[0]
with mujoco.viewer.launch_passive(
    real_env.model,
    real_env.data
) as viewer:

    while viewer.is_running():

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, _, _, _ = env.step(action)

        viewer.sync()

        time.sleep(
            real_env.model.opt.timestep
        )
