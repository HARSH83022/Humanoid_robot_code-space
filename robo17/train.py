from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize)
from agum_env import AgumEnv

print("AGUM TRAINING STARTED")

env = DummyVecEnv([
    lambda: AgumEnv()
])

env = VecNormalize(
    env,
    norm_obs=True,
    norm_reward=True
)

model = SAC(
    "MlpPolicy",
    env,
    verbose=1,

    learning_rate=3e-4,

    buffer_size=1_000_000,

    learning_starts=10000,

    batch_size=256,

    tau=0.005,

    gamma=0.99,

    train_freq=1,

    gradient_steps=1
)
model.learn(
    total_timesteps=2_000_000
)
model.save("agum_walk")

env.save("vec_normalize.pkl")

print("TRAINING COMPLETE")