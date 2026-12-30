from stable_baselines3 import PPO
from agum_env import AgumEnv

print("🟢 Training STANDING...")

env = AgumEnv(mode="stand")

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=300000)

model.save("humanoid_stand")

print("✅ Standing model saved!")