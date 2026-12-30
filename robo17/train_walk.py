from stable_baselines3 import PPO
from agum_env import AgumEnv

print("🔴 Training WALKING...")

env = AgumEnv(mode="walk")

model = PPO.load("humanoid_stand")

model.set_env(env)

model.learn(total_timesteps=1000000)

model.save("humanoid_walk")

print("✅ Walking model saved!")