import time
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from train_robot import AgumEnv 

print("Loading environment...")
env = AgumEnv()

print("Actuators:", env.model.nu)

print("Loading trained model...")
model = PPO.load("agum_bipedal_brain")

obs, _ = env.reset()

print("🚀 Simulation running...")

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    while viewer.is_running():

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, done, _, _ = env.step(action)

        print("Height:", env.data.qpos[2], "Forward:", env.data.qvel[0])

        viewer.sync()
        time.sleep(0.01)

        if done:
            print("⚠️ Fell — Reset")
            obs, _ = env.reset()