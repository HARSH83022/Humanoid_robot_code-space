import mujoco
import mujoco.viewer

# Load URDF directly
model = mujoco.MjModel.from_xml_path("D:\\Prompt_class\\humnoid\\humanoid_mujoco_safe.urdf")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)