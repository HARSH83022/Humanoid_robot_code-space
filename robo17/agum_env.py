import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
xml_string = r"""
<mujoco model="AgumHumanoid">

    <compiler angle="degree" coordinate="local" inertiafromgeom="true"/>
    
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <default>

        <geom
            type="capsule"
            contype="1"
            conaffinity="1"
            friction="1.5 0.1 0.1"
            rgba="0.2 0.6 0.8 1"/>

        <joint
            limited="true"
            damping="6"
            armature="0.02"/>

        <position
            kp="150"
            kv="35"
            forcerange="-120 120"/>

    </default>

    <worldbody>

        <light pos="0 0 3"/>

        <geom
            type="plane"
            size="10 10 0.1"
            rgba="0.9 0.9 0.9 1"/>

        <!-- ================= TORSO ================= -->

        <body name="torso" pos="0 0 0.72">

            <freejoint/>

            <geom
                type="box"
                size="0.11 0.05 0.15"
                mass="2"/>

            <!-- ================= LEFT LEG ================= -->

            <body name="left_hip" pos="0.08 0 -0.15">

                <joint
                    name="left_hip_roll"
                    axis="1 0 0"
                    range="-20 20"/>

                <joint
                    name="left_hip_pitch"
                    axis="0 1 0"
                    range="-45 45"/>

                <geom
                    size="0.03 0.11"
                    pos="0 0 -0.11"
                    mass="0.5"/>

                <body name="left_knee_body" pos="0 0 -0.22">

                    <joint
                        name="left_knee"
                        axis="0 1 0"
                        range="0 90"/>

                    <geom
                        size="0.025 0.10"
                        pos="0 0 -0.10"
                        mass="0.4"/>

                    <body name="left_ankle_body" pos="0 0 -0.20">

                        <joint
                            name="left_ankle"
                            axis="0 1 0"
                            range="-20 20"/>

                        <geom
                            size="0.02 0.03"
                            pos="0 0 -0.03"
                            mass="0.2"/>

                        <body name="left_foot" pos="0 0 -0.06">

                            <geom
                                type="box"
                                size="0.05 0.09 0.015"
                                mass="0.2"
                                rgba="0.1 0.8 0.2 1"/>

                        </body>

                    </body>

                </body>

            </body>

            <!-- ================= RIGHT LEG ================= -->

            <body name="right_hip" pos="-0.08 0 -0.15">

                <joint
                    name="right_hip_roll"
                    axis="1 0 0"
                    range="-20 20"/>

                <joint
                    name="right_hip_pitch"
                    axis="0 1 0"
                    range="-45 45"/>

                <geom
                    size="0.03 0.11"
                    pos="0 0 -0.11"
                    mass="0.5"/>

                <body name="right_knee_body" pos="0 0 -0.22">

                    <joint
                        name="right_knee"
                        axis="0 1 0"
                        range="0 90"/>

                    <geom
                        size="0.025 0.10"
                        pos="0 0 -0.10"
                        mass="0.4"/>

                    <body name="right_ankle_body" pos="0 0 -0.20">

                        <joint
                            name="right_ankle"
                            axis="0 1 0"
                            range="-20 20"/>

                        <geom
                            size="0.02 0.03"
                            pos="0 0 -0.03"
                            mass="0.2"/>

                        <body name="right_foot" pos="0 0 -0.06">

                            <geom
                                type="box"
                                size="0.05 0.09 0.015"
                                mass="0.2"
                                rgba="0.1 0.8 0.2 1"/>

                        </body>

                    </body>

                </body>

            </body>

        </body>

    </worldbody>

    <!-- ================= ACTUATORS ================= -->

    <actuator>

        <position joint="left_hip_roll" ctrlrange="-0.5 0.5"/>
        <position joint="left_hip_pitch" ctrlrange="-0.8 0.8"/>
        <position joint="left_knee" ctrlrange="0 1.2"/>
        <position joint="left_ankle" ctrlrange="-0.5 0.5"/>

        <position joint="right_hip_roll" ctrlrange="-0.5 0.5"/>
        <position joint="right_hip_pitch" ctrlrange="-0.8 0.8"/>
        <position joint="right_knee" ctrlrange="0 1.2"/>
        <position joint="right_ankle" ctrlrange="-0.5 0.5"/>

    </actuator>

</mujoco>
"""
class AgumEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.data = mujoco.MjData(self.model)

        self.n_actions = 8

        self.action_space = spaces.Box(
            low=-1,
            high=1,
            shape=(self.n_actions,),
            dtype=np.float32
        )

        obs_size = self.model.nq + self.model.nv

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.frame_skip = 5

        self.prev_action = np.zeros(self.n_actions)

        self.base_pose = np.array([
            0.0,
            -0.1,
            0.2,
            -0.1,

            0.0,
            -0.1,
            0.2,
            -0.1
        ])

    def step(self, action):

        x_before = self.data.qpos[0]

        t = self.data.time

        freq = 3.0

        left_hip = 0.35 * np.sin(freq * t)
        right_hip = 0.35 * np.sin(freq * t + np.pi)

        left_knee = 0.45 * np.sin(freq * t + np.pi / 2)
        right_knee = 0.45 * np.sin(freq * t + np.pi + np.pi / 2)

        left_ankle = 0.2 * np.sin(freq * t + np.pi / 2)
        right_ankle = 0.2 * np.sin(freq * t + np.pi + np.pi / 2)

        walk_pose = self.base_pose.copy()

        # LEFT LEG
        walk_pose[1] += left_hip
        walk_pose[2] += left_knee
        walk_pose[3] += left_ankle

        # RIGHT LEG
        walk_pose[5] += right_hip
        walk_pose[6] += right_knee
        walk_pose[7] += right_ankle
        target = walk_pose + action * 0.03

        target = np.clip(target, -1.0, 1.0)

        self.data.ctrl[:] = target

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)


        obs = self._get_obs()


        height = self.data.qpos[2]

        if height < 0.45:
            return obs, -100, True, False, {}

        if abs(self.data.qpos[1]) > 0.5:
            return obs, -100, True, False, {}

        x_after = self.data.qpos[0]

        forward_vel = (
            (x_after - x_before)
            / (self.model.opt.timestep * self.frame_skip)
        )

        upright = self.data.xmat[1][8]

        # FOOT HEIGHTS
        left_foot_id = self.model.body("left_foot").id
        right_foot_id = self.model.body("right_foot").id

        left_z = self.data.xpos[left_foot_id][2]
        right_z = self.data.xpos[right_foot_id][2]
        step_reward = 0

        if left_z > 0.05:
            step_reward += 1
        if right_z > 0.05:
            step_reward += 1
        com_x = self.data.subtree_com[1][0]

        left_x = self.data.xpos[left_foot_id][0]
        right_x = self.data.xpos[right_foot_id][0]

        foot_center = (left_x + right_x) / 2

        balance = -abs(com_x - foot_center)
        smooth_penalty = np.sum(
            (action - self.prev_action) ** 2
        )

        self.prev_action = action.copy()

        reward = (
            5.0 * upright
            + 3.0 * height
            + 4.0 * forward_vel
            + 2.0 * balance
            + 1.5 * step_reward
            - 0.05 * smooth_penalty
        )

        return obs, reward, False, False, {}

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        # ROOT POSITION

        self.data.qpos[0] = 0
        self.data.qpos[1] = 0
        self.data.qpos[2] = 0.72

        # BASE POSE

        self.data.qpos[7:] = self.base_pose

        # SMALL NOISE

        self.data.qpos[7:] += np.random.uniform(
            -0.01,
            0.01,
            size=8
        )

        self.data.qvel[:] = 0

        self.prev_action = np.zeros(self.n_actions)

        return self._get_obs(), {}
    def _get_obs(self):

        return np.concatenate([
            self.data.qpos,
            self.data.qvel
        ]).astype(np.float32)