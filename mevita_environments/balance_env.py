from random import seed
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import math
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.join(base_dir, "scene.xml")

class BipedBalanceEnv(gym.Env):
    """Custom Gymnasium Environment for balancing a MuJoCo Bipedal Robot."""
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None):
        super(BipedBalanceEnv, self).__init__()
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        print("The height of the torso is:", self.data.qpos[2])
        
        self.render_mode = render_mode
        self.viewer = None
        
        # Cache body IDs for feet
        self.r_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "R_foot_link")
        self.l_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "L_foot_link")
        
        # Get floor geom ID
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        
        # 2. Define Action Space (10 joint target angles)
        # Assuming position control boundaries are roughly -1.5 to 1.5 radians
        self.action_space = spaces.Box(low=-1.5, high=1.5, shape=(10,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32)



    def _get_obs(self):
        """Enhanced observation with contact and balance information."""
        # Joint states
        qpos = self.data.qpos[7:]
        qvel = self.data.qvel[6:]
        
        # Torso orientation
        pitch, roll = self._get_torso_pitch_roll()
        
        # Contact information (crucial!)
        right_foot_contact = self._check_foot_contact("R_foot_link")
        left_foot_contact = self._check_foot_contact("L_foot_link")
        
        # Torso linear velocity (helps predict falling)
        torso_vel = self.data.qvel[:3]
        
        return np.concatenate([
            qpos, qvel, 
            [pitch, roll],
            [right_foot_contact, left_foot_contact],
            torso_vel
        ]).astype(np.float32)
    
    def _get_torso_pitch_roll(self):
        """Our trusted orientation reader from previous steps."""
        try:
            sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "body_quat_sensor")
            adr = self.model.sensor_adr[sensor_id]
            w, x, y, z = self.data.sensordata[adr:adr+4]
            norm = math.sqrt(w*w + x*x + y*y + z*z)
            if norm == 0: return 0.0, 0.0
            w, x, y, z = w/norm, x/norm, y/norm, z/norm
            pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
            roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            return pitch, roll
        except Exception as e:
            print(f"Error occurred while calculating torso pitch and roll: {e}")
            return 0.0, 0.0
    
    def _check_foot_contact(self, body_name):
        """Check if foot has ground contact."""
        body_id = self.r_foot_id if body_name == "R_foot_link" else self.l_foot_id
        if body_id == -1:  # Body not found
            return 0.0
        
        for i in range(self.data.ncon):  # Use self.data.ncon instead of self.model.ncon
            contact = self.data.contact[i]
            # Check if either geom in the contact involves the floor (geom 0)
            geom1_body = self.model.geom_bodyid[contact.geom1]
            geom2_body = self.model.geom_bodyid[contact.geom2]
            
            # Check if foot body is in contact and involves the floor
            if (geom1_body == body_id and contact.geom2 == self.floor_id) or \
                (geom2_body == body_id and contact.geom1 == self.floor_id):
                return 1.0
        return 0.0

    def step(self, action):
        self.data.ctrl[:] = np.clip(action, -1.57, 1.57)
        mujoco.mj_step(self.model, self.data)

        if self.render_mode == "human":
            self.render()

        obs = self._get_obs()
        pitch, roll = self._get_torso_pitch_roll()
        torso_height = self.data.qpos[2]
        
        # ALLOW MORE NATURAL SWAYING FOR BALANCE
        r_alive = 2  # Increased - give consistent reward for staying alive
        
        # More forgiving height reward (allow ±0.1m variation)
        # r_height = np.exp(-abs(torso_height - 0.85)) * 0.5
        r_height = -np.abs(torso_height - 0.88)
        
        
        # CRITICAL FIX: Much gentler tilt penalty to allow dynamic balancing
        # Change coefficient from 20.0 to 5.0, and reduce weight
        r_tilt = (np.exp(-pitch**2) + np.exp(-roll**2)) * 0.5
        
        # Encourage movement - reduce action penalty so robot can move freely
        r_quad_ctrl = -np.sum(np.square(action)) * 0.001  # Reduced from 0.005
        
        # Contact reward
        contacts = obs[-5] + obs[-4]
        r_contact = contacts * 0.1  # Increased - reward ground contact more
        
        # Small penalty for excessive COM velocity
        com_vel = np.linalg.norm(obs[-3:])
        r_smooth = -com_vel * 0.05  # Reduced from 0.1
        
        reward = r_alive + r_height + r_tilt + r_quad_ctrl + r_contact + r_smooth
        # reward = r_alive + r_tilt + r_contact 
        
        # More generous termination - let it try recovering
        terminated = bool(
            torso_height < 0.50 or 
            abs(pitch) > 1.4 or 
            abs(roll) > 1.4
        )
        
        return obs, reward, terminated, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        
        # More exploration during initialization
        self.data.qpos[7:] += np.random.uniform(-0.2, 0.2, size=10)
        
        # Add random torso perturbation to teach robustness
        if np.random.random() > 0.7:
            self.data.qpos[3:7] += np.random.normal(0, 0.1, 4)
            self.data.qpos[3:7] /= np.linalg.norm(self.data.qpos[3:7])
        
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                from mujoco.viewer import launch_passive
                self.viewer = launch_passive(self.model, self.data)
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()