import time
import mujoco
import mujoco.viewer
import os

# Get the directory where balance_env.py is located
base_dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.join(base_dir, "scene.xml")

# Load the model using the absolute path
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
actuator_names = [
    "R_hip_y", "R_hip_r", "R_hip_p", "R_knee_p", "R_ankle_p",
    "L_hip_y", "L_hip_r", "L_hip_p", "L_knee_p", "L_ankle_p"
]
print("The height of the torso is:", data.qpos[2])
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        for name in actuator_names:
            actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            
            # Target 0.0 radians (straight standing angle) for all joints
            data.ctrl[actuator_id] = 0.0

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)  # Sleep for the duration of the timestep to maintain real-time simulation

