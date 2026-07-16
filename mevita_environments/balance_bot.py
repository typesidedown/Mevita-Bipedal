import numpy as np
import math
import time
import mujoco
import mujoco.viewer
import os

# Get the directory where balance_env.py is located
base_dir = os.path.dirname(os.path.abspath(__file__))
xml_path = os.path.join(base_dir, "scene.xml")
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

actuators = [
    "R_hip_y", "R_hip_r", "R_hip_p", "R_knee_p", "R_ankle_p",
    "L_hip_y", "L_hip_r", "L_hip_p", "L_knee_p", "L_ankle_p"
]

def get_torso_pitch_roll(data, sensor_name="body_quat_sensor"):
    """Converts the MuJoCo sensor quaternion into Pitch and Roll angles in radians."""
    try:
        sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
        adr = model.sensor_adr[sensor_id]
        # MuJoCo quaternions are [w, x, y, z]
        w, x, y, z = data.sensordata[adr:adr+4]
        
        # Calculate pitch (forward/backward tilt)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (w * y - z * x)
        pitch = math.asin(sinp) if abs(sinp) <= 1 else math.copysign(math.pi/2, sinp)
        
        return pitch, roll, w, x, y, z
    except Exception:
        # Fallback if sensor isn't configured: read the global root orientation directly
        return 0.0, 0.0
    
default_pose = {
    "R_hip_y": 0.0, "R_hip_r": 0.0, "R_hip_p": 0.1, "R_knee_p": -0.2, "R_ankle_p": 0.1,
    "L_hip_y": 0.0, "L_hip_r": 0.0, "L_hip_p": 0.1, "L_knee_p": -0.2, "L_ankle_p": 0.1
}

# Balance Feedback Gains (Tune these to change how aggressively it fights tilts)
K_pitch = 2.0  # Adjusts hip/knee/ankle pitch based on forward/back tilt
K_roll  = 0.0  # Adjusts hip roll based on side-to-side tilt


with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():

        pitch, roll, w, x, y, z = get_torso_pitch_roll(data)
        pitch_correction = K_pitch * pitch
        roll_correction = K_roll * roll

        print(f"Quaternion: w={w:.3f}, x={x:.3f}, y={y:.3f}, z={z:.3f}")
        print(f"Pitch: {math.degrees(pitch):.2f} deg, Roll: {math.degrees(roll):.2f} deg, Pitch Corr: {math.degrees(pitch_correction):.2f} deg, Roll Corr: {math.degrees(roll_correction):.2f} deg")
        

        for name in actuators:
            actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            target = default_pose[name]

            # Apply pitch correction to hip and knee pitch joints
            if "hip_p" in name:
                target += pitch_correction
            elif "knee_p" in name:
                target += pitch_correction  # Knees bend opposite to hips for balance
            
            # Apply roll correction to hip roll joints
            if "hip_r" in name:
                target += roll_correction

            data.ctrl[actuator_id] = target

            if "ankle_p" in name:
                target += pitch_correction * 0.5  # Ankle correction is smaller than hip/knee
                data.ctrl[actuator_id] = target



        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)  