import time
import mujoco
import numpy as np
from balance_env import BipedBalanceEnv  # Imports your custom class

# 1. Instantiate your environment in human mode so you can visually cross-check
env = BipedBalanceEnv(render_mode="human")
obs, _ = env.reset()

print("==================================================")
print("          MUJOCO JOINT MAPPING VERIFIER           ")
print("==================================================")
print(f"Total Actuators (Action Space): {env.action_space.shape[0]}")
print(f"Total Observations Space Size: {env.observation_space.shape[0]}")
print("--------------------------------------------------\n")

# List of your actuator names in the exact order they are ordered in your XML/list
actuator_names = [
    "R_hip_y", "R_hip_r", "R_hip_p", "R_knee_p", "R_ankle_p",
    "L_hip_y", "L_hip_r", "L_hip_p", "L_knee_p", "L_ankle_p"
]

# We know from your setup: 
# Obs [0:10] -> Joint Positions
# Obs [10:20] -> Joint Velocities

for i, name in enumerate(actuator_names):
    print(f"🤖 Testing Actuator [{i}]: '{name}'...")
    print("   -> Watch the MuJoCo viewer window! Only this joint should move.")
    
    # Reset environment to baseline
    obs, _ = env.reset()
    
    # Create an action vector of all zeros, except a large positive target for the current joint
    action = np.zeros(env.action_space.shape[0])
    action[i] = 1.0  # Command 1.0 radian (~57 degrees) deflection
    
    # Step the simulation for a few frames to let the physics engine move the joint
    for _ in range(25):
        next_obs, reward, terminated, truncated, _ = env.step(action)
        env.render()
        time.sleep(0.09)
        
    # Break down the observation vector parts
    observed_positions = next_obs[0:10]
    observed_velocities = next_obs[10:20]
    
    # Find which observation indices changed the most from zero
    detected_pos_idx = np.argmax(np.abs(observed_positions))
    detected_vel_idx = np.argmax(np.abs(observed_velocities))
    
    # Print diagnostic report for this joint
    print(f"   📊 Position Match: Action Index [{i}] triggered Obs Index [{detected_pos_idx}] (Value: {observed_positions[detected_pos_idx]:.3f} rad)")
    print(f"   📊 Velocity Match: Action Index [{i}] triggered Obs Index [{detected_vel_idx + 10}] (Value: {observed_velocities[detected_vel_idx]:.3f} rad/s)")
    
    if detected_pos_idx == i:
        print("   ✅ SUCCESS: Mapping matches perfectly.")
    else:
        print(f"   ❌ MISMATCH DETECTED! Expected Obs Index [{i}], but Obs Index [{detected_pos_idx}] reacted instead.")
    print("-" * 50)

print([env.model.actuator(i).name for i in range(env.model.nu)])

env.close()
print("\nVerification Complete.")