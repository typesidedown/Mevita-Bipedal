import gymnasium as gym
from stable_baselines3 import PPO, SAC
from mevita_environments.balance_env import BipedBalanceEnv

# Load environment in human rendering mode
env = BipedBalanceEnv(render_mode="human")

# Load your trained policy model
model = SAC.load("biped_sac_balance_model")

obs, info = env.reset()
while True:
    # Use the neural network to predict the next joint position targets
    action, _states = model.predict(obs, deterministic=True)
    
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        obs, info = env.reset()