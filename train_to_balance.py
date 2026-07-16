from stable_baselines3 import PPO
from mevita_environments.balance_env import BipedBalanceEnv
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import SAC

def make_env():
    """Factory function to create environments"""
    def _init():
        return BipedBalanceEnv(render_mode="human")  # No rendering during training
    return _init

# 1. Instantiate your custom environment
if __name__ == '__main__':
    # 1. Instantiate your custom environment
    num_envs = 4
    env = SubprocVecEnv([make_env() for _ in range(num_envs)])

    # # 2. Create and train model
    # model = PPO(
    #     "MlpPolicy", 
    #     env, 
    #     verbose=1, 
    #     learning_rate=1e-4, 
    #     n_steps=1024,
    #     batch_size=64, 
    #     n_epochs=5, #number of epochs to update the policy
    #     gamma=0.98, #the discount factor for future rewards
    #     gae_lambda=0.95, #the GAE lambda parameter for advantage estimation
    #     ent_coef=0.02, #the entropy coefficient in the loss function
    #     vf_coef=0.5, #the value function coefficient in the loss function
    #     clip_range=0.2, #the clipping range for the policy loss
    #     tensorboard_log="./ppo_balance_tensorboard/",
    #     device="cpu" 
    # )

    # model = SAC(
    #     "MlpPolicy", 
    #     env, 
    #     verbose=1, 
    #     learning_rate=1e-3, 
    #     batch_size=128,
    #     gamma=0.99, #the discount factor for future rewards
    #     tau=0.005, #the target smoothing coefficient (for soft updates)
    #     ent_coef=0.02, #the entropy coefficient in the loss function
    #     tensorboard_log="./ppo_balance_tensorboard/",
    #     device="cpu" 
    # )

    model = SAC.load("biped_sac_balance_model", env=env, device="cpu", verbose=1)


    # 3. Start Training!
    print("Starting RL Training Loop with 2 parallel environments...")
    model.learn(total_timesteps=1000000)

    # 4. Save the trained weight policy
    model.save("biped_sac_balance_model")
    print("Model saved safely.")
    env.close()