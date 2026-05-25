import torch
import numpy as np
import matplotlib.pyplot as plt
import time 
import os
from src.envs.uav_env import UAVTimeDependentEnv
from src.models.dqn_agent import DQNAgent

def run_monte_carlo_test(num_episodes=100):
    print("\n" + "="*75)
    print(f" RUNNING MONTE CARLO VALIDATION TEST - {num_episodes} EPISODES")
    print("="*75)
    
    env = UAVTimeDependentEnv()
    
    state_size = env.observation_space.shape[0]  
    action_size = env.action_space.n             
    
    agent = DQNAgent(state_size=state_size, action_size=action_size)
    
    model_path = 'src/data/models/checkpoint.pth'
    try:
        agent.qnetwork_local.load_state_dict(torch.load(model_path, weights_only=True))
        agent.qnetwork_local.eval()
        print("Brain (checkpoint.pth) loaded successfully. Stripping UI and starting heavy stress test...")
    except Exception as e:
        print(f"Model loading error: {e}")
        return

    all_episode_rewards = []
    all_episode_steps = []
    success_count = 0  

    start_time = time.time()

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        step_count = 0
        
        for t in range(200):
            step_count += 1
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(agent.device)
                q_values = agent.qnetwork_local(state_tensor)
                action = np.argmax(q_values.cpu().data.numpy())
            
            next_state, reward, done, truncated, _ = env.step(action)
            episode_reward += reward
            
            state = next_state
            if done or truncated:
                if truncated:
                    success_count += 1
                break
        
        all_episode_rewards.append(episode_reward)
        all_episode_steps.append(step_count)
        
        if (episode + 1) % 10 == 0:
            print(f"Progress: {episode+1}/{num_episodes} | Batch Avg Reward: {np.mean(all_episode_rewards[-10:]):.1f} | Batch Avg Steps: {np.mean(all_episode_steps[-10:]):.1f}")

    total_test_time = time.time() - start_time
    success_rate = (success_count / num_episodes) * 100

    print("\n" + "="*60)
    print(" FINAL BENCHMARK REPORT")
    print("="*60)
    print(f"Total Computation Time : {total_test_time:.2f} seconds")
    print(f"Total Test Scenarios   : {num_episodes} random maps")
    print(f"Mission Success Rate   : %{success_rate:.1f} (Survived full 200 steps)")
    print(f"Average System Reward  : {np.mean(all_episode_rewards):.2f} (± {np.std(all_episode_rewards):.2f})")
    print(f"Average Lifespan Steps : {np.mean(all_episode_steps):.1f} / 200")
    print("="*60)

    plot_monte_carlo_distribution(all_episode_rewards, all_episode_steps)

def plot_monte_carlo_distribution(rewards, steps, filename='src/data/results/monte_carlo_benchmark.png'):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.hist(rewards, bins=15, color='#4a90e2', alpha=0.8, edgecolor='black')
    ax1.axvline(np.mean(rewards), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rewards):.1f}')
    ax1.set_title('Total Reward Distribution Across Random Maps')
    ax1.set_xlabel('Total Reward')
    ax1.set_ylabel('Frequency')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.boxplot(steps, vert=False, patch_artist=True, 
                boxprops=dict(facecolor='#7ed321', color='green'),
                medianprops=dict(color='red', linewidth=2))
    ax2.set_title('UAV Survival Steps (Max 200)')
    ax2.set_xlabel('Steps')
    ax2.set_yticks([])
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"\n Benchmark summary graph successfully saved to: {filename}")

if __name__ == "__main__":
    run_monte_carlo_test(num_episodes=100)