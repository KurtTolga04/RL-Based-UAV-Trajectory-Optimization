import numpy as np
from src.envs.uav_env import UAVTimeDependentEnv
from src.models.dqn_agent import DQNAgent
import torch
import os
from src.utils.visualization import plot_learning_curve 

print(torch.cuda.is_available())

def train():
    model_dir = 'src/data/models'
    os.makedirs(model_dir, exist_ok=True)
    
    env = UAVTimeDependentEnv()
    
    state_size = env.observation_space.shape[0] 
    action_size = env.action_space.n
    
    agent = DQNAgent(state_size=state_size, action_size=action_size, seed=42)
    
    n_episodes = 5000
    max_t = 200
    eps = 1.0
    eps_end = 0.01
    eps_decay = 0.999
    
    scores = []

    print("="*60)
    print(f" TRAINING STARTED - Using device: {agent.device}")
    print("="*60)

    for i_episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        score = 0
        
        for t in range(max_t):
            action = agent.act(state, eps)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.step(state, action, reward, next_state, done)
            
            state = next_state
            score += reward
            
            if done:
                break
        
        scores.append(score)
        eps = max(eps_end, eps_decay * eps)
        
        if i_episode % 100 == 0:
            avg_score = np.mean(scores[-100:])
            print(f"Episode {i_episode}\tAverage Score: {avg_score:.2f}\tEpsilon: {eps:.3f}")
            
            save_path = os.path.join(model_dir, 'checkpoint.pth')
            torch.save(agent.qnetwork_local.state_dict(), save_path)
            print(f"Model saved to {save_path}")

    print("\n Training Complete!")
    plot_learning_curve(scores)
    return scores
    

if __name__ == "__main__":
    train()