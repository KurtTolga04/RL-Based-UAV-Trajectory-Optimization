import torch
import numpy as np
import matplotlib.pyplot as plt
import time 
from src.envs.uav_env import UAVTimeDependentEnv
from src.models.dqn_agent import DQNAgent
from src.utils.visualization import plot_uav_state, plot_aoi_and_battery_history, plot_action_distribution

def evaluate():
    env = UAVTimeDependentEnv()
    agent = DQNAgent(state_size=12, action_size=5)
    
    model_path = 'src/data/models/checkpoint.pth'
    try:
        agent.qnetwork_local.load_state_dict(torch.load(model_path, weights_only=True))
        agent.qnetwork_local.eval()
        print("Model has been loaded successfully.")
    except Exception as e:
        print(f"Model loading error: {e}")
        return

    state, _ = env.reset()
    path_history = [state[0:2].copy()]
    
    plt.ion() 
    fig = plt.figure(figsize=(10, 8))
    
    print("UAV is starting its mission...")

    aoi_history = []
    battery_history = []
    action_history = []

    total_reward = 0
    for t in range(200): 
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(agent.device)
            q_values = agent.qnetwork_local(state_tensor)
            action = np.argmax(q_values.cpu().data.numpy())
        
        print(f"Step: {t} | Action: {action} | Battery: {state[7]:.1f} | AoI: {state[2]:.1f}")

        next_state, reward, done, truncated, _ = env.step(action)
        total_reward += reward
        
        uav_pos = next_state[0:2]
        aois = next_state[2:7]
        batteries = next_state[7:12]
        path_history.append(uav_pos.copy())
        
        aoi_history.append(state[2:7].copy())       
        battery_history.append(state[7:12].copy())  
        action_history.append(action)               
        
        plt.clf() 
        plot_uav_state(env.nodes, uav_pos, aois, batteries, path_history, step=t)
        plt.pause(0.1) 
        
        state = next_state
        if done or truncated:
            print("UAV mission completed (Done/Truncated).")
            break
            
    print(f"Final Score: {total_reward:.2f}")
    
    plt.ioff()
    plt.close()

    print("Evaluating metrics and generating graphs...")
    
    plot_aoi_and_battery_history(aoi_history, battery_history)
    plot_action_distribution(action_history)
    
    print("All evaluation graphs saved successfully to 'data/results/'!")

if __name__ == "__main__":
    evaluate()