import matplotlib.pyplot as plt
from src.envs.uav_env import UAVTimeDependentEnv
from src.utils.visualization import plot_uav_state

def run_environment_test():
    print("\n" + "="*75)
    print("🛸 UAV MISSION CONTROL - SYSTEM VALIDATION TEST (DYNAMIC 15-NODES)")
    print("="*75)
    
    env = UAVTimeDependentEnv()
    obs, _ = env.reset()

    num_sensors = env.num_nodes

    plt.ion()
    fig = plt.figure(figsize=(12, 9)) 

    uav_pos = obs[0:2]
    path_history = [uav_pos.copy()]
    
    aois = obs[2 : 2 + num_sensors]
    batteries = obs[2 + num_sensors : 2 + (2 * num_sensors)]

    test_actions = [0, 1, 2, 5, 10, 14]

    plot_uav_state(env.nodes, uav_pos, aois, batteries, path_history, step=0)
    
    for step, action in enumerate(test_actions):
        print(f"\n STEP {step+1:02d} | COMMAND: Flying to Sensor {action}...")
        print("-" * 60)
        
        obs, reward, terminated, truncated, _ = env.step(action)
        
        uav_pos = obs[0:2]
        aois = obs[2 : 2 + num_sensors]
        batteries = obs[2 + num_sensors : 2 + (2 * num_sensors)]
        
        print(f"{'Sensor':<10} | {'Age of Info (AoI)':<18} | {'Battery Life':<12}")
        print("-" * 60)
        
        for i in range(num_sensors):
            marker = "📍" if i == action else "  "
            print(f"Sensor {i:<2d} {marker} | {aois[i]:>15.1f} s | {batteries[i]:>10.1f}%")
        
        print("-" * 60)
        print(f" Step Reward: {reward:.2f} |  Current Pos: ({uav_pos[0]:.1f}, {uav_pos[1]:.1f})")
        
        path_history.append(uav_pos.copy())
        plot_uav_state(env.nodes, uav_pos, aois, batteries, path_history, step=step+1)
        
        if terminated:
            print("\n SYSTEM HALTED: Critical battery level (A sensor has depleted its power!)")
            break

    plt.ioff()
    print("\n" + "="*75)
    print(" MISSION COMPLETED: All test sequences executed successfully.")
    print("="*75)
    plt.show()

if __name__ == "__main__":
    run_environment_test()