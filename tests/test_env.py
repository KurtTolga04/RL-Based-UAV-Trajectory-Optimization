import matplotlib.pyplot as plt
from src.envs.uav_env import UAVTimeDependentEnv
from src.utils.visualization import plot_uav_state

def run_environment_test():
    print("\n" + "="*75)
    print("🛸 UAV MISSION CONTROL - SYSTEM VALIDATION TEST")
    print("="*75)
    
    env = UAVTimeDependentEnv()
    obs, _ = env.reset()

    plt.ion()
    fig = plt.figure(figsize=(10, 8))

    uav_pos = obs[0:2]
    path_history = [uav_pos.copy()]
    test_actions = [0, 1, 2, 3, 4]

    plot_uav_state(env.nodes, uav_pos, obs[2:7], obs[7:12], path_history, step=0)
    
    for step, action in enumerate(test_actions):
        print(f"\n STEP {step+1:02d} | COMMAND: Flying to Sensor {action}...")
        print("-" * 55)
        
        obs, reward, terminated, truncated, _ = env.step(action)
        
        uav_pos = obs[0:2]
        aois = obs[2:7]
        batteries = obs[7:12]
        
        print(f"{'Sensor':<10} | {'Age of Info (AoI)':<18} | {'Battery Life':<12}")
        print("-" * 55)
        for i in range(5):
            marker = "📍" if i == action else "  "
            print(f"Sensor {i} {marker} | {aois[i]:>15.1f} s | {batteries[i]:>10.1f}%")
        
        print("-" * 55)
        print(f"💰 Step Reward: {reward:.2f} | 📍 Current Pos: ({uav_pos[0]:.1f}, {uav_pos[1]:.1f})")
        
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