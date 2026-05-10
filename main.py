from src.envs.uav_env import UAVTimeDependentEnv

def main():
    print("="*50)
    print("🚀 UAV Trajectory Optimization - Core Logic Test")
    print("="*50)
    
    env = UAVTimeDependentEnv()
    obs, _ = env.reset()

    total_reward = 0
    step_count = 0
    
    # Maksimum adıma ulaşana kadar rastgele dolaş
    while True:
        # Rastgele bir hedefe uç (0, 1, 2, 3 veya 4)
        action = env.action_space.sample()
        
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        step_count += 1
        
        print(f"Adım {step_count:02d} | Hedef: Node {action} | Anlık Ceza: {reward:.2f}")

        if terminated:
            print("\n🚨 SİMÜLASYON BİTTİ: Sensörlerden birinin pili tükendi!")
            break
        
        if truncated:
            print("\n✅ SİMÜLASYON BİTTİ: Maksimum adıma ulaşıldı.")
            break
            
    print("-" * 50)
    print(f"Toplam Atılan Adım   : {step_count}")
    print(f"Sistemin Toplam Skoru: {total_reward:.2f}")
    print("="*50)

if __name__ == "__main__":
    main()