import matplotlib.pyplot as plt
from src.envs.uav_env import UAVTimeDependentEnv
from src.utils.visualization import plot_uav_state

def run_environment_test():
    print("\n" + "="*70)
    print("🛸 UAV MISSION CONTROL - SİSTEM DOĞRULAMA TESTİ")
    print("="*70)
    
    env = UAVTimeDependentEnv()
    obs, _ = env.reset()

    plt.ion()
    fig = plt.figure(figsize=(10, 8))

    uav_pos = obs[0:2]
    path_history = [uav_pos.copy()]
    test_actions = [0, 1, 2, 3, 4]

    # Başlangıç Durumu
    plot_uav_state(env.nodes, uav_pos, obs[2:7], obs[7:12], path_history, step=0)
    
    for step, action in enumerate(test_actions):
        print(f"\n▶ ADIM {step+1:02d} | KOMUT: Sensör {action} hedefine yöneliniyor...")
        print("-" * 45)
        
        obs, reward, terminated, truncated, _ = env.step(action)
        
        uav_pos = obs[0:2]
        aois = obs[2:7]
        batteries = obs[7:12]
        
        # Terminalde Tablo Görünümü (Okunabilirliği artırır)
        print(f"{'Sensör':<10} | {'Veri Yaşı (AoI)':<15} | {'Pil Durumu':<12}")
        print("-" * 45)
        for i in range(5):
            marker = "📍" if i == action else "  "
            print(f"Sensör {i} {marker} | {aois[i]:>12.1f} sn | %{batteries[i]:>9.1f}")
        
        print("-" * 45)
        print(f"💰 Adım Ödülü: {reward:.2f} | 📍 Güncel Konum: ({uav_pos[0]:.1f}, {uav_pos[1]:.1f})")
        
        path_history.append(uav_pos.copy())
        plot_uav_state(env.nodes, uav_pos, aois, batteries, path_history, step=step+1)
        
        if terminated:
            print("\n🚨 SİSTEM DURDURULDU: Kritik pil seviyesi (Sensör pillerinden biri tükendi!)")
            break

    plt.ioff()
    print("\n" + "="*70)
    print("✅ GÖREV TAMAMLANDI: Tüm test adımları başarıyla icra edildi.")
    print("="*70)
    plt.show()

if __name__ == "__main__":
    run_environment_test()