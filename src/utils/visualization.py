import matplotlib.pyplot as plt
import numpy as np
import os

def plot_uav_state(nodes, uav_pos, aois, batteries, path_history, step):
    plt.clf()
    ax = plt.gca()
    
    ax.set_facecolor('#f8f9fa') 
    plt.xlim(-15, 115)
    plt.ylim(-15, 115)
    plt.grid(True, linestyle='--', alpha=0.3, color='gray')

    if len(path_history) > 1:
        path_x, path_y = zip(*path_history)
        plt.plot(path_x, path_y, color='#6c757d', linestyle='-', linewidth=1.5, 
                 alpha=0.5, label='Flight Path', zorder=1)

    for i, node in enumerate(nodes):
        aoi_norm = min(aois[i] / 100, 1.0)
        color = (aoi_norm, 0.2, 1.0 - aoi_norm) 
        
        edge_c = 'orange' if batteries[i] < 20 else 'black'
        edge_w = 2.5 if batteries[i] < 20 else 1.0
        
        plt.scatter(node[0], node[1], c=[color], s=200, edgecolors=edge_c, 
                    linewidths=edge_w, zorder=5, label='Sensor' if i == 0 else "")
        
        info_text = f"N{i}\nAoI: {aois[i]:.0f}\n%{batteries[i]:.0f}"
        plt.annotate(info_text, (node[0], node[1]), xytext=(8, 8), 
                     textcoords='offset points', fontsize=8, fontweight='bold',
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='#dee2e6', boxstyle='round,pad=0.3'))

    plt.scatter(uav_pos[0]-0.5, uav_pos[1]-0.5, c='black', marker='^', s=400, alpha=0.2, zorder=9)
    plt.scatter(uav_pos[0], uav_pos[1], c='#00ff00', marker='^', s=350, 
                edgecolors='black', linewidths=1.5, label='UAV (Active)', zorder=10)

    plt.title(f"UAV Trajectory Optimization | Step: {step}", fontsize=14, fontweight='bold', pad=20)
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right', frameon=True, shadow=True)
    
    plt.pause(0.05)
    
def plot_learning_curve(scores, filename='src/data/results/learning_curve.png'):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    fig = plt.figure(figsize=(12, 6))
    
    window_size = 100
    moving_avg = np.zeros(len(scores))
    for i in range(len(moving_avg)):
        moving_avg[i] = np.mean(scores[max(0, i - window_size):(i + 1)])
    
    plt.plot(scores, label='Raw Reward', alpha=0.3, color='blue')
    plt.plot(moving_avg, label='100-Episode Moving Average', color='red', linewidth=2)
    
    plt.title('UAV Training Learning Curve')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(filename)
    plt.close() 
    print(f"Learning curve successfully saved to: {filename}")
    

def plot_aoi_and_battery_history(aoi_history, battery_history, filename='src/data/results/evaluation_metrics.png'):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    steps = range(len(aoi_history))
    avg_aois = [np.mean(aois) for aois in aoi_history]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    ax1.plot(steps, avg_aois, color='purple', linewidth=2, label='Average System AoI')
    ax1.set_title('Average Age of Information (AoI) over Time')
    ax1.set_xlabel('Steps')
    ax1.set_ylabel('AoI Value')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    battery_history_np = np.array(battery_history)
    num_sensors = battery_history_np.shape[1] # Boyutu otomatik matristen okuyor! (Örn: 30)
    
    # Sensör sayısına göre dinamik renk üretimi
    cmap = plt.colormaps.get_cmap('gist_rainbow' if num_sensors > 20 else 'tab20')
    colors = [cmap(i / max(1, num_sensors - 1)) for i in range(num_sensors)]
    
    for i in range(num_sensors):
        ax2.plot(steps, battery_history_np[:, i], color=colors[i], label=f'Sensor {i} Battery')
        
    ax2.axhline(y=20.0, color='black', linestyle='--', alpha=0.5, label='Critical Battery Level')
    ax2.set_title('Sensor Battery Levels During Mission')
    ax2.set_xlabel('Steps')
    ax2.set_ylabel('Battery Level (%)')
    ax2.grid(True, alpha=0.3)
    
    # Sensör sayısı 15'ten fazlaysa legend'ı 2 sütun yapıyoruz ki ekrana sığsın
    num_columns = 2 if num_sensors > 15 else 1
    ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8, ncol=num_columns)
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Evaluation metrics successfully saved to: {filename}")


def plot_action_distribution(action_history, num_nodes, filename='src/data/results/action_distribution.png'):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Sensör sayısı kaç gelirse gelsin, döngü o kadar döner
    counts = [action_history.count(i) for i in range(num_nodes)]
    nodes = [f'Sensor {i}' for i in range(num_nodes)]
    
    # Sensör sayısı arttıkça grafiğin genişliğini dinamik olarak büyütüyoruz!
    # Örn: 5 sensör için 6 inç, 30 sensör için 15 inç genişlik.
    fig_width = max(8, num_nodes * 0.5) 
    plt.figure(figsize=(fig_width, 6))
    
    plt.bar(nodes, counts, color='teal', alpha=0.7)
    plt.title('UAV Target Visit Frequency')
    plt.xlabel('Sensors')
    plt.ylabel('Number of Visits')
    
    # Eğer sensör sayısı 10'dan fazlaysa yazıları çapraz yap ki birbirine girmesin
    if num_nodes > 10:
        plt.xticks(rotation=45, fontsize=max(6, 12 - num_nodes//5))
    else:
        plt.xticks(fontsize=10)
        
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Action distribution saved to: {filename}")