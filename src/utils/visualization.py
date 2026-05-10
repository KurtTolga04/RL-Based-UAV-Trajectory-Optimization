import matplotlib.pyplot as plt
import numpy as np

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
                 alpha=0.5, label='Uçuş Rotası', zorder=1)

    for i, node in enumerate(nodes):
        aoi_norm = min(aois[i] / 100, 1.0)
        color = (aoi_norm, 0.2, 1.0 - aoi_norm) 
        
        edge_c = 'orange' if batteries[i] < 20 else 'black'
        edge_w = 2.5 if batteries[i] < 20 else 1.0
        
        plt.scatter(node[0], node[1], c=[color], s=200, edgecolors=edge_c, 
                    linewidths=edge_w, zorder=5, label='Sensör' if i == 0 else "")
        
        info_text = f"N{i}\nAoI: {aois[i]:.0f}\n%{batteries[i]:.0f}"
        plt.annotate(info_text, (node[0], node[1]), xytext=(8, 8), 
                     textcoords='offset points', fontsize=8, fontweight='bold',
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='#dee2e6', boxstyle='round,pad=0.3'))

    plt.scatter(uav_pos[0]-0.5, uav_pos[1]-0.5, c='black', marker='^', s=400, alpha=0.2, zorder=9)
    plt.scatter(uav_pos[0], uav_pos[1], c='#00ff00', marker='^', s=350, 
                edgecolors='black', linewidths=1.5, label='İHA (Aktif)', zorder=10)

    plt.title(f"UAV Trajectory Optimization | Step: {step}", fontsize=14, fontweight='bold', pad=20)
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right', frameon=True, shadow=True)
    
    plt.pause(2)