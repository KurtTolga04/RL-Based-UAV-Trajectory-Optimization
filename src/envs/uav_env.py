import gymnasium as gym
from gymnasium import spaces
import numpy as np

class UAVTimeDependentEnv(gym.Env):
    def __init__(self):
        super(UAVTimeDependentEnv, self).__init__()

        self.num_nodes = 50
        
        self.nodes = np.zeros((self.num_nodes, 2), dtype=np.float32)

        self.action_space = spaces.Discrete(self.num_nodes)

        obs_dim = 2 + (2 * self.num_nodes)
        self.observation_space = spaces.Box(
            low=0.0, high=2000.0, shape=(obs_dim,), dtype=np.float32
        )

        self.uav_speed = 30.0 
        self.sensor_power_drain = 0.1 

        self.state = None
        self.steps = 0
        self.max_steps = 200

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.uav_pos = np.array([0.0, 0.0], dtype=np.float32)
        
        self.nodes = np.random.uniform(low=10.0, high=90.0, size=(self.num_nodes, 2)).astype(np.float32)
        
        self.aois = np.random.uniform(low=0.0, high=15.0, size=self.num_nodes).astype(np.float32)
        
        self.batteries = np.random.uniform(low=30.0, high=100.0, size=self.num_nodes).astype(np.float32)
        
        self.steps = 0
        self._update_state()
        return self.state, {}

    def _update_state(self):
        self.state = np.concatenate([self.uav_pos, self.aois, self.batteries]).astype(np.float32)
    
    def step(self, action):
        self.steps += 1
        
        # 1. HAREKET VE FİZİKSEL ZAMAN HESABI
        target_node = self.nodes[action]
        distance = np.linalg.norm(self.uav_pos - target_node)
        
        # Eğer İHA zaten o düğümdeyse zaman 1 sn akar, hareket ediyorsa fiziksel süre işler
        time_elapsed = 1.0 if distance == 0 else distance / self.uav_speed
        
        # Durum güncellemeleri
        self.uav_pos = np.copy(target_node) 
        self.aois += time_elapsed 
        self.batteries -= (self.sensor_power_drain * time_elapsed)
        
        # Ziyaret edilen sensörün verilerini kurtar ve sıfırla
        collected_aoi = self.aois[action]
        visited_battery = self.batteries[action]
        self.aois[action] = 0.0 
        
        # 2. METRİK HESAPLAMALARI
        max_aoi = np.max(self.aois)
        mean_aoi = np.mean(self.aois)

        # 3. ÖLÇEKTEN BAĞIMSIZ (SCALE-INVARIANT) ÖDÜL VE CEZA TERAZİSİ
        
        # Ortalama AoI cezası: np.mean() kullandığımız için sensör sayısından bağımsızdır.
        # Harita ne kadar büyürse büyüsün, ceza havuzu ajanı asla boğmaz.
        aoi_penalty = -mean_aoi * 0.5 - (max_aoi ** 2) * 0.01
        
        # Dinamik Ödül Oranlaması: 
        # Sabit bir katsayı yerine, toplanan AoI'yi sistemin o anki ortalamasına oranlıyoruz.
        # İHA aynı yerde paslaşırsa bu oran çok küçük kalır ve ödül alamaz.
        # Uzaklardaki unutulmuş sensörlere açılırsa, oran büyüyeceği için yüksek ödül kapar.
        if mean_aoi > 0:
            efficiency_ratio = collected_aoi / mean_aoi
            collection_reward = efficiency_ratio * 10.0  # Ödül tavanı hep dengeli kalır
        else:
            collection_reward = 0.0
            
        # Kritik pil kurtarma bonusu
        rescue_bonus = 0
        if visited_battery < 30.0:
            rescue_bonus = (30.0 - visited_battery) * 2.0
            
        # Nihai Ödül Formülü
        reward = aoi_penalty + collection_reward + rescue_bonus

        # 4. EPISODE BİTİŞ KONTROLLERİ
        terminated = False
        if np.any(self.batteries <= 0):
            terminated = True 

        truncated = self.steps >= self.max_steps
        
        self._update_state()
        return self.state, reward, terminated, truncated, {}