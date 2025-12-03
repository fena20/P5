"""
Robust, Safety-Critical 2R2C PI-DRL Framework for Residential HVAC
High-Impact Publication Implementation for Applied Energy (Elsevier)
"""

import os
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import interp1d
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# RL imports
try:
    import gym
    from gym import spaces
except ImportError:
    print("Installing gym...")
    os.system("pip install gym -q")
    import gym
    from gym import spaces

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:
    print("Installing stable-baselines3...")
    os.system("pip install stable-baselines3 -q")
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

# Create output directory
os.makedirs('output', exist_ok=True)


# ============================================================================
# DATA PIPELINE
# ============================================================================

def download_dataset(url, output_path='data.zip'):
    """Download dataset from URL"""
    print(f"Downloading dataset from {url}...")
    urllib.request.urlretrieve(url, output_path)
    print("Download complete.")
    return output_path


def extract_data(zip_path, extract_to='data'):
    """Extract zip file"""
    print(f"Extracting {zip_path}...")
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction complete.")
    return extract_to


def load_and_preprocess_data(data_dir='data'):
    """Load and preprocess the three CSV files"""
    print("Loading data files...")
    
    # Find files (handle nested directories)
    whe_file = None
    hpe_file = None
    climate_file = None
    
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if 'WHE' in file and file.endswith('.csv'):
                whe_file = os.path.join(root, file)
            elif 'HPE' in file and file.endswith('.csv'):
                hpe_file = os.path.join(root, file)
            elif 'Climate' in file and file.endswith('.csv'):
                climate_file = os.path.join(root, file)
    
    # Load data
    df_whe = pd.read_csv(whe_file)
    df_hpe = pd.read_csv(hpe_file)
    df_climate = pd.read_csv(climate_file)
    
    print(f"Loaded WHE: {df_whe.shape}, HPE: {df_hpe.shape}, Climate: {df_climate.shape}")
    
    # Parse timestamps
    for df in [df_whe, df_hpe, df_climate]:
        if 'Time' in df.columns:
            df['Time'] = pd.to_datetime(df['Time'])
        elif 'time' in df.columns:
            df['Time'] = pd.to_datetime(df['time'])
        elif 'timestamp' in df.columns:
            df['Time'] = pd.to_datetime(df['timestamp'])
        elif 'Date' in df.columns:
            df['Time'] = pd.to_datetime(df['Date'])
    
    # Get temperature columns
    temp_cols = [col for col in df_climate.columns if 'temp' in col.lower() or 'Temp' in col or 'T_out' in col]
    if not temp_cols:
        # Try to infer
        numeric_cols = df_climate.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            temp_cols = [numeric_cols[0]]
    
    T_out_col = temp_cols[0] if temp_cols else df_climate.select_dtypes(include=[np.number]).columns[0]
    
    # Get indoor temperature from WHE or HPE
    indoor_cols = [col for col in df_whe.columns if 'temp' in col.lower() or 'T_in' in col or 'indoor' in col.lower()]
    if not indoor_cols:
        indoor_cols = [col for col in df_whe.select_dtypes(include=[np.number]).columns if col != 'Time']
    T_in_col = indoor_cols[0] if indoor_cols else df_whe.select_dtypes(include=[np.number]).columns[0]
    
    # Create unified dataframe
    climate_df = df_climate[['Time', T_out_col]].copy()
    climate_df.columns = ['Time', 'T_out']
    climate_df = climate_df.sort_values('Time').reset_index(drop=True)
    
    # Interpolate climate to 1-minute resolution
    print("Interpolating weather data to 1-minute resolution...")
    start_time = climate_df['Time'].min()
    end_time = climate_df['Time'].max()
    minute_range = pd.date_range(start=start_time, end=end_time, freq='1min')
    
    # Interpolate T_out
    f_interp = interp1d(
        (climate_df['Time'] - start_time).dt.total_seconds(),
        climate_df['T_out'].values,
        kind='linear',
        fill_value='extrapolate'
    )
    
    minute_df = pd.DataFrame({
        'Time': minute_range,
        'T_out': f_interp((minute_range - start_time).total_seconds())
    })
    
    # Create TOU pricing
    print("Creating TOU pricing structure...")
    minute_df['Hour'] = minute_df['Time'].dt.hour
    minute_df['Price'] = minute_df['Hour'].apply(
        lambda h: 0.30 if 16 <= h < 21 else 0.10
    )
    
    # Add time features
    minute_df['Time_sin'] = np.sin(2 * np.pi * minute_df['Time'].dt.hour / 24)
    minute_df['Time_cos'] = np.cos(2 * np.pi * minute_df['Time'].dt.hour / 24)
    
    # Merge with indoor temperature (if available)
    if 'Time' in df_whe.columns:
        df_whe_sorted = df_whe.sort_values('Time').reset_index(drop=True)
        minute_df = minute_df.merge(
            df_whe_sorted[['Time', T_in_col]].rename(columns={T_in_col: 'T_in'}),
            on='Time',
            how='left'
        )
        minute_df['T_in'] = minute_df['T_in'].interpolate(method='linear', limit_direction='both')
    else:
        # Use outdoor temp as proxy if indoor not available
        minute_df['T_in'] = minute_df['T_out'] + 5.0  # Simple offset
    
    # Fill any remaining NaNs
    minute_df = minute_df.bfill().ffill()
    
    # Split train/test (80/20)
    split_idx = int(len(minute_df) * 0.8)
    train_df = minute_df.iloc[:split_idx].copy()
    test_df = minute_df.iloc[split_idx:].copy()
    
    print(f"Train set: {len(train_df)} minutes, Test set: {len(test_df)} minutes")
    
    return train_df, test_df


# ============================================================================
# 2R2C PHYSICS-INFORMED ENVIRONMENT
# ============================================================================

class HVAC2R2CEnv(gym.Env):
    """
    2R2C Thermal Model Environment with Safety Constraints
    """
    
    def __init__(self, data_df, domain_randomization=True, nominal_params=None):
        super(HVAC2R2CEnv, self).__init__()
        
        self.data_df = data_df.reset_index(drop=True)
        self.domain_randomization = domain_randomization
        
        # Nominal physical parameters (2R2C model)
        if nominal_params is None:
            self.nominal_params = {
                'R_i': 0.05,      # Indoor resistance (K/kW)
                'R_w': 0.10,      # Wall resistance (K/kW)
                'R_o': 0.02,      # Outdoor resistance (K/kW)
                'C_in': 0.5,      # Indoor capacitance (kWh/K)
                'C_m': 2.0,       # Mass capacitance (kWh/K)
            }
        else:
            self.nominal_params = nominal_params
        
        # HVAC parameters
        self.Q_nominal = 4.0  # kW
        self.dt = 1.0 / 60.0  # 1 minute in hours
        self.lockout_time = 15  # minutes
        
        # State space: [T_in, T_out, T_mass, Price, Time_sin, Time_cos]
        self.observation_space = spaces.Box(
            low=np.array([-10, -30, -10, 0.0, -1, -1]),
            high=np.array([40, 50, 40, 1.0, 1, 1]),
            dtype=np.float32
        )
        
        # Action space: {0: OFF, 1: ON}
        self.action_space = spaces.Discrete(2)
        
        # State variables
        self.current_idx = 0
        self.T_in = None
        self.T_mass = None
        self.T_out = None
        self.Price = None
        self.Time_sin = None
        self.Time_cos = None
        
        # Safety tracking
        self.runtime = 0  # minutes
        self.offtime = 0  # minutes
        self.last_action = None
        
        # Episode tracking
        self.episode_cost = 0.0
        self.episode_discomfort = 0.0
        self.episode_actions = []
        self.episode_states = []
        self.episode_runtimes = []
        self.masked_actions = 0
        
        # Sample parameters for this episode
        self.current_params = self._sample_params()
        
        # Target temperature
        self.T_set = 21.0
        
    def _sample_params(self):
        """Sample physical parameters with domain randomization"""
        if self.domain_randomization:
            params = {}
            for key, val in self.nominal_params.items():
                params[key] = np.random.uniform(0.85 * val, 1.15 * val)
            return params
        else:
            return self.nominal_params.copy()
    
    def reset(self, start_idx=None):
        """Reset environment"""
        if start_idx is None:
            # Sample random 7-day chunk (7 * 24 * 60 = 10080 minutes)
            max_start = max(0, len(self.data_df) - 10080)
            self.current_idx = np.random.randint(0, max_start) if max_start > 0 else 0
        else:
            self.current_idx = start_idx
        
        # Sample new parameters for this episode
        self.current_params = self._sample_params()
        
        # Initialize state
        row = self.data_df.iloc[self.current_idx]
        self.T_in = row['T_in'] + np.random.normal(0, 0.1)  # Add noise
        self.T_mass = self.T_in  # Initialize mass temp to indoor temp
        self.T_out = row['T_out']
        self.Price = row['Price']
        self.Time_sin = row['Time_sin']
        self.Time_cos = row['Time_cos']
        
        # Reset tracking
        self.runtime = 0
        self.offtime = 0
        self.last_action = None
        self.episode_cost = 0.0
        self.episode_discomfort = 0.0
        self.episode_actions = []
        self.episode_states = []
        self.episode_runtimes = []
        self.masked_actions = 0
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get current observation"""
        # Normalize for better learning
        obs = np.array([
            self.T_in / 30.0,           # Normalize to ~[-1, 1]
            self.T_out / 30.0,
            self.T_mass / 30.0,
            self.Price / 0.5,           # Normalize price
            self.Time_sin,
            self.Time_cos
        ], dtype=np.float32)
        return obs
    
    def _apply_physics(self, action):
        """Apply 2R2C thermal dynamics"""
        R_i = self.current_params['R_i']
        R_w = self.current_params['R_w']
        R_o = self.current_params['R_o']
        C_in = self.current_params['C_in']
        C_m = self.current_params['C_m']
        
        # HVAC power
        Q_hvac = self.Q_nominal if action == 1 else 0.0
        
        # 2R2C dynamics (discretized)
        # T_in: indoor temperature
        # T_mass: mass temperature
        
        # Heat flows
        Q_in_out = (self.T_out - self.T_in) / (R_o + R_w + R_i)
        Q_in_mass = (self.T_mass - self.T_in) / R_w
        
        # Update temperatures
        dT_in = (Q_hvac + Q_in_out + Q_in_mass) * self.dt / C_in
        dT_mass = (-Q_in_mass) * self.dt / C_m
        
        self.T_in += dT_in
        self.T_mass += dT_mass
        
        # Update outdoor temperature from data
        if self.current_idx < len(self.data_df) - 1:
            self.current_idx += 1
            row = self.data_df.iloc[self.current_idx]
            self.T_out = row['T_out']
            self.Price = row['Price']
            self.Time_sin = row['Time_sin']
            self.Time_cos = row['Time_cos']
            
            # Add noise to T_in observation
            T_in_observed = self.T_in + np.random.normal(0, 0.1)
            self.T_in = T_in_observed  # Use noisy observation for next step
    
    def _safety_mask(self, action):
        """Apply safety constraints (15-minute lockout)"""
        # Check lockout constraint BEFORE updating runtime/offtime
        if action == 0:  # Trying to turn OFF
            if self.runtime < self.lockout_time and self.last_action == 1:
                # Must stay ON
                self.masked_actions += 1
                safe_action = 1
            else:
                safe_action = 0
        elif action == 1:  # Trying to turn ON
            if self.offtime < self.lockout_time and self.last_action == 0:
                # Must stay OFF
                self.masked_actions += 1
                safe_action = 0
            else:
                safe_action = 1
        else:
            safe_action = action
        
        # Track runtime/offtime based on safe_action
        if safe_action == 1:
            if self.last_action == 1:
                self.runtime += 1
            else:
                self.runtime = 1
            self.offtime = 0
        else:
            if self.last_action == 0:
                self.offtime += 1
            else:
                self.offtime = 1
            self.runtime = 0
        
        return safe_action
    
    def step(self, action):
        """Execute one step"""
        # Apply safety mask
        safe_action = self._safety_mask(action)
        self.last_action = safe_action
        
        # Apply physics
        self._apply_physics(safe_action)
        
        # Calculate reward
        power = self.Q_nominal if safe_action == 1 else 0.0
        cost = power * self.Price * self.dt
        discomfort = (self.T_in - self.T_set) ** 2
        
        # Penalty for lockout violations (shouldn't happen with masking, but just in case)
        penalty = 0.0
        
        lambda_1, lambda_2, lambda_3 = 1.0, 10.0, 100.0
        reward = -(lambda_1 * cost + lambda_2 * discomfort + lambda_3 * penalty)
        
        # Track episode metrics
        self.episode_cost += cost
        self.episode_discomfort += discomfort
        self.episode_actions.append(safe_action)
        self.episode_states.append(self.T_in)
        self.episode_runtimes.append(self.runtime if safe_action == 1 else 0)
        
        # Check if episode is done (7 days = 10080 minutes)
        done = (self.current_idx >= len(self.data_df) - 1) or \
               (len(self.episode_actions) >= 10080)
        
        info = {
            'cost': cost,
            'discomfort': discomfort,
            'power': power,
            'T_in': self.T_in,
            'T_out': self.T_out,
            'action': safe_action,
            'masked': safe_action != action
        }
        
        return self._get_observation(), reward, done, info
    
    def get_episode_metrics(self):
        """Get episode-level metrics"""
        return {
            'total_cost': self.episode_cost,
            'total_discomfort': self.episode_discomfort,
            'actions': self.episode_actions,
            'states': self.episode_states,
            'runtimes': self.episode_runtimes,
            'masked_actions': self.masked_actions,
            'total_energy': sum([a * self.Q_nominal * self.dt for a in self.episode_actions]),
            'cycles': self._count_cycles(self.episode_actions)
        }
    
    def _count_cycles(self, actions):
        """Count ON-OFF cycles"""
        if len(actions) < 2:
            return 0
        cycles = 0
        for i in range(1, len(actions)):
            if actions[i] != actions[i-1]:
                cycles += 1
        return cycles


# ============================================================================
# BASELINE AGENT (THERMOSTAT)
# ============================================================================

class ThermostatAgent:
    """Baseline thermostat with deadband and lockout"""
    
    def __init__(self, T_set=21.0, deadband=1.5, lockout_time=15):
        self.T_set = T_set
        self.deadband = deadband
        self.lockout_time = lockout_time
        self.runtime = 0
        self.offtime = 0
        self.last_action = None
    
    def reset(self):
        self.runtime = 0
        self.offtime = 0
        self.last_action = None
    
    def act(self, T_in):
        """Get action based on temperature"""
        # Determine desired action
        if T_in < self.T_set - self.deadband:
            desired_action = 1  # ON
        elif T_in > self.T_set + self.deadband:
            desired_action = 0  # OFF
        else:
            # Within deadband, maintain current state
            desired_action = self.last_action if self.last_action is not None else 0
        
        # Apply lockout constraint
        if desired_action == 0:
            if self.runtime < self.lockout_time and self.last_action == 1:
                desired_action = 1  # Must stay ON
        elif desired_action == 1:
            if self.offtime < self.lockout_time and self.last_action == 0:
                desired_action = 0  # Must stay OFF
        
        # Update tracking
        if desired_action == 1:
            if self.last_action == 1:
                self.runtime += 1
            else:
                self.runtime = 1
            self.offtime = 0
        else:
            if self.last_action == 0:
                self.offtime += 1
            else:
                self.offtime = 1
            self.runtime = 0
        
        self.last_action = desired_action
        return desired_action


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_ppo_agent(env, total_timesteps=50000):
    """Train PPO agent"""
    print("Training PPO agent...")
    
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="./ppo_tensorboard/"
    )
    
    model.learn(total_timesteps=total_timesteps)
    print("Training complete.")
    
    return model


def evaluate_agent(env, agent, agent_type='ppo', num_episodes=5):
    """Evaluate agent on test set"""
    print(f"Evaluating {agent_type} agent...")
    
    all_metrics = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        done = False
        episode_start_idx = env.current_idx
        episode_metrics = {
            'actions': [],
            'states': [],
            'costs': [],
            'discomforts': [],
            'powers': [],
            'runtimes': [],
            'prices': []
        }
        
        while not done:
            if agent_type == 'ppo':
                action, _ = agent.predict(obs, deterministic=True)
            else:
                # Thermostat
                T_in = obs[0] * 30.0  # Denormalize
                action = agent.act(T_in)
            
            obs, reward, done, info = env.step(action)
            
            episode_metrics['actions'].append(info['action'])
            episode_metrics['states'].append(info['T_in'])
            episode_metrics['costs'].append(info['cost'])
            episode_metrics['discomforts'].append(info['discomfort'])
            episode_metrics['powers'].append(info['power'])
            episode_metrics['runtimes'].append(env.runtime if info['action'] == 1 else 0)
            episode_metrics['prices'].append(env.Price)
        
        # Calculate summary metrics
        total_cost = sum(episode_metrics['costs'])
        total_discomfort = sum(episode_metrics['discomforts'])
        total_energy = sum([p * env.dt for p in episode_metrics['powers']])
        cycles = env._count_cycles(episode_metrics['actions'])
        
        # Peak vs off-peak
        peak_power = []
        offpeak_power = []
        for i, p in enumerate(episode_metrics['powers']):
            idx = min(episode_start_idx + i, len(env.data_df) - 1)
            row = env.data_df.iloc[idx]
            hour = row['Hour'] if 'Hour' in row else (row['Time'].hour if 'Time' in row else 12)
            if 16 <= hour < 21:
                peak_power.append(p)
            else:
                offpeak_power.append(p)
        
        avg_peak = np.mean(peak_power) if peak_power else 0
        avg_offpeak = np.mean(offpeak_power) if offpeak_power else 0
        
        all_metrics.append({
            'episode': episode,
            'total_cost': total_cost,
            'total_discomfort': total_discomfort,
            'total_energy': total_energy,
            'cycles': cycles,
            'avg_peak_power': avg_peak,
            'avg_offpeak_power': avg_offpeak,
            'masked_actions': env.masked_actions,
            **episode_metrics
        })
    
    return all_metrics


# ============================================================================
# VISUALIZATION AND TABLES
# ============================================================================

def generate_figures(ppo_metrics, baseline_metrics, env_ppo, env_baseline):
    """Generate all 7 figures"""
    print("Generating figures...")
    
    # Figure 1: Micro-Dynamics (4-hour zoom)
    fig, ax = plt.subplots(figsize=(12, 6))
    episode_data = ppo_metrics[0]
    start_idx = 0
    end_idx = min(240, len(episode_data['states']))  # 4 hours = 240 minutes
    
    time_minutes = np.arange(end_idx - start_idx)
    ax.plot(time_minutes, episode_data['states'][start_idx:end_idx], 'b-', label='$T_{in}$', linewidth=2)
    ax.axhline(y=21.0, color='r', linestyle='--', label='$T_{set}$', linewidth=2)
    
    # Plot actions as shaded regions
    actions_subset = episode_data['actions'][start_idx:end_idx]
    for i, action in enumerate(actions_subset):
        if action == 1:
            ax.axvspan(i, i+1, alpha=0.3, color='green')
    
    ax.set_xlabel('Time (minutes)', fontsize=12)
    ax.set_ylabel('Temperature (°C)', fontsize=12)
    ax.set_title('Micro-Dynamics: Indoor Temperature vs. Setpoint (4-hour zoom)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/Fig1_MicroDynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 2: Safety Verification (Runtime Histogram)
    fig, ax = plt.subplots(figsize=(10, 6))
    all_runtimes = []
    for metrics in ppo_metrics:
        runtimes = [r for r in metrics['runtimes'] if r > 0]
        all_runtimes.extend(runtimes)
    
    ax.hist(all_runtimes, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(x=15, color='r', linestyle='--', linewidth=2, label='Minimum Runtime (15 min)')
    ax.set_xlabel('Compressor Runtime (minutes)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Safety Verification: Compressor Runtime Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('output/Fig2_SafetyVerification.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 3: Policy Heatmap (Hour vs Outdoor Temp vs Probability of ON)
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Collect data for heatmap
    hour_temp_action = []
    for metrics in ppo_metrics:
        for i, action in enumerate(metrics['actions']):
            if i < len(env_ppo.data_df):
                row = env_ppo.data_df.iloc[min(i, len(env_ppo.data_df)-1)]
                hour = row['Hour'] if 'Hour' in row else (row['Time'].hour if 'Time' in row else i % (24 * 60) // 60)
                temp = row['T_out']
                hour_temp_action.append([hour, temp, action])
    
    df_heatmap = pd.DataFrame(hour_temp_action, columns=['Hour', 'T_out', 'Action'])
    
    # Create bins
    temp_bins = np.arange(-10, 35, 2)
    hour_bins = np.arange(0, 25, 1)
    
    # Calculate probabilities
    heatmap_data = np.zeros((len(temp_bins)-1, len(hour_bins)-1))
    for i in range(len(temp_bins)-1):
        for j in range(len(hour_bins)-1):
            subset = df_heatmap[
                (df_heatmap['T_out'] >= temp_bins[i]) & 
                (df_heatmap['T_out'] < temp_bins[i+1]) &
                (df_heatmap['Hour'] >= hour_bins[j]) & 
                (df_heatmap['Hour'] < hour_bins[j+1])
            ]
            if len(subset) > 0:
                heatmap_data[i, j] = subset['Action'].mean()
    
    im = ax.imshow(heatmap_data, aspect='auto', cmap='RdYlGn', origin='lower', vmin=0, vmax=1)
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Outdoor Temperature (°C)', fontsize=12)
    ax.set_title('Policy Heatmap: Probability of ON vs. Hour and Outdoor Temperature', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels(range(0, 24, 2))
    ax.set_yticks(range(0, len(temp_bins)-1, 5))
    ax.set_yticklabels([f"{temp_bins[i]:.0f}" for i in range(0, len(temp_bins)-1, 5)])
    plt.colorbar(im, ax=ax, label='Probability of ON')
    plt.tight_layout()
    plt.savefig('output/Fig3_PolicyHeatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 4: Multi-Objective Radar Chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Normalize metrics for radar chart
    ppo_avg = {
        'Cost': np.mean([m['total_cost'] for m in ppo_metrics]),
        'Discomfort': np.mean([m['total_discomfort'] for m in ppo_metrics]),
        'Peak Load': np.mean([m['avg_peak_power'] for m in ppo_metrics]),
        'Cycles': np.mean([m['cycles'] for m in ppo_metrics]),
        'Energy': np.mean([m['total_energy'] for m in ppo_metrics])
    }
    
    baseline_avg = {
        'Cost': np.mean([m['total_cost'] for m in baseline_metrics]),
        'Discomfort': np.mean([m['total_discomfort'] for m in baseline_metrics]),
        'Peak Load': np.mean([m['avg_peak_power'] for m in baseline_metrics]),
        'Cycles': np.mean([m['cycles'] for m in baseline_metrics]),
        'Energy': np.mean([m['total_energy'] for m in baseline_metrics])
    }
    
    # Normalize to [0, 1] scale (lower is better, so invert)
    categories = list(ppo_avg.keys())
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    # Normalize values
    max_vals = {k: max(ppo_avg[k], baseline_avg[k]) for k in categories}
    ppo_normalized = [1 - (ppo_avg[k] / max_vals[k]) if max_vals[k] > 0 else 0.5 for k in categories]
    baseline_normalized = [1 - (baseline_avg[k] / max_vals[k]) if max_vals[k] > 0 else 0.5 for k in categories]
    
    ppo_normalized += ppo_normalized[:1]
    baseline_normalized += baseline_normalized[:1]
    
    ax.plot(angles, ppo_normalized, 'o-', linewidth=2, label='PI-DRL', color='blue')
    ax.fill(angles, ppo_normalized, alpha=0.25, color='blue')
    ax.plot(angles, baseline_normalized, 's-', linewidth=2, label='Baseline', color='red')
    ax.fill(angles, baseline_normalized, alpha=0.25, color='red')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.set_title('Multi-Objective Performance Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    plt.tight_layout()
    plt.savefig('output/Fig4_MultiObjectiveRadar.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 5: Robustness/Sensitivity Analysis
    fig, ax = plt.subplots(figsize=(10, 6))
    
    R_multipliers = np.arange(0.8, 1.21, 0.05)
    costs = []
    
    for mult in R_multipliers:
        # Create environment with modified R values
        modified_params = env_ppo.nominal_params.copy()
        for key in ['R_i', 'R_w', 'R_o']:
            modified_params[key] *= mult
        
        test_env = HVAC2R2CEnv(env_ppo.data_df, domain_randomization=False, nominal_params=modified_params)
        test_metrics = evaluate_agent(test_env, ppo_model, agent_type='ppo', num_episodes=1)
        costs.append(test_metrics[0]['total_cost'])
    
    ax.plot(R_multipliers, costs, 'o-', linewidth=2, markersize=8, color='darkblue')
    ax.set_xlabel('R-value Multiplier', fontsize=12)
    ax.set_ylabel('Total Cost ($)', fontsize=12)
    ax.set_title('Robustness Analysis: Total Cost vs. R-value Multiplier', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/Fig5_Robustness.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 6: Comfort Distribution (Split Violin Plot)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ppo_temps = []
    baseline_temps = []
    for m in ppo_metrics:
        ppo_temps.extend(m['states'])
    for m in baseline_metrics:
        baseline_temps.extend(m['states'])
    
    data_for_violin = pd.DataFrame({
        'Temperature': ppo_temps + baseline_temps,
        'Agent': ['PI-DRL'] * len(ppo_temps) + ['Baseline'] * len(baseline_temps)
    })
    
    parts = ax.violinplot(
        [ppo_temps, baseline_temps],
        positions=[0, 1],
        showmeans=True,
        showmedians=True
    )
    
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['PI-DRL', 'Baseline'])
    ax.set_ylabel('Indoor Temperature (°C)', fontsize=12)
    ax.set_title('Comfort Distribution: Indoor Temperature Comparison', fontsize=14, fontweight='bold')
    ax.axhline(y=21.0, color='r', linestyle='--', linewidth=2, label='$T_{set}$')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('output/Fig6_ComfortDistribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Figure 7: Price Response (Average Power Profile)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Aggregate power by hour
    hour_power_ppo = {h: [] for h in range(24)}
    hour_power_baseline = {h: [] for h in range(24)}
    
    for metrics in ppo_metrics:
        for i, power in enumerate(metrics['powers']):
            if i < len(env_ppo.data_df):
                row = env_ppo.data_df.iloc[min(i, len(env_ppo.data_df)-1)]
                hour = row['Hour'] if 'Hour' in row else (row['Time'].hour if 'Time' in row else i % (24 * 60) // 60)
                hour_power_ppo[int(hour)].append(power)
    
    for metrics in baseline_metrics:
        for i, power in enumerate(metrics['powers']):
            if i < len(env_baseline.data_df):
                row = env_baseline.data_df.iloc[min(i, len(env_baseline.data_df)-1)]
                hour = row['Hour'] if 'Hour' in row else (row['Time'].hour if 'Time' in row else i % (24 * 60) // 60)
                hour_power_baseline[int(hour)].append(power)
    
    hours = list(range(24))
    avg_power_ppo = [np.mean(hour_power_ppo[h]) if hour_power_ppo[h] else 0 for h in hours]
    avg_power_baseline = [np.mean(hour_power_baseline[h]) if hour_power_baseline[h] else 0 for h in hours]
    
    ax.plot(hours, avg_power_ppo, 'o-', linewidth=2, label='PI-DRL', color='blue', markersize=6)
    ax.plot(hours, avg_power_baseline, 's-', linewidth=2, label='Baseline', color='red', markersize=6)
    ax.axvspan(16, 21, alpha=0.2, color='orange', label='Peak Hours (16-21)')
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Average Power (kW)', fontsize=12)
    ax.set_title('Price Response: Average Power Profile vs. Time of Day', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('output/Fig7_PriceResponse.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All figures generated.")


def generate_tables(ppo_metrics, baseline_metrics, env_ppo, env_baseline):
    """Generate all 4 tables"""
    print("Generating tables...")
    
    # Table 1: System Parameters
    with open('output/Table1_SystemParameters.txt', 'w') as f:
        f.write("Table 1: System Parameters\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"R_i (Indoor Resistance): {env_ppo.nominal_params['R_i']:.4f} K/kW\n")
        f.write(f"R_w (Wall Resistance): {env_ppo.nominal_params['R_w']:.4f} K/kW\n")
        f.write(f"R_o (Outdoor Resistance): {env_ppo.nominal_params['R_o']:.4f} K/kW\n")
        f.write(f"C_in (Indoor Capacitance): {env_ppo.nominal_params['C_in']:.4f} kWh/K\n")
        f.write(f"C_m (Mass Capacitance): {env_ppo.nominal_params['C_m']:.4f} kWh/K\n")
        f.write(f"Lockout Time: {env_ppo.lockout_time} minutes\n")
        f.write(f"T_set (Setpoint): {env_ppo.T_set} °C\n")
        f.write(f"Q_nominal (HVAC Capacity): {env_ppo.Q_nominal} kW\n")
    
    # Table 2: Performance Summary
    ppo_avg = {
        'Cost': np.mean([m['total_cost'] for m in ppo_metrics]),
        'Discomfort': np.mean([m['total_discomfort'] for m in ppo_metrics]),
        'Cycles': np.mean([m['cycles'] for m in ppo_metrics]),
        'Energy': np.mean([m['total_energy'] for m in ppo_metrics])
    }
    ppo_std = {
        'Cost': np.std([m['total_cost'] for m in ppo_metrics]),
        'Discomfort': np.std([m['total_discomfort'] for m in ppo_metrics]),
        'Cycles': np.std([m['cycles'] for m in ppo_metrics]),
        'Energy': np.std([m['total_energy'] for m in ppo_metrics])
    }
    
    baseline_avg = {
        'Cost': np.mean([m['total_cost'] for m in baseline_metrics]),
        'Discomfort': np.mean([m['total_discomfort'] for m in baseline_metrics]),
        'Cycles': np.mean([m['cycles'] for m in baseline_metrics]),
        'Energy': np.mean([m['total_energy'] for m in baseline_metrics])
    }
    baseline_std = {
        'Cost': np.std([m['total_cost'] for m in baseline_metrics]),
        'Discomfort': np.std([m['total_discomfort'] for m in baseline_metrics]),
        'Cycles': np.std([m['cycles'] for m in baseline_metrics]),
        'Energy': np.std([m['total_energy'] for m in baseline_metrics])
    }
    
    with open('output/Table2_PerformanceSummary.txt', 'w') as f:
        f.write("Table 2: Performance Summary\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"{'Metric':<20} {'PI-DRL (Mean±Std)':<25} {'Baseline (Mean±Std)':<25}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Cost ($)':<20} ${ppo_avg['Cost']:.2f}±{ppo_std['Cost']:.2f} {'':<15} ${baseline_avg['Cost']:.2f}±{baseline_std['Cost']:.2f}\n")
        f.write(f"{'Discomfort':<20} {ppo_avg['Discomfort']:.2f}±{ppo_std['Discomfort']:.2f} {'':<15} {baseline_avg['Discomfort']:.2f}±{baseline_std['Discomfort']:.2f}\n")
        f.write(f"{'Cycles':<20} {ppo_avg['Cycles']:.0f}±{ppo_std['Cycles']:.0f} {'':<15} {baseline_avg['Cycles']:.0f}±{baseline_std['Cycles']:.0f}\n")
        f.write(f"{'Total Energy (kWh)':<20} {ppo_avg['Energy']:.2f}±{ppo_std['Energy']:.2f} {'':<15} {baseline_avg['Energy']:.2f}±{baseline_std['Energy']:.2f}\n")
    
    # Also save as CSV
    df_perf = pd.DataFrame({
        'Metric': ['Cost ($)', 'Discomfort', 'Cycles', 'Total Energy (kWh)'],
        'PI-DRL_Mean': [ppo_avg['Cost'], ppo_avg['Discomfort'], ppo_avg['Cycles'], ppo_avg['Energy']],
        'PI-DRL_Std': [ppo_std['Cost'], ppo_std['Discomfort'], ppo_std['Cycles'], ppo_std['Energy']],
        'Baseline_Mean': [baseline_avg['Cost'], baseline_avg['Discomfort'], baseline_avg['Cycles'], baseline_avg['Energy']],
        'Baseline_Std': [baseline_std['Cost'], baseline_std['Discomfort'], baseline_std['Cycles'], baseline_std['Energy']]
    })
    df_perf.to_csv('output/Table2_PerformanceSummary.csv', index=False)
    
    # Table 3: Grid Impact
    ppo_peak_avg = np.mean([m['avg_peak_power'] for m in ppo_metrics])
    ppo_offpeak_avg = np.mean([m['avg_offpeak_power'] for m in ppo_metrics])
    baseline_peak_avg = np.mean([m['avg_peak_power'] for m in baseline_metrics])
    baseline_offpeak_avg = np.mean([m['avg_offpeak_power'] for m in baseline_metrics])
    
    peak_reduction = ((baseline_peak_avg - ppo_peak_avg) / baseline_peak_avg * 100) if baseline_peak_avg > 0 else 0
    offpeak_reduction = ((baseline_offpeak_avg - ppo_offpeak_avg) / baseline_offpeak_avg * 100) if baseline_offpeak_avg > 0 else 0
    
    with open('output/Table3_GridImpact.txt', 'w') as f:
        f.write("Table 3: Grid Impact\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"{'Metric':<30} {'PI-DRL':<20} {'Baseline':<20} {'% Reduction':<15}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Peak Power (kW)':<30} {ppo_peak_avg:.3f} {'':<15} {baseline_peak_avg:.3f} {'':<15} {peak_reduction:.1f}%\n")
        f.write(f"{'Off-Peak Power (kW)':<30} {ppo_offpeak_avg:.3f} {'':<15} {baseline_offpeak_avg:.3f} {'':<15} {offpeak_reduction:.1f}%\n")
    
    df_grid = pd.DataFrame({
        'Metric': ['Peak Power (kW)', 'Off-Peak Power (kW)'],
        'PI-DRL': [ppo_peak_avg, ppo_offpeak_avg],
        'Baseline': [baseline_peak_avg, baseline_offpeak_avg],
        'Reduction_%': [peak_reduction, offpeak_reduction]
    })
    df_grid.to_csv('output/Table3_GridImpact.csv', index=False)
    
    # Table 4: Safety Shield Activity
    ppo_masked = np.mean([m['masked_actions'] for m in ppo_metrics])
    ppo_masked_std = np.std([m['masked_actions'] for m in ppo_metrics])
    
    with open('output/Table4_SafetyShield.txt', 'w') as f:
        f.write("Table 4: Safety Shield Activity\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"{'Agent':<20} {'Masked Actions (Mean±Std)':<30}\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'PI-DRL':<20} {ppo_masked:.0f}±{ppo_masked_std:.0f}\n")
        f.write(f"{'Baseline':<20} {'N/A (Hard-coded constraint)':<30}\n")
        f.write("\nNote: Masked actions are unsafe actions blocked by the safety layer\n")
        f.write("to enforce the 15-minute lockout constraint.\n")
    
    df_safety = pd.DataFrame({
        'Agent': ['PI-DRL', 'Baseline'],
        'Masked_Actions_Mean': [ppo_masked, np.nan],
        'Masked_Actions_Std': [ppo_masked_std, np.nan]
    })
    df_safety.to_csv('output/Table4_SafetyShield.csv', index=False)
    
    print("All tables generated.")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("Robust, Safety-Critical 2R2C PI-DRL Framework for Residential HVAC")
    print("=" * 80)
    print()
    
    # Step 1: Data Pipeline
    print("STEP 1: Data Pipeline")
    print("-" * 80)
    dataset_url = "https://github.com/Fateme9977/P3/raw/main/data/dataverse_files.zip"
    
    if not os.path.exists('data.zip'):
        download_dataset(dataset_url)
    
    if not os.path.exists('data'):
        extract_data('data.zip')
    
    train_df, test_df = load_and_preprocess_data()
    print()
    
    # Step 2: Create Environments
    print("STEP 2: Creating Environments")
    print("-" * 80)
    train_env = HVAC2R2CEnv(train_df, domain_randomization=True)
    test_env_ppo = HVAC2R2CEnv(test_df, domain_randomization=False)
    test_env_baseline = HVAC2R2CEnv(test_df, domain_randomization=False)
    print("Environments created.")
    print()
    
    # Step 3: Train PPO Agent
    print("STEP 3: Training PI-DRL (PPO) Agent")
    print("-" * 80)
    ppo_model = train_ppo_agent(train_env, total_timesteps=50000)
    print()
    
    # Step 4: Evaluate Agents
    print("STEP 4: Evaluating Agents")
    print("-" * 80)
    ppo_metrics = evaluate_agent(test_env_ppo, ppo_model, agent_type='ppo', num_episodes=5)
    
    baseline_agent = ThermostatAgent(T_set=21.0, deadband=1.5, lockout_time=15)
    baseline_metrics = evaluate_agent(test_env_baseline, baseline_agent, agent_type='thermostat', num_episodes=5)
    print()
    
    # Step 5: Generate Outputs
    print("STEP 5: Generating Figures and Tables")
    print("-" * 80)
    generate_figures(ppo_metrics, baseline_metrics, test_env_ppo, test_env_baseline)
    generate_tables(ppo_metrics, baseline_metrics, test_env_ppo, test_env_baseline)
    print()
    
    print("=" * 80)
    print("COMPLETE! All outputs saved to output/ directory")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  Figures: Fig1-Fig7 (PNG, 300 DPI)")
    print("  Tables: Table1-Table4 (TXT and CSV)")
    print()
