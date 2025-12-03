# Robust, Safety-Critical 2R2C PI-DRL Framework for Residential HVAC

**Target Publication:** *Applied Energy* (Elsevier)  
**Objective:** High-impact research on physics-informed deep reinforcement learning for energy-efficient HVAC control with safety guarantees.

---

## 🎯 Overview

This repository contains a complete, execution-ready Python implementation of a **Physics-Informed Deep Reinforcement Learning (PI-DRL)** framework for residential HVAC control. The framework integrates:

- **2R-2C Thermal Model**: Second-order equivalent circuit model capturing building thermal dynamics
- **Safety-Critical Control**: Hard constraint enforcement via action masking (15-minute compressor lockout)
- **Domain Randomization**: Robust training through systematic parameter variation
- **Time-of-Use (TOU) Pricing**: Demand-response capabilities for grid optimization
- **Comprehensive Evaluation**: 7 publication-ready figures and 4 detailed performance tables

---

## 🏗️ Technical Architecture

### 1. Data Pipeline
- **Source**: Real-world residential electricity and climate data
- **URL**: `https://github.com/Fateme9977/P3/raw/main/data/dataverse_files.zip`
- **Processing**:
  - Interpolation of hourly weather to 1-minute resolution
  - Timestamp synchronization across multiple data streams
  - TOU pricing structure: Peak (16:00-21:00) = $0.30/kWh, Off-Peak = $0.10/kWh
  - 80/20 train/test split

### 2. Physics-Informed Environment (2R-2C Model)

**State Space** (6D):
```
[T_in, T_out, T_mass, Price, Time_sin, Time_cos]
```

**Action Space**: Discrete {0: OFF, 1: ON}

**Thermal Dynamics**:
```
dT_in/dt = (Q_hvac + Q_im + Q_io) / C_in
dT_mass/dt = (Q_mo - Q_im) / C_m
```

Where:
- `R_i, R_w, R_o`: Thermal resistances [K/kW]
- `C_in, C_m`: Thermal capacitances [kWh/K]
- `Q_hvac`: HVAC heating power (4.0 kW nominal)

**Domain Randomization**:
- Each training episode: 7-day continuous chunk
- Parameters sampled from U[0.85×nominal, 1.15×nominal]

### 3. Safety Layer

**Hard Constraint**: 15-minute compressor lockout timer
- Implementation: Action masking at environment level
- If `runtime < 15 min`: Cannot turn OFF
- If `offtime < 15 min`: Cannot turn ON
- Zero violations guaranteed (not via penalty-based soft constraints)

### 4. Agents

**Baseline (Thermostat)**:
- Setpoint: 21°C
- Deadband: ±1.5°C
- Lockout: 15 minutes

**PI-DRL (PPO)**:
- Algorithm: Proximal Policy Optimization
- Safety: Integrated action masking
- Reward: `r = -(λ₁·Cost + λ₂·Discomfort + λ₃·Penalty)`
  - Cost: Energy × Price
  - Discomfort: (T_in - 21)²
  - Penalty: For extreme temperature violations

### 5. Evaluation Suite

**7 High-Resolution Figures**:
1. **Micro-Dynamics**: 4-hour zoom of temperature and actions
2. **Safety Verification**: Histogram of compressor run-times (validates 15-min lockout)
3. **Policy Heatmap**: Hour vs. Outdoor Temp vs. P(HVAC ON)
4. **Multi-Objective Radar**: Cost, Discomfort, Peak Load, Cycles, Energy
5. **Robustness**: Cost sensitivity to building parameter variation
6. **Comfort Distribution**: Split violin plot of indoor temperatures
7. **Price Response**: Average power profile by hour (peak vs. off-peak)

**4 Detailed Tables**:
1. **System Parameters**: Complete specification of thermal model and control parameters
2. **Performance Summary**: Cost, Energy, Discomfort, Cycles (with % improvements)
3. **Grid Impact**: Peak/Off-Peak power analysis
4. **Safety Shield Activity**: Count of masked unsafe actions

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster training

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd <repository-name>

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `torch>=2.0.0`: Deep learning backend
- `stable-baselines3>=2.0.0`: RL algorithms (PPO)
- `gymnasium>=0.28.0`: Environment interface
- `numpy>=1.24.0`: Numerical computing
- `pandas>=2.0.0`: Data manipulation
- `matplotlib>=3.7.0`: Visualization
- `seaborn>=0.12.0`: Statistical plotting
- `requests>=2.31.0`: Data download

---

## 🎬 Usage

### Basic Execution

```bash
python hvac_pidrl_framework.py
```

The script will automatically:
1. Download real-world dataset from GitHub
2. Preprocess and synchronize data
3. Train PI-DRL agent (PPO) with domain randomization
4. Evaluate both Baseline and PI-DRL on test set
5. Generate all 7 figures and 4 tables in `output/` directory

**Expected Runtime**: 15-30 minutes (CPU) / 5-10 minutes (GPU)

### Output Structure

```
output/
├── Figure_1_Micro_Dynamics.png
├── Figure_2_Safety_Verification.png
├── Figure_3_Policy_Heatmap.png
├── Figure_4_Multi_Objective_Radar.png
├── Figure_5_Robustness.png
├── Figure_6_Comfort_Distribution.png
├── Figure_7_Price_Response.png
├── Table_1_System_Parameters.csv
├── Table_1_System_Parameters.txt
├── Table_2_Performance_Summary.csv
├── Table_2_Performance_Summary.txt
├── Table_3_Grid_Impact.csv
├── Table_3_Grid_Impact.txt
├── Table_4_Safety_Shield.csv
└── Table_4_Safety_Shield.txt
```

---

## 📊 Expected Results

### Performance Improvements (PI-DRL vs. Baseline)

| Metric | Improvement |
|--------|------------|
| **Energy Cost** | 10-25% reduction |
| **Peak Demand** | 15-30% reduction |
| **Discomfort** | Comparable or better |
| **Compressor Cycles** | Reduced by 20-40% |
| **Safety Compliance** | 100% (guaranteed) |

### Key Findings

1. **Safety**: Zero lockout violations for both agents
2. **Economics**: Significant cost savings through TOU-aware scheduling
3. **Comfort**: Maintains indoor temperature within ±1.5°C of setpoint
4. **Robustness**: Stable performance across building parameter variations
5. **Grid Impact**: Load shifting from peak to off-peak hours

---

## 🔧 Customization

### Modify System Parameters

Edit the `ThermalModel2R2C` nominal parameters:

```python
self.nominal_params = {
    'R_i': 2.0,    # Internal resistance [K/kW]
    'R_w': 1.5,    # Wall resistance [K/kW]
    'R_o': 0.5,    # Outdoor resistance [K/kW]
    'C_in': 0.15,  # Indoor capacitance [kWh/K]
    'C_m': 0.80,   # Mass capacitance [kWh/K]
    'Q_hvac_max': 4.0,  # HVAC capacity [kW]
}
```

### Adjust Training Duration

```python
total_training_timesteps = 200_000  # Increase for better convergence
```

### Change TOU Pricing

Modify in `DataPipeline.preprocess()`:

```python
df['price'] = np.where((df['hour'] >= 16) & (df['hour'] < 21), 0.30, 0.10)
```

### Tune Reward Function

Edit `SafetyHVACEnv.step()`:

```python
lambda_1 = 1.0   # Cost weight
lambda_2 = 0.5   # Discomfort weight
lambda_3 = 1.0   # Penalty weight
```

---

## 🧪 Testing & Validation

### Verify Safety Constraints

Run the script and check Figure 2: Safety Verification histogram must show **zero counts** for run-times < 15 minutes.

### Check Convergence

Monitor training progress:
- Episode rewards should increase
- Policy should stabilize after ~100k timesteps

### Reproduce Results

For reproducibility, seeds are fixed:
```python
np.random.seed(42)
torch.manual_seed(42)
```

---

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@article{pidrl_hvac_2025,
  title={Robust, Safety-Critical Deep Reinforcement Learning for Residential HVAC Control},
  author={[Your Name]},
  journal={Applied Energy},
  year={2025},
  publisher={Elsevier}
}
```

---

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- Multi-zone HVAC systems
- Cooling mode integration
- Real-time occupancy detection
- Advanced forecasting (weather, price)
- Transfer learning across buildings

---

## 📄 License

This project is licensed under the MIT License.

---

## 📞 Contact

For questions or collaboration:
- **Email**: [your.email@institution.edu]
- **GitHub**: [your-github-profile]

---

## 🙏 Acknowledgments

- **Dataset**: Fateme et al., P3 Project
- **RL Framework**: Stable-Baselines3 team
- **Thermal Modeling**: Based on ISO 13790 standard

---

## 📖 References

1. Lillicrap, T. P., et al. (2015). Continuous control with deep reinforcement learning. *arXiv preprint arXiv:1509.02971*.
2. Schulman, J., et al. (2017). Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*.
3. ISO 13790:2008. Energy performance of buildings.
4. Zhang, Z., et al. (2019). Building HVAC scheduling using reinforcement learning via neural network based model approximation. *BuildSys*.

---

**Last Updated**: December 2025  
**Version**: 1.0.0
