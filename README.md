# Robust, Safety-Critical 2R2C PI-DRL Framework for Residential HVAC

This repository contains a complete implementation of a Physics-Informed Deep Reinforcement Learning (PI-DRL) framework for residential HVAC control, designed for high-impact publication in Applied Energy (Elsevier).

## Features

- **2R-2C Thermal Model**: Physics-informed environment based on equivalent circuit model
- **Domain Randomization**: Robust training with parameter uncertainty (85-115% of nominal)
- **Safety Layer**: Hard constraints via action masking (15-minute lockout timer)
- **Time-of-Use Pricing**: Peak (16-21h: $0.30/kWh) and Off-Peak ($0.10/kWh) pricing
- **Comprehensive Evaluation**: 7 publication-quality figures and 4 detailed tables

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Simply run the main script:

```bash
python hvac_pi_drl.py
```

The script will:
1. Automatically download the dataset from GitHub
2. Extract and preprocess the data
3. Train the PI-DRL agent (PPO) with domain randomization
4. Evaluate both baseline (thermostat) and PI-DRL agents
5. Generate all figures and tables in the `output/` directory

## Output

All outputs are saved to the `output/` directory:

### Figures (300 DPI PNG)
- `Fig1_MicroDynamics.png`: 4-hour zoom of temperature dynamics
- `Fig2_SafetyVerification.png`: Compressor run-time histogram
- `Fig3_PolicyHeatmap.png`: Policy visualization (Hour vs Outdoor Temp)
- `Fig4_MultiObjectiveRadar.png`: Multi-objective performance comparison
- `Fig5_Robustness.png`: Sensitivity analysis (Cost vs R-value multiplier)
- `Fig6_ComfortDistribution.png`: Indoor temperature distribution
- `Fig7_PriceResponse.png`: Average power profile vs time of day

### Tables
- `Table1_SystemParameters.txt`: Physical system parameters
- `Table2_PerformanceSummary.csv`: Performance metrics comparison
- `Table3_GridImpact.csv`: Peak vs Off-Peak power analysis
- `Table4_SafetyShield.txt`: Safety layer activity statistics

## Technical Details

### State Space
- Indoor temperature (T_in) with Gaussian noise N(0, 0.1)
- Outdoor temperature (T_out)
- Mass temperature (T_mass)
- TOU price signal
- Time encoding (sin/cos)

### Action Space
- Discrete: {0: OFF, 1: ON}
- Safety constraints: 15-minute minimum runtime/offtime

### Reward Function
r_t = -[λ₁·Cost + λ₂·(T_in - 21)² + λ₃·Penalty]

Where:
- Cost = P_hvac × Price × Δt
- Discomfort = (T_in - T_set)²
- Penalty = 1.0 if safety constraint violated

## Citation

If you use this code in your research, please cite:

```
[Your citation will go here]
```

## License

[Specify your license]
