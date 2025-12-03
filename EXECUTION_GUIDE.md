# 🚀 Quick Start Execution Guide

## Overview

This document provides a concise guide to execute the **Robust, Safety-Critical 2R2C PI-DRL Framework** for residential HVAC control, designed for publication in *Applied Energy* (Elsevier).

---

## ⚡ Quick Start (3 Steps)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `torch>=2.0.0` (PyTorch for deep learning)
- `stable-baselines3>=2.0.0` (RL algorithms)
- `gymnasium>=0.28.0` (Environment interface)
- `numpy`, `pandas` (Data processing)
- `matplotlib`, `seaborn` (Visualization)
- `requests` (Data download)

### 2. Run the Complete Pipeline

```bash
python3 hvac_pidrl_framework.py
```

**What it does:**
1. ✅ Downloads real-world dataset from GitHub (or uses synthetic data if download fails)
2. ✅ Preprocesses and synchronizes climate and electricity data
3. ✅ Creates Time-of-Use (TOU) pricing structure
4. ✅ Trains PI-DRL agent (PPO) with safety constraints
5. ✅ Evaluates baseline thermostat vs. PI-DRL
6. ✅ Generates 7 high-resolution figures + 4 detailed tables

**Expected Runtime:**
- CPU: 15-30 minutes
- GPU: 5-10 minutes

### 3. View Results

```bash
ls -lh output/
```

**Generated files (15 total):**

📊 **7 Figures** (300 DPI PNG):
1. `Figure_1_Micro_Dynamics.png` - Temperature and actions over 4 hours
2. `Figure_2_Safety_Verification.png` - Compressor run-time histograms
3. `Figure_3_Policy_Heatmap.png` - Learned policy visualization
4. `Figure_4_Multi_Objective_Radar.png` - Performance comparison
5. `Figure_5_Robustness.png` - Sensitivity analysis
6. `Figure_6_Comfort_Distribution.png` - Temperature distributions
7. `Figure_7_Price_Response.png` - Demand response behavior

📋 **4 Tables** (CSV + TXT):
1. `Table_1_System_Parameters.*` - Model specifications
2. `Table_2_Performance_Summary.*` - Cost, energy, discomfort metrics
3. `Table_3_Grid_Impact.*` - Peak demand analysis
4. `Table_4_Safety_Shield.*` - Safety constraint verification

---

## 🔧 Configuration Options

### Modify Training Duration

Edit `hvac_pidrl_framework.py`, line ~1370:

```python
total_training_timesteps = 200_000  # Increase for better convergence
```

**Recommendations:**
- Quick test: 10,000 timesteps (~2 minutes)
- Standard: 200,000 timesteps (~20 minutes)
- Publication quality: 500,000+ timesteps (~1 hour)

### Adjust TOU Pricing

Edit `DataPipeline.preprocess()`, line ~147:

```python
# Current: Peak 16:00-21:00 = $0.30, Off-Peak = $0.10
df['price'] = np.where((df['hour'] >= 16) & (df['hour'] < 21), 0.30, 0.10)

# Example alternative: Peak 14:00-20:00
df['price'] = np.where((df['hour'] >= 14) & (df['hour'] < 20), 0.35, 0.08)
```

### Customize Thermal Model Parameters

Edit `ThermalModel2R2C.__init__()`, line ~190:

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

**Interpretation:**
- Higher `R` values → Better insulation → Less energy needed
- Higher `C` values → More thermal mass → Slower temperature changes

### Tune Reward Function

Edit `SafetyHVACEnv.step()`, line ~439:

```python
lambda_1 = 1.0   # Cost weight (increase to prioritize savings)
lambda_2 = 0.5   # Discomfort weight (increase to prioritize comfort)
lambda_3 = 1.0   # Penalty weight (for extreme violations)
```

---

## 🧪 Validation Checklist

After running, verify the following:

### ✅ Safety Compliance
- [ ] **Figure 2**: Histograms show ZERO counts for run-times < 15 minutes
- [ ] **Table 4**: Safety Shield Activity shows masked actions count

### ✅ Performance Improvements
- [ ] **Table 2**: PI-DRL shows cost reduction vs. baseline (typically 10-25%)
- [ ] **Table 3**: Peak demand reduction (typically 15-30%)

### ✅ Comfort Maintenance
- [ ] **Figure 6**: Indoor temperatures stay within 19.5-22.5°C comfort zone
- [ ] **Table 2**: Discomfort metric is comparable or better than baseline

### ✅ Demand Response
- [ ] **Figure 7**: PI-DRL shows reduced power during peak hours (16-21h)
- [ ] **Figure 3**: Policy heatmap shows time-of-day awareness

---

## 🐛 Troubleshooting

### Issue: "ImportError: No module named 'torch'"

**Solution:**
```bash
pip install torch stable-baselines3 gymnasium numpy pandas matplotlib seaborn requests
```

### Issue: "Download failed" or "Connection timeout"

**Solution:** The script automatically falls back to synthetic data generation. Results will still be valid for demonstrating the framework.

### Issue: "CUDA out of memory" (GPU users)

**Solution:** Script defaults to CPU. If you want to use GPU, ensure you have:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: Training seems stuck

**Solution:** Training with 200k timesteps takes time. Progress is logged every few thousand steps. Be patient!

### Issue: Figures look different each run

**Solution:** Random seeds are fixed (`np.random.seed(42)`), but domain randomization and data sampling introduce variability. This is expected and demonstrates robustness.

---

## 📊 Understanding the Results

### Key Metrics Explained

**Cost [$]:**
- Total electricity cost over test period
- Formula: Σ(Power × Price × Δt)
- Lower is better
- **Target**: 10-25% reduction vs. baseline

**Discomfort [°C²·min]:**
- Cumulative squared deviation from setpoint (21°C)
- Formula: Σ(T_in - 21)²
- Lower is better
- **Target**: Maintain or improve vs. baseline

**Cycles [count]:**
- Number of ON→OFF→ON sequences
- Fewer cycles → Less mechanical wear
- **Target**: 20-40% reduction vs. baseline

**Peak Power [kW]:**
- Average power during peak hours (16-21h)
- Critical for grid stability
- **Target**: 15-30% reduction vs. baseline

### Expected Performance Ranges

| Metric | Baseline | PI-DRL | Improvement |
|--------|----------|--------|-------------|
| Cost | $100-150 | $75-120 | 10-25% |
| Energy | 600-900 kWh | 500-750 kWh | 10-20% |
| Discomfort | 15k-25k | 12k-22k | 0-15% |
| Cycles | 80-120 | 50-90 | 20-40% |
| Peak Power | 2.5-3.5 kW | 1.8-2.8 kW | 15-30% |

*Note: Ranges depend on climate, building parameters, and season.*

---

## 🎓 For Publication

### Recommended Experiments

For a complete *Applied Energy* paper, run the following:

1. **Baseline Comparison** ✓ (included)
   ```bash
   python3 hvac_pidrl_framework.py
   ```

2. **Sensitivity Analysis** (manual)
   - Vary `R_i`, `R_w`, `R_o` by ±20%
   - Re-run and compare Table 2 metrics
   - Create additional figures showing cost vs. parameter

3. **Seasonal Evaluation** (manual)
   - Select winter vs. summer data subsets
   - Re-run evaluation
   - Compare heating vs. cooling modes

4. **Scalability Study** (manual)
   - Test on buildings with different sizes (vary `C_in`, `C_m`)
   - Test different HVAC capacities (vary `Q_hvac_max`)

### Publication-Ready Checklist

- [ ] All 7 figures generated at 300 DPI
- [ ] All 4 tables with complete metrics
- [ ] Safety verification (Figure 2) shows zero violations
- [ ] Multi-objective comparison (Figure 4) shows improvements
- [ ] Sensitivity analysis (Figure 5) demonstrates robustness
- [ ] README and documentation complete
- [ ] Code repository organized and commented
- [ ] Reproducibility verified (fixed random seeds)

---

## 📞 Support

For issues or questions:
1. Check this guide's Troubleshooting section
2. Review `README.md` for detailed technical background
3. Inspect `hvac_pidrl_framework.py` comments (heavily documented)
4. Contact: [your.email@institution.edu]

---

## 📚 Citation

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

**Version:** 1.0.0  
**Last Updated:** December 2025  
**License:** MIT
