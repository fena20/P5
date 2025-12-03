#!/usr/bin/env python3
"""
Test script with FIXED reward function to verify proper behavior.
This should show PI-DRL actually using the HVAC system.
"""

import sys
import warnings
warnings.filterwarnings('ignore')

from hvac_pidrl_framework import (
    DataPipeline, ThermalModel2R2C, SafetyHVACEnv,
    ThermostatController, train_pidrl_agent, EvaluationFramework,
    sanity_check_heating_physics
)

def main():
    print("\n" + "="*80)
    print("  FIXED PI-DRL TEST (Proper Reward Weights)")
    print("="*80 + "\n")
    
    # Step 1: Generate data
    print("STEP 1: DATA GENERATION")
    print("-" * 80)
    pipeline = DataPipeline()
    pipeline._generate_synthetic_data()
    df = pipeline.preprocess()
    
    # Use 2 weeks for quick test
    df = df.iloc[:20160].reset_index(drop=True)  # 14 days
    
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx].reset_index(drop=True)
    test_data = df.iloc[split_idx:].reset_index(drop=True)
    
    print(f"Training: {len(train_data)} steps ({len(train_data)/(60*24):.1f} days)")
    print(f"Test: {len(test_data)} steps ({len(test_data)/(60*24):.1f} days)\n")
    
    # Step 1.5: Sanity check
    sanity_check_heating_physics(train_data)
    
    # Step 2: Environment
    print("STEP 2: ENVIRONMENT")
    print("-" * 80)
    train_env = SafetyHVACEnv(
        data=train_data,
        episode_length=min(3 * 24 * 60, len(train_data)),  # 3 days
        domain_randomization=True,
        add_noise=True,
        lockout_time=15
    )
    print("✓ Environment created\n")
    
    # Step 3: Train (moderate length)
    print("STEP 3: TRAIN PI-DRL")
    print("-" * 80)
    print("⚠️  With FIXED reward: lambda_discomfort = 50.0 (was 0.5)")
    print("⚠️  Training for 20k timesteps (~4-5 episodes)")
    print()
    pidrl_model = train_pidrl_agent(train_env, total_timesteps=20_000, verbose=1)
    
    # Step 4: Evaluate
    print("\nSTEP 4: EVALUATE")
    print("-" * 80)
    evaluator = EvaluationFramework(output_dir="output")
    test_thermal_model = ThermalModel2R2C()
    
    baseline_controller = ThermostatController(T_set=21.0, deadband=1.5, lockout_time=15)
    evaluator.evaluate_agent(
        agent=baseline_controller,
        agent_type='baseline',
        data=test_data,
        thermal_model=test_thermal_model,
        episode_length=len(test_data)
    )
    
    evaluator.evaluate_agent(
        agent=pidrl_model,
        agent_type='pidrl',
        data=test_data,
        thermal_model=test_thermal_model,
        episode_length=len(test_data)
    )
    
    # Step 5: Quick behavior check
    print("\nSTEP 5: BEHAVIOR VERIFICATION")
    print("-" * 80)
    
    baseline = evaluator.results['baseline']
    pidrl = evaluator.results['pidrl']
    
    # Check if PI-DRL is actually using the system
    pidrl_on_fraction = sum(pidrl['action_history']) / len(pidrl['action_history'])
    baseline_on_fraction = sum(baseline['action_history']) / len(baseline['action_history'])
    
    print(f"Baseline ON fraction: {baseline_on_fraction:.2%}")
    print(f"PI-DRL ON fraction:   {pidrl_on_fraction:.2%}")
    
    if pidrl_on_fraction < 0.05:
        print("  ❌ FAIL: PI-DRL still not using HVAC (< 5% ON time)")
        print("  → Reward weights may still need adjustment")
    elif pidrl_on_fraction > 0.95:
        print("  ⚠️  WARNING: PI-DRL always ON (> 95% ON time)")
        print("  → Agent may be too comfort-focused")
    else:
        print("  ✅ PASS: PI-DRL is cycling properly")
    
    # Check temperature maintenance
    pidrl_temps = pidrl['T_in_history']
    pidrl_avg_temp = sum(pidrl_temps) / len(pidrl_temps)
    pidrl_in_comfort = sum(1 for T in pidrl_temps if 19.5 <= T <= 22.5) / len(pidrl_temps)
    
    print(f"\nPI-DRL Temperature Stats:")
    print(f"  Average: {pidrl_avg_temp:.2f}°C")
    print(f"  In comfort band (19.5-22.5°C): {pidrl_in_comfort:.1%}")
    
    if pidrl_avg_temp < 19.0:
        print("  ❌ FAIL: Average temperature too low (< 19°C)")
    elif pidrl_avg_temp > 23.0:
        print("  ❌ FAIL: Average temperature too high (> 23°C)")
    else:
        print("  ✅ PASS: Temperature maintained near setpoint")
    
    # Check cycles
    print(f"\nCompressor Cycles:")
    print(f"  Baseline: {baseline['cycles']}")
    print(f"  PI-DRL:   {pidrl['cycles']}")
    
    if pidrl['cycles'] == 0:
        print("  ❌ FAIL: No cycles (always OFF or always ON)")
    else:
        print("  ✅ PASS: PI-DRL is cycling")
    
    # Step 6: Generate outputs
    print("\nSTEP 6: GENERATE OUTPUTS")
    print("-" * 80)
    evaluator.generate_all_outputs()
    
    print("\n" + "="*80)
    print("✅ TEST COMPLETE!")
    print("="*80)
    print("\n📊 Check output/ directory for figures")
    print("   Key figures to review:")
    print("   - Figure_1: Should show both agents cycling ON/OFF")
    print("   - Figure_2: Should show multiple cycles, all ≥15 min")
    print("   - Figure_3: Should show policy structure (not all zeros)")
    print("   - Figure_6: Both temps should be near 21°C comfort zone")
    print()

if __name__ == "__main__":
    main()
