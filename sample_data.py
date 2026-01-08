"""
Generate realistic driving data CSV for SmartDrive Insights
Creates data with columns: trip_id, timestamp, speed, rpm, engine_on
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_realistic_trip(trip_id, start_time, trip_type='normal'):
    """
    Generate a single realistic trip with various driving patterns
    
    Trip types:
    - normal: Regular commute driving
    - aggressive: Fast acceleration, high speeds
    - eco: Smooth, fuel-efficient driving
    - city: Stop-and-go traffic
    - highway: Steady high-speed driving
    """
    
    if trip_type == 'normal':
        duration_minutes = random.randint(15, 45)
        base_speed = random.randint(45, 70)
        speed_variance = 15
        base_rpm = random.randint(2200, 2800)
        
    elif trip_type == 'aggressive':
        duration_minutes = random.randint(10, 30)
        base_speed = random.randint(70, 90)
        speed_variance = 25
        base_rpm = random.randint(3000, 3800)
        
    elif trip_type == 'eco':
        duration_minutes = random.randint(20, 50)
        base_speed = random.randint(50, 65)
        speed_variance = 8
        base_rpm = random.randint(1800, 2200)
        
    elif trip_type == 'city':
        duration_minutes = random.randint(20, 40)
        base_speed = random.randint(25, 45)
        speed_variance = 20
        base_rpm = random.randint(1500, 2500)
        
    else:  # highway
        duration_minutes = random.randint(30, 90)
        base_speed = random.randint(90, 110)
        speed_variance = 10
        base_rpm = random.randint(2500, 3200)
    
    # Generate data points (1 sample every 30 seconds)
    samples_per_trip = duration_minutes * 2
    trip_data = []
    
    current_time = start_time
    current_speed = 0
    current_rpm = 800  # Idle RPM
    engine_on = 1
    
    for i in range(samples_per_trip):
        # Simulate realistic driving phases
        progress = i / samples_per_trip
        
        # Starting phase (0-15%)
        if progress < 0.15:
            target_speed = base_speed * (progress / 0.15)
            target_rpm = 800 + (base_rpm - 800) * (progress / 0.15)
            
        # Cruising phase (15-85%)
        elif progress < 0.85:
            # Add realistic variations
            if trip_type == 'city':
                # Simulate traffic lights and stops
                cycle_position = (i % 20) / 20
                if cycle_position < 0.3:  # Stopped at light
                    target_speed = 0
                    target_rpm = 800
                elif cycle_position < 0.5:  # Accelerating
                    target_speed = base_speed * ((cycle_position - 0.3) / 0.2)
                    target_rpm = 800 + (base_rpm - 800) * ((cycle_position - 0.3) / 0.2)
                else:  # Moving
                    target_speed = base_speed + np.random.normal(0, speed_variance)
                    target_rpm = base_rpm + np.random.normal(0, 300)
            else:
                # Normal cruising with variations
                target_speed = base_speed + np.sin(i/10) * speed_variance/2 + np.random.normal(0, speed_variance/3)
                target_rpm = base_rpm + np.random.normal(0, 200)
            
            # Simulate occasional harsh events for aggressive driving
            if trip_type == 'aggressive' and random.random() < 0.05:
                target_speed = min(target_speed * 1.3, 130)
                target_rpm = min(target_rpm * 1.2, 5000)
                
        # Stopping phase (85-100%)
        else:
            remaining_progress = (1 - progress) / 0.15
            target_speed = base_speed * remaining_progress
            target_rpm = 800 + (base_rpm - 800) * remaining_progress
        
        # Smooth transitions (realistic acceleration/deceleration)
        speed_change = (target_speed - current_speed) * 0.3
        current_speed = max(0, current_speed + speed_change)
        
        rpm_change = (target_rpm - current_rpm) * 0.3
        current_rpm = max(800, min(6000, current_rpm + rpm_change))
        
        # Engine on/off logic
        if current_speed < 1 and i > 5:  # Not at start
            engine_on = 1 if random.random() > 0.3 else 1  # Usually keep engine on
            if engine_on == 0:
                current_rpm = 0
        else:
            engine_on = 1
        
        # Add noise to make it realistic
        noisy_speed = max(0, current_speed + np.random.normal(0, 0.5))
        noisy_rpm = max(0, current_rpm + np.random.normal(0, 50))
        
        trip_data.append({
            'trip_id': trip_id,
            'timestamp': current_time,
            'speed': round(noisy_speed, 2),
            'rpm': round(noisy_rpm, 0),
            'engine_on': engine_on
        })
        
        current_time += timedelta(seconds=30)
    
    return trip_data

def generate_multi_day_dataset(num_trips=100, start_date='2024-01-01'):
    """
    Generate a complete dataset with multiple trips over several days
    """
    all_trips = []
    current_date = pd.Timestamp(start_date)
    
    # Distribution of trip types
    trip_types = ['normal', 'aggressive', 'eco', 'city', 'highway']
    trip_type_weights = [0.5, 0.15, 0.15, 0.15, 0.05]  # Most trips are normal
    
    # Common trip times
    morning_rush = (7, 9)
    evening_rush = (17, 19)
    midday = (11, 14)
    
    for trip_num in range(num_trips):
        # Determine trip time (more trips during rush hours)
        time_slot = random.choices(
            ['morning_rush', 'midday', 'evening_rush', 'other'],
            weights=[0.35, 0.15, 0.35, 0.15]
        )[0]
        
        if time_slot == 'morning_rush':
            hour = random.randint(morning_rush[0], morning_rush[1])
        elif time_slot == 'evening_rush':
            hour = random.randint(evening_rush[0], evening_rush[1])
        elif time_slot == 'midday':
            hour = random.randint(midday[0], midday[1])
        else:
            hour = random.randint(10, 22)
        
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        
        trip_start = current_date + timedelta(hours=hour, minutes=minute, seconds=second)
        
        # Select trip type
        trip_type = random.choices(trip_types, weights=trip_type_weights)[0]
        
        # Generate trip
        trip_id = f"TRIP_{trip_num+1:04d}"
        trip_data = generate_realistic_trip(trip_id, trip_start, trip_type)
        all_trips.extend(trip_data)
        
        # Move to next trip (could be same day or next day)
        if random.random() < 0.3:  # 30% chance to move to next day
            current_date += timedelta(days=1)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_trips)
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df

def add_derived_columns(df):
    """
    Add optional derived columns that can be useful
    """
    df_enhanced = df.copy()
    
    # Calculate fuel_rate (estimated based on speed and RPM)
    df_enhanced['fuel_rate'] = (
        (df_enhanced['rpm'] / 1000) * 0.5 + 
        (df_enhanced['speed'] / 100) * 0.3 + 
        np.random.normal(0, 0.1, len(df_enhanced))
    )
    df_enhanced['fuel_rate'] = df_enhanced['fuel_rate'].clip(lower=0)
    
    # Add day of week and hour features
    df_enhanced['day_of_week'] = pd.to_datetime(df_enhanced['timestamp']).dt.dayofweek
    df_enhanced['hour'] = pd.to_datetime(df_enhanced['timestamp']).dt.hour
    
    return df_enhanced

def generate_and_save_datasets():
    """
    Generate multiple dataset sizes for different use cases
    """
    print("🚗 Generating SmartDrive Sample Datasets...")
    print("=" * 60)
    
    # Dataset 1: Small - for testing (50 trips)
    print("\n[1/4] Generating SMALL dataset (50 trips)...")
    df_small = generate_multi_day_dataset(num_trips=50, start_date='2024-11-01')
    df_small.to_csv('driving_data_small.csv', index=False)
    print(f"✅ Saved: driving_data_small.csv")
    print(f"   - Rows: {len(df_small):,}")
    print(f"   - Trips: {df_small['trip_id'].nunique()}")
    print(f"   - Date Range: {df_small['timestamp'].min()} to {df_small['timestamp'].max()}")
    
    # Dataset 2: Medium - for development (200 trips)
    print("\n[2/4] Generating MEDIUM dataset (200 trips)...")
    df_medium = generate_multi_day_dataset(num_trips=200, start_date='2024-10-01')
    df_medium.to_csv('driving_data_medium.csv', index=False)
    print(f"✅ Saved: driving_data_medium.csv")
    print(f"   - Rows: {len(df_medium):,}")
    print(f"   - Trips: {df_medium['trip_id'].nunique()}")
    print(f"   - Date Range: {df_medium['timestamp'].min()} to {df_medium['timestamp'].max()}")
    
    # Dataset 3: Large - for training (1000 trips)
    print("\n[3/4] Generating LARGE dataset (1000 trips)...")
    df_large = generate_multi_day_dataset(num_trips=1000, start_date='2024-01-01')
    df_large.to_csv('driving_data_large.csv', index=False)
    print(f"✅ Saved: driving_data_large.csv")
    print(f"   - Rows: {len(df_large):,}")
    print(f"   - Trips: {df_large['trip_id'].nunique()}")
    print(f"   - Date Range: {df_large['timestamp'].min()} to {df_large['timestamp'].max()}")
    
    # Dataset 4: Enhanced - with additional features (200 trips)
    print("\n[4/4] Generating ENHANCED dataset (200 trips with extra columns)...")
    df_enhanced = generate_multi_day_dataset(num_trips=200, start_date='2024-09-01')
    df_enhanced = add_derived_columns(df_enhanced)
    df_enhanced.to_csv('driving_data_enhanced.csv', index=False)
    print(f"✅ Saved: driving_data_enhanced.csv")
    print(f"   - Rows: {len(df_enhanced):,}")
    print(f"   - Trips: {df_enhanced['trip_id'].nunique()}")
    print(f"   - Columns: {', '.join(df_enhanced.columns)}")
    
    # Generate statistics
    print("\n" + "=" * 60)
    print("📊 Dataset Statistics (LARGE dataset):")
    print("=" * 60)
    print(f"\nSpeed Statistics:")
    print(f"  Mean: {df_large['speed'].mean():.2f} km/h")
    print(f"  Min: {df_large['speed'].min():.2f} km/h")
    print(f"  Max: {df_large['speed'].max():.2f} km/h")
    print(f"  Std: {df_large['speed'].std():.2f} km/h")
    
    print(f"\nRPM Statistics:")
    print(f"  Mean: {df_large['rpm'].mean():.0f}")
    print(f"  Min: {df_large['rpm'].min():.0f}")
    print(f"  Max: {df_large['rpm'].max():.0f}")
    print(f"  Std: {df_large['rpm'].std():.0f}")
    
    print(f"\nEngine On/Off:")
    print(f"  Engine On: {(df_large['engine_on'] == 1).sum():,} samples ({(df_large['engine_on'] == 1).mean()*100:.1f}%)")
    print(f"  Engine Off: {(df_large['engine_on'] == 0).sum():,} samples ({(df_large['engine_on'] == 0).mean()*100:.1f}%)")
    
    # Sample preview
    print("\n" + "=" * 60)
    print("👀 Sample Data Preview (first 10 rows):")
    print("=" * 60)
    print(df_large.head(10).to_string(index=False))
    
    print("\n" + "=" * 60)
    print("All datasets generated successfully!")
    print("=" * 60)
    print("\nFiles created:")
    print("  1. driving_data_small.csv - Quick testing")
    print("  2. driving_data_medium.csv - Development")
    print("  3. driving_data_large.csv - Model training")
    print("  4. driving_data_enhanced.csv - With extra features")
    print("\n🚀 Ready to use with SmartDrive Insights!")

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Generate all datasets
    generate_and_save_datasets()