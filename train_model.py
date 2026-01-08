"""
Training script for SmartDrive AI model
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from data_preprocessing import DrivingDataPreprocessor
from driving_model import DrivingBehaviorModel, calculate_risk_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_sample_data(n_trips=1000):
    """
    Generate synthetic driving data for demonstration
    """
    np.random.seed(42)
    
    data = []
    for trip_id in range(n_trips):
        # Trip characteristics
        trip_duration = np.random.randint(10, 120)  # 10-120 minutes
        samples_per_trip = int(trip_duration * 2)  # 2 samples per minute
        
        # Base patterns
        base_speed = np.random.normal(60, 15)
        base_rpm = np.random.normal(2500, 500)
        
        # Generate trip data
        for i in range(samples_per_trip):
            timestamp = pd.Timestamp('2024-01-01') + pd.Timedelta(minutes=trip_id*120 + i*0.5)
            
            # Add realistic variations
            speed = max(0, base_speed + np.random.normal(0, 10) + 
                       np.sin(i/10) * 15)  # Traffic patterns
            rpm = max(800, base_rpm + np.random.normal(0, 300))
            
            # Engine state
            engine_on = 1 if speed > 0 or rpm > 800 else 0
            
            # Fuel rate (inversely related to efficiency)
            fuel_rate = (rpm / 100) + (speed / 50) + np.random.normal(0, 0.5)
            
            data.append({
                'trip_id': f'trip_{trip_id:04d}',
                'timestamp': timestamp,
                'speed': speed,
                'rpm': rpm,
                'engine_on': engine_on,
                'fuel_rate': max(0, fuel_rate)
            })
    
    return pd.DataFrame(data)

def calculate_targets(df):
    """
    Calculate target variables for each trip
    """
    trip_targets = []
    
    for trip_id in df['trip_id'].unique():
        trip_df = df[df['trip_id'] == trip_id].copy()
        
        # Calculate fuel efficiency (km/l)
        total_distance = trip_df['speed'].sum() / 60  # km
        total_fuel = trip_df['fuel_rate'].sum() / 60  # liters
        fuel_efficiency = total_distance / (total_fuel + 1)  # Avoid division by zero
        
        # Calculate risk score
        risk_score = calculate_risk_score(
            pd.DataFrame([{
                'harsh_events_count': ((trip_df['speed'].diff().abs() > 10).sum()),
                'speed_mean': trip_df['speed'].mean(),
                'total_idle_time': ((trip_df['speed'] < 5) & (trip_df['engine_on'] == 1)).sum(),
                'speed_std': trip_df['speed'].std()
            }])
        )
        
        trip_targets.append({
            'trip_id': trip_id,
            'fuel_efficiency': fuel_efficiency,
            'risk_score': risk_score
        })
    
    return pd.DataFrame(trip_targets)

def plot_training_history(history):
    """
    Plot training metrics
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Fuel Efficiency MAE
    axes[0, 1].plot(history.history['fuel_efficiency_mae'], label='Train MAE')
    axes[0, 1].plot(history.history['val_fuel_efficiency_mae'], label='Val MAE')
    axes[0, 1].set_title('Fuel Efficiency MAE')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Risk Score Accuracy
    axes[1, 0].plot(history.history['risk_score_accuracy'], label='Train Acc')
    axes[1, 0].plot(history.history['val_risk_score_accuracy'], label='Val Acc')
    axes[1, 0].set_title('Risk Score Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Learning Rate
    if 'lr' in history.history:
        axes[1, 1].plot(history.history['lr'])
        axes[1, 1].set_title('Learning Rate')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('LR')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Training history saved to training_history.png")

def main():
    """
    Main training pipeline
    """
    print("=" * 50)
    print("SmartDrive AI Model Training")
    print("=" * 50)
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Step 1: Generate or load data
    print("\n[1/6] Loading data...")
    # For real implementation, load from CSV:
    # df = pd.read_csv('driving_data.csv')
    df = generate_sample_data(n_trips=1000)
    print(f"Loaded {len(df)} data points from {df['trip_id'].nunique()} trips")
    
    # Step 2: Preprocessing
    print("\n[2/6] Preprocessing data...")
    preprocessor = DrivingDataPreprocessor()
    
    # Calculate targets
    targets_df = calculate_targets(df)
    
    # Merge targets with features
    X, _, trip_ids = preprocessor.fit_transform(df)
    
    # Align targets with processed features
    y_fuel = targets_df.set_index('trip_id').loc[trip_ids, 'fuel_efficiency'].values
    y_risk = targets_df.set_index('trip_id').loc[trip_ids, 'risk_score'].values
    y_risk_binary = (y_risk > 0.5).astype(int)  # Convert to binary
    
    print(f"Features shape: {X.shape}")
    print(f"Fuel efficiency range: {y_fuel.min():.2f} - {y_fuel.max():.2f}")
    print(f"Risk score range: {y_risk.min():.2f} - {y_risk.max():.2f}")
    
    # Save preprocessor
    preprocessor.save('models/preprocessor.pkl')
    print("Preprocessor saved to models/preprocessor.pkl")
    
    # Step 3: Split data
    print("\n[3/6] Splitting data...")
    X_train, X_test, y_fuel_train, y_fuel_test, y_risk_train, y_risk_test = train_test_split(
        X, y_fuel, y_risk_binary, test_size=0.2, random_state=42
    )
    
    X_train, X_val, y_fuel_train, y_fuel_val, y_risk_train, y_risk_val = train_test_split(
        X_train, y_fuel_train, y_risk_train, test_size=0.2, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Step 4: Build and train model
    print("\n[4/6] Training model...")
    input_dim = X_train.shape[1]
    model = DrivingBehaviorModel(input_dim)
    model.build_model()
    
    print(model.model.summary())
    
    history = model.train(
        X_train.values, y_fuel_train, y_risk_train,
        X_val.values, y_fuel_val, y_risk_val,
        epochs=100,
        batch_size=32
    )
    
    # Step 5: Evaluate
    print("\n[5/6] Evaluating model...")
    results = model.evaluate(X_test.values, y_fuel_test, y_risk_test)
    
    print("\nModel Performance:")
    print("-" * 40)
    print("Fuel Efficiency Metrics:")
    for metric, value in results['fuel_efficiency'].items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nRisk Score Metrics:")
    for metric, value in results['risk_score'].items():
        print(f"  {metric}: {value:.4f}")
    
    # Step 6: Save model
    print("\n[6/6] Saving model...")
    model.save('models/driving_model.h5')
    print("Model saved to models/driving_model.h5")
    
    # Plot training history
    plot_training_history(history)
    
    # Feature importance
    print("\nCalculating feature importance...")
    importance = model.get_feature_importance(X_test.values, X.columns)
    
    print("\nTop 10 Important Features:")
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    for feature, score in sorted_importance[:10]:
        print(f"  {feature}: {score:.4f}")
    
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)

if __name__ == "__main__":
    main()