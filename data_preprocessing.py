import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

class DrivingDataPreprocessor:
    """
    Preprocessing pipeline for driving behavior data
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        
    def create_features(self, df):
        """
        Feature engineering for driving behavior
        """
        df = df.copy()
        
        # Convert timestamp to datetime if not already
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Speed-based features
        df['speed_variance'] = df.groupby('trip_id')['speed'].transform('std')
        df['avg_speed'] = df.groupby('trip_id')['speed'].transform('mean')
        df['max_speed'] = df.groupby('trip_id')['speed'].transform('max')
        df['speed_changes'] = df.groupby('trip_id')['speed'].transform(
            lambda x: (x.diff().abs().sum())
        )
        
        # Acceleration features - calculate using timestamp differences
        if 'timestamp' in df.columns:
            df['time_diff'] = df.groupby('trip_id')['timestamp'].diff().dt.total_seconds()
            # Calculate acceleration for each row directly
            df['acceleration'] = df.groupby('trip_id')['speed'].diff() / df['time_diff']
            df['acceleration'] = df['acceleration'].fillna(0)
        else:
            # If no timestamp, assume 30 second intervals
            df['acceleration'] = df.groupby('trip_id')['speed'].diff() / 30
            df['acceleration'] = df['acceleration'].fillna(0)
        df['harsh_acceleration'] = (df['acceleration'] > 2.5).astype(int)
        df['harsh_braking'] = (df['acceleration'] < -2.5).astype(int)
        df['harsh_events_count'] = df.groupby('trip_id')['harsh_acceleration'].transform('sum') + \
                                    df.groupby('trip_id')['harsh_braking'].transform('sum')
        
        # Idle time features
        df['idle_time'] = ((df['speed'] < 5) & (df['engine_on'] == 1)).astype(int)
        df['total_idle_time'] = df.groupby('trip_id')['idle_time'].transform('sum')
        
        # RPM efficiency
        df['rpm_efficiency'] = df['speed'] / (df['rpm'] + 1)  # Avoid division by zero
        df['avg_rpm'] = df.groupby('trip_id')['rpm'].transform('mean')
        
        # Time-based features
        if 'timestamp' in df.columns:
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9) | 
                                  (df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
            
            # Trip duration
            df['trip_duration'] = df.groupby('trip_id')['timestamp'].transform(
                lambda x: (x.max() - x.min()).total_seconds() / 60
            )
        else:
            # Default values if no timestamp
            df['hour'] = 12
            df['day_of_week'] = 1
            df['is_weekend'] = 0
            df['is_rush_hour'] = 0
            df['trip_duration'] = df.groupby('trip_id').size() * 0.5  # Assume 30 sec intervals
        
        # Trip distance - must be calculated before fuel_efficiency
        df['trip_distance'] = df.groupby('trip_id')['speed'].transform(
            lambda x: (x.sum() / 60)  # Approximate distance in km
        )
        
        # Fuel consumption patterns - now trip_distance exists
        if 'fuel_rate' in df.columns:
            df['avg_fuel_rate'] = df.groupby('trip_id')['fuel_rate'].transform('mean')
            df['fuel_efficiency_calc'] = df['trip_distance'] / (df['avg_fuel_rate'] * df['trip_duration'] + 1)
        else:
            # Estimate fuel rate if not provided
            df['estimated_fuel_rate'] = (df['rpm'] / 1000) + (df['speed'] / 100)
            df['avg_fuel_rate'] = df.groupby('trip_id')['estimated_fuel_rate'].transform('mean')
            df['fuel_efficiency_calc'] = df['trip_distance'] / (df['avg_fuel_rate'] * df['trip_duration'] + 1)
        
        return df
    
    def aggregate_trip_features(self, df):
        """
        Aggregate features at trip level for model training
        """
        # Define aggregation rules dynamically based on available columns
        agg_dict = {}
        
        # Speed features (always present)
        if 'speed' in df.columns:
            agg_dict['speed'] = ['mean', 'max', 'std']
        
        # RPM features
        if 'rpm' in df.columns:
            agg_dict['rpm'] = ['mean', 'max']
        
        # Acceleration features
        if 'acceleration' in df.columns:
            agg_dict['acceleration'] = ['mean', 'std']
        
        # Event counts
        if 'harsh_acceleration' in df.columns:
            agg_dict['harsh_acceleration'] = 'sum'
        if 'harsh_braking' in df.columns:
            agg_dict['harsh_braking'] = 'sum'
        if 'harsh_events_count' in df.columns:
            agg_dict['harsh_events_count'] = 'first'
        
        # Idle time
        if 'total_idle_time' in df.columns:
            agg_dict['total_idle_time'] = 'first'
        
        # Efficiency metrics
        if 'rpm_efficiency' in df.columns:
            agg_dict['rpm_efficiency'] = 'mean'
        
        # Trip metrics
        if 'trip_duration' in df.columns:
            agg_dict['trip_duration'] = 'first'
        if 'trip_distance' in df.columns:
            agg_dict['trip_distance'] = 'first'
        
        # Time features
        if 'is_rush_hour' in df.columns:
            agg_dict['is_rush_hour'] = 'mean'
        if 'is_weekend' in df.columns:
            agg_dict['is_weekend'] = 'first'
        
        # Fuel rate
        if 'avg_fuel_rate' in df.columns:
            agg_dict['avg_fuel_rate'] = 'first'
        
        trip_features = df.groupby('trip_id').agg(agg_dict).reset_index()
        
        # Flatten column names
        trip_features.columns = ['_'.join(col).strip('_') if isinstance(col, tuple) else col 
                                 for col in trip_features.columns.values]
        
        return trip_features
    
    def fit_transform(self, df, target_col=None):
        """
        Fit preprocessor and transform data
        """
        # Feature engineering
        df = self.create_features(df)
        
        # Aggregate to trip level
        trip_data = self.aggregate_trip_features(df)
        
        # Separate features and target
        if target_col and target_col in trip_data.columns:
            y = trip_data[target_col]
            X = trip_data.drop(columns=[target_col, 'trip_id'])
        else:
            y = None
            X = trip_data.drop(columns=['trip_id'])
        
        # Store feature columns
        self.feature_columns = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        return X_scaled, y, trip_data['trip_id']
    
    def transform(self, df):
        """
        Transform new data using fitted preprocessor
        """
        # Feature engineering
        df = self.create_features(df)
        
        # Aggregate to trip level
        trip_data = self.aggregate_trip_features(df)
        
        # Keep only training features
        X = trip_data.drop(columns=['trip_id'])
        X = X[self.feature_columns]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        return X_scaled, trip_data['trip_id']
    
    def save(self, filepath):
        """Save preprocessor"""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath):
        """Load preprocessor"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


# Example usage
if __name__ == "__main__":
    # Load sample data
    print("Testing preprocessor with sample data...")
    
    # Try to load CSV if it exists
    import os
    if os.path.exists('data/driving_data_small.csv'):
        df = pd.read_csv('data/driving_data_small.csv')
        print(f"Loaded {len(df)} rows from driving_data_small.csv")
    elif os.path.exists('data/driving_data_medium.csv'):
        df = pd.read_csv('data/driving_data_medium.csv')
        print(f"Loaded {len(df)} rows from driving_data_medium.csv")
    else:
        print("No CSV file found. Please run generate_sample_data.py first")
        print("Example: python generate_sample_data.py")
        exit(1)
    
    # Initialize preprocessor
    preprocessor = DrivingDataPreprocessor()
    
    # Fit and transform
    print("\nPreprocessing data...")
    X, y, trip_ids = preprocessor.fit_transform(df)
    
    print(f"\nResults:")
    print(f"  Features shape: {X.shape}")
    print(f"  Number of trips: {len(trip_ids.unique())}")
    print(f"  Feature columns: {list(X.columns)}")
    
    # Save preprocessor
    os.makedirs('models', exist_ok=True)
    preprocessor.save('models/preprocessor.pkl')
    print("\n✅ Preprocessor saved to models/preprocessor.pkl")
    
    print("\nPreprocessor ready for use")