import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

class DrivingBehaviorModel:
    """
    Multi-output neural network for predicting:
    1. Fuel efficiency
    2. Risk score
    """
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build multi-output neural network
        """
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,), name='input')
        
        # Shared layers
        x = layers.Dense(128, activation='relu', name='dense_1')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu', name='dense_2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(32, activation='relu', name='dense_3')(x)
        x = layers.BatchNormalization()(x)
        
        # Fuel efficiency output branch
        fuel_branch = layers.Dense(16, activation='relu', name='fuel_dense')(x)
        fuel_output = layers.Dense(1, activation='linear', name='fuel_efficiency')(fuel_branch)
        
        # Risk score output branch
        risk_branch = layers.Dense(16, activation='relu', name='risk_dense')(x)
        risk_output = layers.Dense(1, activation='sigmoid', name='risk_score')(risk_branch)
        
        # Create model
        self.model = models.Model(
            inputs=inputs,
            outputs=[fuel_output, risk_output],
            name='driving_behavior_model'
        )
        
        # Compile with different loss functions for each output
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'fuel_efficiency': 'mse',
                'risk_score': 'binary_crossentropy'
            },
            loss_weights={
                'fuel_efficiency': 1.0,
                'risk_score': 0.5
            },
            metrics={
                'fuel_efficiency': ['mae', 'mse'],
                'risk_score': ['accuracy', 'AUC']
            }
        )
        
        return self.model
    
    def train(self, X_train, y_fuel_train, y_risk_train, 
              X_val, y_fuel_val, y_risk_val, 
              epochs=100, batch_size=32):
        """
        Train the model
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        # Train
        self.history = self.model.fit(
            X_train,
            {'fuel_efficiency': y_fuel_train, 'risk_score': y_risk_train},
            validation_data=(
                X_val,
                {'fuel_efficiency': y_fuel_val, 'risk_score': y_risk_val}
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions
        """
        predictions = self.model.predict(X, verbose=0)
        fuel_pred, risk_pred = predictions
        
        return {
            'fuel_efficiency': fuel_pred.flatten(),
            'risk_score': risk_pred.flatten()
        }
    
    def evaluate(self, X_test, y_fuel_test, y_risk_test):
        """
        Evaluate model performance
        """
        predictions = self.predict(X_test)
        
        # Fuel efficiency metrics
        fuel_mae = mean_absolute_error(y_fuel_test, predictions['fuel_efficiency'])
        fuel_rmse = np.sqrt(mean_squared_error(y_fuel_test, predictions['fuel_efficiency']))
        fuel_r2 = r2_score(y_fuel_test, predictions['fuel_efficiency'])
        
        # Risk score metrics
        risk_pred_binary = (predictions['risk_score'] > 0.5).astype(int)
        risk_accuracy = np.mean(risk_pred_binary == y_risk_test)
        
        results = {
            'fuel_efficiency': {
                'MAE': fuel_mae,
                'RMSE': fuel_rmse,
                'R2': fuel_r2
            },
            'risk_score': {
                'Accuracy': risk_accuracy
            }
        }
        
        return results
    
    def save(self, filepath):
        """Save model"""
        self.model.save(filepath)
    
    def load(self, filepath):
        """Load model"""
        self.model = keras.models.load_model(filepath)
        return self.model
    
    def get_feature_importance(self, X, feature_names):
        """
        Calculate feature importance using permutation
        """
        baseline_pred = self.predict(X)
        baseline_fuel = baseline_pred['fuel_efficiency']
        
        importances = []
        
        for i, feature in enumerate(feature_names):
            X_permuted = X.copy()
            X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
            
            permuted_pred = self.predict(X_permuted)
            permuted_fuel = permuted_pred['fuel_efficiency']
            
            importance = mean_squared_error(baseline_fuel, permuted_fuel)
            importances.append(importance)
        
        # Normalize
        importances = np.array(importances)
        importances = importances / importances.sum()
        
        return dict(zip(feature_names, importances))


def calculate_risk_score(df):
    """
    Calculate risk score based on driving behavior
    Risk factors: harsh events, speeding, idle time
    """
    risk_score = 0
    
    # Harsh events (40% weight)
    harsh_events = df['harsh_events_count'].values[0] if 'harsh_events_count' in df.columns else 0
    risk_score += min(harsh_events / 10, 1) * 0.4
    
    # Speeding (30% weight)
    avg_speed = df['speed_mean'].values[0] if 'speed_mean' in df.columns else 0
    if avg_speed > 80:  # Assuming speed limit context
        risk_score += min((avg_speed - 80) / 50, 1) * 0.3
    
    # Idle time (20% weight)
    idle_time = df['total_idle_time'].values[0] if 'total_idle_time' in df.columns else 0
    risk_score += min(idle_time / 100, 1) * 0.2
    
    # Speed variance (10% weight)
    speed_std = df['speed_std'].values[0] if 'speed_std' in df.columns else 0
    risk_score += min(speed_std / 20, 1) * 0.1
    
    return min(risk_score, 1.0)


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

class DrivingBehaviorModel:
    """
    Multi-output neural network for predicting:
    1. Fuel efficiency
    2. Risk score
    """
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.model = None
        self.history = None
        
    def build_model(self):
        """
        Build multi-output neural network
        """
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,), name='input')
        
        # Shared layers
        x = layers.Dense(128, activation='relu', name='dense_1')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu', name='dense_2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(32, activation='relu', name='dense_3')(x)
        x = layers.BatchNormalization()(x)
        
        # Fuel efficiency output branch
        fuel_branch = layers.Dense(16, activation='relu', name='fuel_dense')(x)
        fuel_output = layers.Dense(1, activation='linear', name='fuel_efficiency')(fuel_branch)
        
        # Risk score output branch
        risk_branch = layers.Dense(16, activation='relu', name='risk_dense')(x)
        risk_output = layers.Dense(1, activation='sigmoid', name='risk_score')(risk_branch)
        
        # Create model
        self.model = models.Model(
            inputs=inputs,
            outputs=[fuel_output, risk_output],
            name='driving_behavior_model'
        )
        
        # Compile with different loss functions for each output
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss={
                'fuel_efficiency': 'mse',
                'risk_score': 'binary_crossentropy'
            },
            loss_weights={
                'fuel_efficiency': 1.0,
                'risk_score': 0.5
            },
            metrics={
                'fuel_efficiency': ['mae', 'mse'],
                'risk_score': ['accuracy', 'AUC']
            }
        )
        
        return self.model
    
    def train(self, X_train, y_fuel_train, y_risk_train, 
              X_val, y_fuel_val, y_risk_val, 
              epochs=100, batch_size=32):
        """
        Train the model
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        # Train
        self.history = self.model.fit(
            X_train,
            {'fuel_efficiency': y_fuel_train, 'risk_score': y_risk_train},
            validation_data=(
                X_val,
                {'fuel_efficiency': y_fuel_val, 'risk_score': y_risk_val}
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions
        """
        predictions = self.model.predict(X, verbose=0)
        fuel_pred, risk_pred = predictions
        
        return {
            'fuel_efficiency': fuel_pred.flatten(),
            'risk_score': risk_pred.flatten()
        }
    
    def evaluate(self, X_test, y_fuel_test, y_risk_test):
        """
        Evaluate model performance
        """
        predictions = self.predict(X_test)
        
        # Fuel efficiency metrics
        fuel_mae = mean_absolute_error(y_fuel_test, predictions['fuel_efficiency'])
        fuel_rmse = np.sqrt(mean_squared_error(y_fuel_test, predictions['fuel_efficiency']))
        fuel_r2 = r2_score(y_fuel_test, predictions['fuel_efficiency'])
        
        # Risk score metrics
        risk_pred_binary = (predictions['risk_score'] > 0.5).astype(int)
        risk_accuracy = np.mean(risk_pred_binary == y_risk_test)
        
        results = {
            'fuel_efficiency': {
                'MAE': fuel_mae,
                'RMSE': fuel_rmse,
                'R2': fuel_r2
            },
            'risk_score': {
                'Accuracy': risk_accuracy
            }
        }
        
        return results
    
    def save(self, filepath):
        """Save model"""
        self.model.save(filepath)
    
    def load(self, filepath):
        """Load model"""
        self.model = keras.models.load_model(filepath)
        return self.model
    
    def get_feature_importance(self, X, feature_names):
        """
        Calculate feature importance using permutation
        """
        baseline_pred = self.predict(X)
        baseline_fuel = baseline_pred['fuel_efficiency']
        
        importances = []
        
        for i, feature in enumerate(feature_names):
            X_permuted = X.copy()
            X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
            
            permuted_pred = self.predict(X_permuted)
            permuted_fuel = permuted_pred['fuel_efficiency']
            
            importance = mean_squared_error(baseline_fuel, permuted_fuel)
            importances.append(importance)
        
        # Normalize
        importances = np.array(importances)
        importances = importances / importances.sum()
        
        return dict(zip(feature_names, importances))


def calculate_risk_score(df):
    """
    Calculate risk score based on driving behavior
    Risk factors: harsh events, speeding, idle time
    """
    risk_score = 0
    
    # Harsh events (40% weight)
    harsh_events = df['harsh_events_count'].values[0] if 'harsh_events_count' in df.columns else 0
    risk_score += min(harsh_events / 10, 1) * 0.4
    
    # Speeding (30% weight)
    avg_speed = df['speed_mean'].values[0] if 'speed_mean' in df.columns else 0
    if avg_speed > 80:  # Assuming speed limit context
        risk_score += min((avg_speed - 80) / 50, 1) * 0.3
    
    # Idle time (20% weight)
    idle_time = df['total_idle_time'].values[0] if 'total_idle_time' in df.columns else 0
    risk_score += min(idle_time / 100, 1) * 0.2
    
    # Speed variance (10% weight)
    speed_std = df['speed_std'].values[0] if 'speed_std' in df.columns else 0
    risk_score += min(speed_std / 20, 1) * 0.1
    
    return min(risk_score, 1.0)


# Quick test script
if __name__ == "__main__":
   # Step 1: Load data
    print("\n[1/6] Loading data...")
    # Option A: Use your generated CSV
    df = pd.read_csv('driving_data_large.csv')  # ← YOU CAN CHANGE THIS
    
    # Option B: Or generate synthetic data for testing
    # df = generate_sample_data(n_trips=1000)
    
    # Step 2: Preprocessing
    preprocessor = DrivingDataPreprocessor()
    
    # Step 3: Calculate targets (fuel efficiency & risk score)
    targets_df = calculate_targets(df)
    
    # Step 4: Train model
    model = DrivingBehaviorModel(input_dim)
    history = model.train(...)
    
    # Step 5: Evaluate
    results = model.evaluate(...)
    
    # Step 6: Save
    model.save('models/driving_model.h5')
    preprocessor.save('models/preprocessor.pkl')