from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
from datetime import datetime
import logging

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model and preprocessor
model = None
preprocessor = None

def load_models():
    """Load trained model and preprocessor"""
    global model, preprocessor
    try:
        model = keras.models.load_model('models/driving_model.h5')
        with open('models/preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        raise

# Load models on startup
load_models()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'preprocessor_loaded': preprocessor is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Real-time prediction endpoint
    Expects JSON with driving data
    """
    try:
        data = request.get_json()
        
        # Validate input
        if not data or 'trip_data' not in data:
            return jsonify({'error': 'Invalid input. Expected trip_data field'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(data['trip_data'])
        
        # Add trip_id if not present
        if 'trip_id' not in df.columns:
            df['trip_id'] = 'current_trip'
        
        # Preprocess
        X_processed, trip_ids = preprocessor.transform(df)
        
        # Predict
        predictions = model.predict(X_processed.values, verbose=0)
        fuel_pred, risk_pred = predictions
        
        # Prepare response
        response = {
            'trip_id': str(trip_ids.iloc[0]),
            'predictions': {
                'fuel_efficiency': float(fuel_pred[0][0]),
                'risk_score': float(risk_pred[0][0]),
                'risk_level': get_risk_level(float(risk_pred[0][0]))
            },
            'insights': generate_insights(df, float(fuel_pred[0][0]), float(risk_pred[0][0])),
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Batch prediction for multiple trips
    """
    try:
        data = request.get_json()
        
        if not data or 'trips' not in data:
            return jsonify({'error': 'Invalid input. Expected trips array'}), 400
        
        results = []
        
        for trip_data in data['trips']:
            df = pd.DataFrame(trip_data['data'])
            
            if 'trip_id' not in df.columns:
                df['trip_id'] = trip_data.get('trip_id', f"trip_{len(results)}")
            
            # Preprocess and predict
            X_processed, trip_ids = preprocessor.transform(df)
            predictions = model.predict(X_processed.values, verbose=0)
            fuel_pred, risk_pred = predictions
            
            results.append({
                'trip_id': str(trip_ids.iloc[0]),
                'fuel_efficiency': float(fuel_pred[0][0]),
                'risk_score': float(risk_pred[0][0]),
                'risk_level': get_risk_level(float(risk_pred[0][0]))
            })
        
        return jsonify({
            'predictions': results,
            'total_trips': len(results),
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/analytics/summary', methods=['POST'])
def get_analytics_summary():
    """
    Get analytics summary for a set of trips
    """
    try:
        data = request.get_json()
        df = pd.DataFrame(data['trip_data'])
        
        # Convert timestamp to datetime if needed
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Calculate harsh events properly
        harsh_accel = 0
        harsh_brake = 0
        if 'speed' in df.columns and 'timestamp' in df.columns:
            df['time_diff'] = df['timestamp'].diff().dt.total_seconds()
            df['acceleration'] = df['speed'].diff() / df['time_diff']
            harsh_accel = int((df['acceleration'] > 2.5).sum())
            harsh_brake = int((df['acceleration'] < -2.5).sum())
        
        # Basic statistics
        summary = {
            'total_trips': df['trip_id'].nunique() if 'trip_id' in df.columns else 1,
            'total_distance': float(df['speed'].sum() / 60) if 'speed' in df.columns else 0,
            'total_duration': float((df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 60) if 'timestamp' in df.columns else 0,
            'avg_speed': float(df['speed'].mean()) if 'speed' in df.columns else 0,
            'max_speed': float(df['speed'].max()) if 'speed' in df.columns else 0,
            'harsh_events': {
                'harsh_acceleration': harsh_accel,
                'harsh_braking': harsh_brake
            }
        }
        
        return jsonify(summary), 200
        
    except Exception as e:
        logger.error(f"Analytics error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/anomaly_detection', methods=['POST'])
def detect_anomalies():
    """
    Detect anomalous driving patterns
    """
    try:
        data = request.get_json()
        df = pd.DataFrame(data['trip_data'])
        
        anomalies = []
        
        # Speed anomalies
        if 'speed' in df.columns:
            speed_mean = df['speed'].mean()
            speed_std = df['speed'].std()
            speed_threshold = speed_mean + 2 * speed_std
            
            speed_anomalies = df[df['speed'] > speed_threshold]
            if not speed_anomalies.empty:
                anomalies.append({
                    'type': 'excessive_speed',
                    'count': len(speed_anomalies),
                    'max_value': float(speed_anomalies['speed'].max()),
                    'severity': 'high' if speed_anomalies['speed'].max() > 120 else 'medium'
                })
        
        # RPM anomalies
        if 'rpm' in df.columns:
            high_rpm = df[df['rpm'] > 4000]
            if not high_rpm.empty:
                anomalies.append({
                    'type': 'high_rpm',
                    'count': len(high_rpm),
                    'max_value': float(high_rpm['rpm'].max()),
                    'severity': 'medium'
                })
        
        # Idle time anomalies
        if 'speed' in df.columns and 'engine_on' in df.columns:
            idle_periods = df[(df['speed'] < 5) & (df['engine_on'] == 1)]
            if len(idle_periods) > 50:  # More than 50 samples at idle
                anomalies.append({
                    'type': 'excessive_idle',
                    'count': len(idle_periods),
                    'severity': 'low'
                })
        
        return jsonify({
            'anomalies_detected': len(anomalies) > 0,
            'anomaly_count': len(anomalies),
            'anomalies': anomalies,
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        logger.error(f"Anomaly detection error: {str(e)}")
        return jsonify({'error': str(e)}), 500

def get_risk_level(risk_score):
    """Convert risk score to level"""
    if risk_score < 0.3:
        return 'Low'
    elif risk_score < 0.6:
        return 'Medium'
    else:
        return 'High'

def generate_insights(df, fuel_efficiency, risk_score):
    """Generate driving insights"""
    insights = []
    
    # Fuel efficiency insights
    if fuel_efficiency < 10:
        insights.append({
            'category': 'fuel',
            'message': 'Fuel efficiency is below average. Consider smoother acceleration and maintaining steady speeds.',
            'priority': 'high'
        })
    
    # Speed insights
    if 'speed' in df.columns:
        avg_speed = df['speed'].mean()
        if avg_speed > 90:
            insights.append({
                'category': 'safety',
                'message': 'Average speed is high. Reducing speed can improve safety and fuel efficiency.',
                'priority': 'high'
            })
    
    # Risk insights
    if risk_score > 0.6:
        insights.append({
            'category': 'risk',
            'message': 'High risk detected. Review harsh braking/acceleration events.',
            'priority': 'critical'
        })
    
    # Idle time insights
    if 'speed' in df.columns:
        idle_count = len(df[df['speed'] < 5])
        if idle_count > 30:
            insights.append({
                'category': 'efficiency',
                'message': 'Excessive idle time detected. Turn off engine during long stops.',
                'priority': 'medium'
            })
    
    return insights

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8081)