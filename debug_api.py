"""
Debug script to test API and see detailed errors
"""
import requests
import json
from datetime import datetime, timedelta

BASE_URL = "http://localhost:8081"

def generate_simple_trip():
    """Generate a simple test trip"""
    data = []
    start_time = datetime.now()
    
    for i in range(10):  # Just 10 data points
        data.append({
            'trip_id': 'debug_trip',
            'timestamp': (start_time + timedelta(seconds=i*30)).isoformat(),
            'speed': 60.0 + i,
            'rpm': 2500.0,
            'engine_on': 1
        })
    
    return data

def test_health():
    """Test health endpoint"""
    print("=" * 60)
    print("Testing Health Endpoint")
    print("=" * 60)
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_prediction():
    """Test prediction endpoint with detailed error logging"""
    print("\n" + "=" * 60)
    print("Testing Prediction Endpoint")
    print("=" * 60)
    
    trip_data = generate_simple_trip()
    
    print("\nSending data:")
    print(f"  Number of records: {len(trip_data)}")
    print(f"  First record: {trip_data[0]}")
    print(f"  Last record: {trip_data[-1]}")
    
    payload = {'trip_data': trip_data}
    
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=payload,
            headers={'Content-Type': 'application/json'}
        )
        
        print(f"\nStatus Code: {response.status_code}")
        
        if response.status_code == 200:
            print("✅ Success!")
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
            return True
        else:
            print(f"❌ Failed!")
            print(f"Response: {response.text}")
            
            # Try to parse error message
            try:
                error = response.json()
                print(f"Error details: {json.dumps(error, indent=2)}")
            except:
                pass
            
            return False
            
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_models():
    """Check if model files exist"""
    print("\n" + "=" * 60)
    print("Checking Model Files")
    print("=" * 60)
    
    import os
    
    files_to_check = [
        'models/driving_model.h5',
        'models/preprocessor.pkl'
    ]
    
    all_exist = True
    for filepath in files_to_check:
        exists = os.path.exists(filepath)
        status = "✅" if exists else "❌"
        print(f"{status} {filepath}")
        
        if exists:
            size = os.path.getsize(filepath)
            print(f"   Size: {size:,} bytes")
        
        all_exist = all_exist and exists
    
    return all_exist

def test_preprocessing_directly():
    """Test if preprocessing works directly"""
    print("\n" + "=" * 60)
    print("Testing Preprocessing Directly")
    print("=" * 60)
    
    try:
        import pandas as pd
        from data_preprocessing import DrivingDataPreprocessor
        
        # Generate test data
        trip_data = generate_simple_trip()
        df = pd.DataFrame(trip_data)
        
        print(f"Input DataFrame shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Load preprocessor
        preprocessor = DrivingDataPreprocessor.load('models/preprocessor.pkl')
        print("✅ Preprocessor loaded")
        
        # Transform
        X_processed, trip_ids = preprocessor.transform(df)
        print(f"✅ Preprocessing successful")
        print(f"   Output shape: {X_processed.shape}")
        print(f"   Trip IDs: {trip_ids.unique()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_prediction():
    """Test if model can make predictions directly"""
    print("\n" + "=" * 60)
    print("Testing Model Prediction Directly")
    print("=" * 60)
    
    try:
        import numpy as np
        from tensorflow import keras
        
        # Load model
        model = keras.models.load_model('models/driving_model.h5')
        print("✅ Model loaded")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shapes: {[out.shape for out in model.outputs]}")
        
        # Create dummy input
        input_shape = model.input_shape[1]
        test_input = np.random.rand(1, input_shape)
        
        # Predict
        predictions = model.predict(test_input, verbose=0)
        print("✅ Model prediction successful")
        print(f"   Fuel efficiency: {predictions[0][0][0]:.2f}")
        print(f"   Risk score: {predictions[1][0][0]:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all debug tests"""
    print("\n" + "=" * 60)
    print("🔍 SmartDrive API Debug Tool")
    print("=" * 60)
    
    results = {}
    
    # Check model files
    results['models_exist'] = check_models()
    
    if not results['models_exist']:
        print("\n⚠️  Model files missing! Run: python train_model.py")
        return
    
    # Test preprocessing
    results['preprocessing'] = test_preprocessing_directly()
    
    # Test model
    results['model'] = test_model_prediction()
    
    # Test API health
    results['health'] = test_health()
    
    if not results['health']:
        print("\n⚠️  API is not running! Start it with: python flask_api.py")
        return
    
    # Test API prediction
    results['prediction'] = test_prediction()
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}  {test_name}")
    
    if all(results.values()):
        print("\n🎉 All checks passed!")
    else:
        print("\n⚠️  Some checks failed. See details above.")

if __name__ == "__main__":
    main()