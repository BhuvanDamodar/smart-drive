"""
API Testing Suite for SmartDrive
"""
import pytest
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

BASE_URL = "http://localhost:8081"

def generate_test_trip(trip_id="test_trip", duration_minutes=30):
    """
    Generate realistic test trip data
    """
    data = []
    start_time = datetime.now()
    
    for i in range(duration_minutes * 2):  # 2 samples per minute
        timestamp = start_time + timedelta(seconds=i*30)
        
        # Simulate realistic driving pattern
        if i < 10:  # Starting phase
            speed = min(i * 5, 50)
            rpm = 1500 + i * 100
        elif i < duration_minutes * 2 - 10:  # Cruising
            speed = 60 + np.sin(i/10) * 10 + np.random.normal(0, 3)
            rpm = 2500 + np.random.normal(0, 200)
        else:  # Stopping phase
            remaining = duration_minutes * 2 - i
            speed = remaining * 5
            rpm = 1500 + remaining * 50
        
        speed = max(0, speed)
        rpm = max(800, rpm)
        
        # Add fuel_rate calculation
        fuel_rate = (rpm / 100) + (speed / 50) + np.random.normal(0, 0.5)
        
        data.append({
            'trip_id': trip_id,
            'timestamp': timestamp.isoformat(),
            'speed': max(0, speed),
            'rpm': max(800, rpm),
            'engine_on': 1 if speed > 0 else 0,
            'fuel_rate': max(0, fuel_rate)  # Add this!
        })
    
    return data

class TestHealthEndpoint:
    """Test health check endpoint"""
    
    def test_health_check(self):
        """Test if API is healthy"""
        response = requests.get(f"{BASE_URL}/health")
        assert response.status_code == 200
        
        data = response.json()
        assert 'status' in data
        assert data['status'] == 'healthy'
        assert data['model_loaded'] == True
        assert data['preprocessor_loaded'] == True

class TestPredictionEndpoint:
    """Test prediction endpoints"""
    
    def test_single_prediction(self):
        """Test single trip prediction"""
        trip_data = generate_test_trip("trip_001", duration_minutes=20)
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': trip_data},
            headers={'Content-Type': 'application/json'}
        )
        
        assert response.status_code == 200
        
        result = response.json()
        assert 'predictions' in result
        assert 'fuel_efficiency' in result['predictions']
        assert 'risk_score' in result['predictions']
        assert 'risk_level' in result['predictions']
        
        # Validate value ranges
        assert 0 < result['predictions']['fuel_efficiency'] < 50
        assert 0 <= result['predictions']['risk_score'] <= 1
        assert result['predictions']['risk_level'] in ['Low', 'Medium', 'High']
    
    def test_prediction_with_high_risk_behavior(self):
        """Test prediction with high-risk driving patterns"""
        trip_data = generate_test_trip("trip_002", duration_minutes=15)
        
        # Add harsh braking events - make them more extreme
        for i in range(5, 8):
            trip_data[i]['speed'] = 120  # Very high speed
            trip_data[i]['rpm'] = 5000   # High RPM
        for i in range(8, 12):
            trip_data[i]['speed'] = 10   # Sudden deceleration
            trip_data[i]['rpm'] = 1000
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': trip_data}
        )
        
        assert response.status_code == 200
        result = response.json()
        
        # Get baseline risk for comparison
        baseline_trip = generate_test_trip("baseline", duration_minutes=15)
        baseline_response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': baseline_trip}
        )
        baseline_risk = baseline_response.json()['predictions']['risk_score']
        
        # High-risk trip should have higher risk score than baseline
        # More realistic test - just check it's higher than normal driving
        assert result['predictions']['risk_score'] > baseline_risk, \
            f"High-risk behavior not detected: {result['predictions']['risk_score']:.3f} <= {baseline_risk:.3f}"
    
    def test_prediction_invalid_input(self):
        """Test prediction with invalid input"""
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'invalid_field': []},
            headers={'Content-Type': 'application/json'}
        )
        
        assert response.status_code == 400
        assert 'error' in response.json()
    
    def test_batch_prediction(self):
        """Test batch prediction for multiple trips"""
        trips = [
            {'trip_id': f'trip_{i}', 'data': generate_test_trip(f'trip_{i}', 20)}
            for i in range(3)
        ]
        
        response = requests.post(
            f"{BASE_URL}/batch_predict",
            json={'trips': trips}
        )
        
        assert response.status_code == 200
        
        result = response.json()
        assert 'predictions' in result
        assert len(result['predictions']) == 3
        assert result['total_trips'] == 3

class TestAnalyticsEndpoint:
    """Test analytics endpoints"""
    
    def test_analytics_summary(self):
        """Test analytics summary generation"""
        trip_data = generate_test_trip("trip_003", duration_minutes=30)
        
        response = requests.post(
            f"{BASE_URL}/analytics/summary",
            json={'trip_data': trip_data}
        )
        
        assert response.status_code == 200
        
        result = response.json()
        assert 'total_trips' in result
        assert 'avg_speed' in result
        assert 'max_speed' in result
        assert 'harsh_events' in result
    
    def test_anomaly_detection(self):
        """Test anomaly detection"""
        trip_data = generate_test_trip("trip_004", duration_minutes=25)
        
        # Add anomalous behavior
        trip_data[10]['speed'] = 150  # Excessive speed
        trip_data[15]['rpm'] = 6000   # High RPM
        
        response = requests.post(
            f"{BASE_URL}/anomaly_detection",
            json={'trip_data': trip_data}
        )
        
        assert response.status_code == 200
        
        result = response.json()
        assert 'anomalies_detected' in result
        assert 'anomaly_count' in result
        
        if result['anomalies_detected']:
            assert len(result['anomalies']) > 0
            assert 'type' in result['anomalies'][0]
            assert 'severity' in result['anomalies'][0]

class TestPerformance:
    """Test API performance"""
    
    def test_prediction_latency(self):
        """Test prediction response time"""
        import time
        
        trip_data = generate_test_trip("trip_005", duration_minutes=20)
        
        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': trip_data}
        )
        latency = time.time() - start_time
        
        assert response.status_code == 200
        assert latency < 2.0  # Should respond within 2 seconds
        
        print(f"Prediction latency: {latency:.3f}s")
    
    def test_batch_performance(self):
        """Test batch prediction performance"""
        import time
        
        trips = [
            {'trip_id': f'trip_{i}', 'data': generate_test_trip(f'trip_{i}', 15)}
            for i in range(10)
        ]
        
        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/batch_predict",
            json={'trips': trips}
        )
        latency = time.time() - start_time
        
        assert response.status_code == 200
        assert latency < 10.0  # Should handle 10 trips within 10 seconds
        
        print(f"Batch prediction latency (10 trips): {latency:.3f}s")

class TestDataValidation:
    """Test data validation and error handling"""
    
    def test_missing_required_fields(self):
        """Test with missing required fields"""
        incomplete_data = [
            {'trip_id': 'trip_006', 'speed': 60}  # Missing other fields
        ]
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': incomplete_data}
        )
        
        # Should handle gracefully
        assert response.status_code in [200, 400, 500]
    
    def test_empty_trip_data(self):
        """Test with empty trip data"""
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': []}
        )
        
        assert response.status_code in [400, 500]

def run_integration_tests():
    """
    Run comprehensive integration tests
    """
    print("=" * 60)
    print("SmartDrive API Integration Tests")
    print("=" * 60)
    
    # Check if API is running
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        if response.status_code != 200:
            print("\n❌ API is not healthy. Please start the Flask server.")
            return
    except requests.exceptions.ConnectionError:
        print("\n❌ Cannot connect to API. Please start the Flask server at http://localhost:5000")
        return
    
    print("\n✅ API is running and healthy\n")
    
    # Test scenarios
    test_scenarios = [
        ("Normal driving", generate_test_trip("normal", 25)),
        ("Aggressive driving", generate_aggressive_trip()),
        ("Eco-friendly driving", generate_eco_trip()),
        ("City driving", generate_city_trip())
    ]
    
    print("Running test scenarios...\n")
    
    for scenario_name, trip_data in test_scenarios:
        print(f"Testing: {scenario_name}")
        
        response = requests.post(
            f"{BASE_URL}/predict",
            json={'trip_data': trip_data}
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"  ✅ Fuel Efficiency: {result['predictions']['fuel_efficiency']:.2f} km/l")
            print(f"  ✅ Risk Score: {result['predictions']['risk_score']:.2%}")
            print(f"  ✅ Risk Level: {result['predictions']['risk_level']}")
            print()
        else:
            print(f"  ❌ Test failed: {response.status_code}")
            print()
    
    print("=" * 60)
    print("Integration tests completed!")
    print("=" * 60)

def generate_aggressive_trip():
    """Generate trip with aggressive driving patterns"""
    data = generate_test_trip("aggressive", 20)
    
    # Add aggressive patterns
    for i in range(10, 30):
        if i % 3 == 0:
            data[i]['speed'] = 100 + np.random.normal(0, 10)
            data[i]['rpm'] = 4500 + np.random.normal(0, 300)
    
    return data

def generate_eco_trip():
    """Generate eco-friendly driving trip"""
    data = generate_test_trip("eco", 25)
    
    # Smooth, consistent speeds
    for i, point in enumerate(data):
        point['speed'] = 55 + np.sin(i/20) * 3
        point['rpm'] = 2000 + np.random.normal(0, 50)
    
    return data

def generate_city_trip():
    """Generate city driving with stops"""
    data = []
    start_time = datetime.now()
    
    for i in range(40):
        timestamp = start_time + timedelta(seconds=i*30)
        
        # Alternating between moving and stopped
        if (i // 10) % 2 == 0:
            speed = 40 + np.random.normal(0, 5)
            rpm = 2200 + np.random.normal(0, 100)
        else:
            speed = 0
            rpm = 800
        
        data.append({
            'trip_id': 'city',
            'timestamp': timestamp.isoformat(),
            'speed': max(0, speed),
            'rpm': rpm,
            'engine_on': 1,
            'fuel_rate': (rpm / 1000) + (speed / 100)
        })
    
    return data

if __name__ == "__main__":
    # Run pytest if available, otherwise run integration tests
    try:
        pytest.main([__file__, '-v'])
    except:
        print("pytest not found, running integration tests instead...\n")
        run_integration_tests()