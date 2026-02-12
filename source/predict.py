# Lung Disease Prediction Model
# Load trained model and make predictions on new data

import pickle
import os
import pandas as pd
import numpy as np

# Paths
MODEL_PATH = '../models/best_model.pkl'
PREPROCESSOR_PATH = '../models/preprocessor.pkl'


def load_model():
    """Load the trained model and preprocessor."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run main.py first to train the model.")
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(PREPROCESSOR_PATH, 'rb') as f:
        preprocessor = pickle.load(f)
    
    print("✓ Model and preprocessor loaded successfully!")
    return model, preprocessor


def predict_lung_disease(new_data_df, model=None, preprocessor=None):
    """
    Predict lung disease for new samples.
    
    Parameters:
        new_data_df: DataFrame with same features as training data (without patient_id, disease_type, severity)
        model: Trained model (loads from disk if None)
        preprocessor: Data preprocessor (loads from disk if None)
    
    Returns:
        predictions: array of predicted disease types
        probabilities: DataFrame with prediction probabilities per class
    """
    if model is None or preprocessor is None:
        model, preprocessor = load_model()
    
    # Preprocess new data
    new_data_preprocessed = preprocessor.transform(new_data_df)
    
    # Make predictions
    predictions = model.predict(new_data_preprocessed)
    proba = model.predict_proba(new_data_preprocessed)
    
    # Get class labels
    classes = model.classes_
    probabilities = pd.DataFrame(proba, columns=classes)
    
    return predictions, probabilities


def predict_with_details(new_data_df, model=None, preprocessor=None):
    """
    Make predictions and return detailed results with confidence.
    
    Returns:
        DataFrame with columns: Prediction, Confidence, Probabilities
    """
    predictions, probabilities = predict_lung_disease(new_data_df, model, preprocessor)
    
    # Get confidence (max probability)
    confidence = probabilities.max(axis=1).values * 100
    
    results = pd.DataFrame({
        'Prediction': predictions,
        'Confidence_%': confidence
    })
    
    # Add probability columns
    for col in probabilities.columns:
        results[f'Prob_{col}'] = probabilities[col].values
    
    return results


if __name__ == "__main__":
    # Example usage
    print("="*60)
    print("Lung Disease Prediction Model")
    print("="*60)
    
    # Load model
    model, preprocessor = load_model()
    
    # Load test data for demonstration
    data_path = '../data/raw/lung_disease_v1.csv'
    if os.path.exists(data_path):
        data = pd.read_csv(data_path)
        
        # Prepare test sample (drop non-feature columns)
        X_sample = data.drop(['patient_id', 'disease_type', 'severity'], axis=1).sample(n=5, random_state=42)
        y_sample = data.loc[X_sample.index, 'disease_type']
        
        # Make predictions
        predictions, proba = predict_lung_disease(X_sample, model, preprocessor)
        
        print("\n--- Sample Predictions on 5 Random Samples ---")
        print(f"{'Index':<8} {'Actual':<15} {'Predicted':<15} {'Confidence':<12}")
        print("-" * 50)
        
        for i, (actual, pred, prob) in enumerate(zip(y_sample, predictions, proba.values)):
            confidence = np.max(prob) * 100
            print(f"{i:<8} {actual:<15} {pred:<15} {confidence:.1f}%")
        
        # Detailed results
        print("\n--- Predictions with Confidence and Probabilities ---")
        results = predict_with_details(X_sample, model, preprocessor)
        print(results.to_string(index=False))
        
        print("\n✓ Predictions complete!")
    else:
        print(f"Data file not found at {data_path}")
    
    print("\n--- Usage Instructions ---")
    print("1. Import in your code: from predict import predict_lung_disease")
    print("2. Load model: model, preprocessor = load_model()")
    print("3. Predict: predictions, probabilities = predict_lung_disease(new_data)")
    print("4. Or use predict_with_details() for detailed results with confidence scores")
