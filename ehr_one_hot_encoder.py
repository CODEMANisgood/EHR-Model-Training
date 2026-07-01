"""
EHR Data One-Hot Encoding for Machine Learning Training

This module provides utilities to encode Electronic Health Record (EHR) data
using one-hot encoding, preparing it for machine learning model training.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')


class EHROneHotEncoder:
    """
    Handles one-hot encoding of EHR data for machine learning training.
    
    This class manages categorical and numerical features, applies one-hot
    encoding to categorical variables, and prepares data for model training.
    """
    
    def __init__(self, sparse_output=False):
        """
        Initialize the EHR encoder.
        
        Args:
            sparse_output (bool): If True, return sparse matrix. Default: False
        """
        self.encoder = None
        self.categorical_features = []
        self.numerical_features = []
        self.feature_names = []
        self.sparse_output = sparse_output
        
    def fit(self, df, categorical_cols, numerical_cols):
        """
        Fit the one-hot encoder on the provided data.
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (list): List of categorical column names
            numerical_cols (list): List of numerical column names
            
        Returns:
            self: Returns the encoder object
        """
        self.categorical_features = categorical_cols
        self.numerical_features = numerical_cols
        
        # Initialize and fit OneHotEncoder
        self.encoder = OneHotEncoder(
            sparse_output=self.sparse_output,
            handle_unknown='ignore',
            drop='first'  # Drop first category to avoid multicollinearity
        )
        
        self.encoder.fit(df[categorical_cols])
        
        # Get feature names after encoding
        categorical_names = self.encoder.get_feature_names_out(categorical_cols)
        self.feature_names = list(categorical_names) + numerical_cols
        
        return self
    
    def transform(self, df):
        """
        Transform the data using the fitted encoder.
        
        Args:
            df (pd.DataFrame): Input dataframe to transform
            
        Returns:
            pd.DataFrame: Encoded dataframe
        """
        if self.encoder is None:
            raise ValueError("Encoder not fitted. Call fit() first.")
        
        # Encode categorical features
        encoded_categorical = self.encoder.transform(df[self.categorical_features])
        
        if self.sparse_output:
            encoded_categorical = encoded_categorical.toarray()
        
        categorical_df = pd.DataFrame(
            encoded_categorical,
            columns=self.encoder.get_feature_names_out(self.categorical_features),
            index=df.index
        )
        
        # Combine with numerical features
        numerical_df = df[self.numerical_features].reset_index(drop=True)
        result_df = pd.concat([categorical_df, numerical_df], axis=1)
        
        return result_df
    
    def fit_transform(self, df, categorical_cols, numerical_cols):
        """
        Fit and transform the data in one step.
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (list): List of categorical column names
            numerical_cols (list): List of numerical column names
            
        Returns:
            pd.DataFrame: Encoded dataframe
        """
        self.fit(df, categorical_cols, numerical_cols)
        return self.transform(df)


def create_sample_ehr_data(n_samples=1000):
    """
    Create sample EHR data for demonstration.
    
    Args:
        n_samples (int): Number of samples to generate
        
    Returns:
        pd.DataFrame: Sample EHR dataset
    """
    np.random.seed(42)
    
    data = {
        'patient_id': range(1, n_samples + 1),
        'age': np.random.randint(18, 90, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'diagnosis': np.random.choice(['Diabetes', 'Hypertension', 'Heart Disease', 'Normal'], n_samples),
        'medication': np.random.choice(['Metformin', 'Lisinopril', 'Aspirin', 'None'], n_samples),
        'lab_result': np.random.choice(['Normal', 'Abnormal', 'Critical'], n_samples),
        'bp_systolic': np.random.randint(90, 180, n_samples),
        'bp_diastolic': np.random.randint(60, 120, n_samples),
        'cholesterol': np.random.randint(100, 300, n_samples),
        'treatment_outcome': np.random.choice(['Improved', 'Stable', 'Declined'], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable (for demonstration)
    df['readmission'] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    
    return df


def prepare_ehr_data_for_ml(df, target_col, categorical_cols, numerical_cols, test_size=0.2):
    """
    Prepare EHR data for machine learning training.
    
    Args:
        df (pd.DataFrame): Input EHR dataframe
        target_col (str): Target column name
        categorical_cols (list): List of categorical columns
        numerical_cols (list): List of numerical columns
        test_size (float): Proportion of data for testing
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, encoder)
    """
    # Separate features and target
    X = df[categorical_cols + numerical_cols]
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Create and fit encoder on training data
    encoder = EHROneHotEncoder(sparse_output=False)
    X_train_encoded = encoder.fit_transform(X_train, categorical_cols, numerical_cols)
    
    # Transform test data
    X_test_encoded = encoder.transform(X_test)
    
    return X_train_encoded, X_test_encoded, y_train, y_test, encoder


def train_and_evaluate_model(X_train, X_test, y_train, y_test):
    """
    Train a Random Forest classifier and evaluate performance.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Testing features
        y_train (pd.Series): Training labels
        y_test (pd.Series): Testing labels
        
    Returns:
        dict: Model performance metrics
    """
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate
    accuracy = model.score(X_test, y_test)
    
    results = {
        'accuracy': accuracy,
        'classification_report': classification_report(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'feature_importances': pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
    }
    
    return results, model


def main():
    """
    Main execution function demonstrating EHR one-hot encoding and model training.
    """
    print("=" * 70)
    print("EHR Data One-Hot Encoding for Machine Learning")
    print("=" * 70)
    
    # Step 1: Create sample EHR data
    print("\n[1] Creating sample EHR data...")
    df = create_sample_ehr_data(n_samples=1000)
    print(f"    Dataset shape: {df.shape}")
    print("\n    Sample data:")
    print(df.head())
    print("\n    Data types:")
    print(df.dtypes)
    
    # Step 2: Define feature types
    print("\n[2] Defining feature types...")
    categorical_cols = ['gender', 'diagnosis', 'medication', 'lab_result', 'treatment_outcome']
    numerical_cols = ['age', 'bp_systolic', 'bp_diastolic', 'cholesterol']
    target_col = 'readmission'
    
    print(f"    Categorical features: {categorical_cols}")
    print(f"    Numerical features: {numerical_cols}")
    print(f"    Target variable: {target_col}")
    
    # Step 3: Prepare data with one-hot encoding
    print("\n[3] Preparing data with one-hot encoding...")
    X_train, X_test, y_train, y_test, encoder = prepare_ehr_data_for_ml(
        df, target_col, categorical_cols, numerical_cols, test_size=0.2
    )
    
    print(f"    Training set shape: {X_train.shape}")
    print(f"    Test set shape: {X_test.shape}")
    print(f"    Number of encoded features: {X_train.shape[1]}")
    
    print("\n    Encoded feature names (first 10):")
    for i, col in enumerate(X_train.columns[:10]):
        print(f"      {i+1}. {col}")
    print("      ...")
    
    # Step 4: Train and evaluate model
    print("\n[4] Training Random Forest classifier...")
    results, model = train_and_evaluate_model(X_train, X_test, y_train, y_test)
    
    print(f"    Model Accuracy: {results['accuracy']:.4f}")
    print("\n    Classification Report:")
    print(results['classification_report'])
    
    print("\n    Confusion Matrix:")
    print(results['confusion_matrix'])
    
    print("\n    Top 10 Most Important Features:")
    print(results['feature_importances'].head(10).to_string(index=False))
    
    # Step 5: Make predictions on new data
    print("\n[5] Making predictions on test data...")
    new_sample = X_test.iloc[0:3]
    predictions = model.predict(new_sample)
    probabilities = model.predict_proba(new_sample)
    
    print("    Predictions for first 3 test samples:")
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        print(f"      Sample {i+1}: Prediction={pred}, "
              f"Probability (No Readmission={prob[0]:.4f}, Readmission={prob[1]:.4f})")
    
    print("\n" + "=" * 70)
    print("One-hot encoding and model training completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
