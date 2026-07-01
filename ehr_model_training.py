"""
EHR Model Training Pipeline

Advanced machine learning pipeline for training and evaluating models
on Electronic Health Record (EHR) data with comprehensive validation
and hyperparameter optimization. Automatically detects categorical and
numerical columns.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, 
    StratifiedKFold, cross_validate
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    auc
)
import pickle
import warnings
warnings.filterwarnings('ignore')


class EHRModelTrainer:
    """
    Comprehensive EHR model training pipeline with multiple algorithms,
    cross-validation, hyperparameter tuning, and evaluation.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the EHR model trainer.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore', drop='first')
        self.feature_names = []
        self.training_history = {}
        
    def auto_detect_columns(self, df, exclude_cols=None):
        """
        Automatically detect categorical and numerical columns.
        
        Args:
            df (pd.DataFrame): Input dataframe
            exclude_cols (list): Column names to exclude from analysis
            
        Returns:
            tuple: (categorical_cols, numerical_cols)
        """
        if exclude_cols is None:
            exclude_cols = []
        
        categorical_cols = []
        numerical_cols = []
        
        for col in df.columns:
            if col in exclude_cols:
                continue
            
            # Check if column is numerical
            if df[col].dtype in ['int64', 'int32', 'float64', 'float32']:
                numerical_cols.append(col)
            else:
                # Treat as categorical (object, string, bool, etc.)
                categorical_cols.append(col)
        
        return categorical_cols, numerical_cols
        
    def prepare_data(self, X, y, categorical_cols, test_size=0.2, val_size=0.1):
        """
        Prepare and split data into train, validation, and test sets.
        
        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target variable
            categorical_cols (list): Categorical column names
            test_size (float): Proportion of test data
            val_size (float): Proportion of validation data from train
            
        Returns:
            dict: Contains X_train, X_val, X_test, y_train, y_val, y_test
        """
        print("\n[Data Preparation]")
        print(f"Total samples: {len(X)}")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=self.random_state, stratify=y_temp
        )
        
        print(f"Training set: {len(X_train)} samples ({100*len(X_train)/len(X):.1f}%)")
        print(f"Validation set: {len(X_val)} samples ({100*len(X_val)/len(X):.1f}%)")
        print(f"Test set: {len(X_test)} samples ({100*len(X_test)/len(X):.1f}%)")
        print(f"Class distribution in train: {y_train.value_counts().to_dict()}")
        
        # Encode categorical features
        numerical_cols = [col for col in X.columns if col not in categorical_cols]
        
        # Fit encoder on training data
        X_train_encoded = self.encoder.fit_transform(X_train[categorical_cols])
        categorical_names = self.encoder.get_feature_names_out(categorical_cols)
        
        # Transform validation and test data
        X_val_encoded = self.encoder.transform(X_val[categorical_cols])
        X_test_encoded = self.encoder.transform(X_test[categorical_cols])
        
        # Combine with numerical features
        X_train_combined = np.hstack([X_train_encoded, X_train[numerical_cols].values])
        X_val_combined = np.hstack([X_val_encoded, X_val[numerical_cols].values])
        X_test_combined = np.hstack([X_test_encoded, X_test[numerical_cols].values])
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_combined)
        X_val_scaled = self.scaler.transform(X_val_combined)
        X_test_scaled = self.scaler.transform(X_test_combined)
        
        # Update feature names
        self.feature_names = list(categorical_names) + numerical_cols
        
        return {
            'X_train': X_train_scaled, 'X_val': X_val_scaled, 'X_test': X_test_scaled,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'feature_names': self.feature_names
        }
    
    def train_logistic_regression(self, X_train, y_train, X_val, y_val):
        """Train Logistic Regression with hyperparameter tuning."""
        print("\n[Training Logistic Regression]")
        
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear']
        }
        
        gs = GridSearchCV(
            LogisticRegression(max_iter=1000, random_state=self.random_state),
            param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        gs.fit(X_train, y_train)
        
        print(f"Best parameters: {gs.best_params_}")
        print(f"CV AUC score: {gs.best_score_:.4f}")
        
        return gs.best_estimator_
    
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest with hyperparameter tuning."""
        print("\n[Training Random Forest]")
        
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        gs = GridSearchCV(
            RandomForestClassifier(random_state=self.random_state, n_jobs=-1),
            param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        gs.fit(X_train, y_train)
        
        print(f"Best parameters: {gs.best_params_}")
        print(f"CV AUC score: {gs.best_score_:.4f}")
        
        return gs.best_estimator_
    
    def train_gradient_boosting(self, X_train, y_train, X_val, y_val):
        """Train Gradient Boosting with hyperparameter tuning."""
        print("\n[Training Gradient Boosting]")
        
        param_grid = {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.001, 0.01, 0.1],
            'max_depth': [3, 5, 7],
            'min_samples_split': [2, 5, 10]
        }
        
        gs = GridSearchCV(
            GradientBoostingClassifier(random_state=self.random_state),
            param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        gs.fit(X_train, y_train)
        
        print(f"Best parameters: {gs.best_params_}")
        print(f"CV AUC score: {gs.best_score_:.4f}")
        
        return gs.best_estimator_
    
    def train_adaboost(self, X_train, y_train, X_val, y_val):
        """Train AdaBoost with hyperparameter tuning."""
        print("\n[Training AdaBoost]")
        
        param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.5, 1.0, 1.5]
        }
        
        gs = GridSearchCV(
            AdaBoostClassifier(random_state=self.random_state),
            param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        gs.fit(X_train, y_train)
        
        print(f"Best parameters: {gs.best_params_}")
        print(f"CV AUC score: {gs.best_score_:.4f}")
        
        return gs.best_estimator_
    
    def train_svm(self, X_train, y_train, X_val, y_val):
        """Train Support Vector Machine with hyperparameter tuning."""
        print("\n[Training Support Vector Machine]")
        
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto']
        }
        
        gs = GridSearchCV(
            SVC(probability=True, random_state=self.random_state),
            param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        gs.fit(X_train, y_train)
        
        print(f"Best parameters: {gs.best_params_}")
        print(f"CV AUC score: {gs.best_score_:.4f}")
        
        return gs.best_estimator_
    
    def train_all_models(self, X_train, y_train, X_val, y_val):
        """Train all models and store results."""
        print("\n" + "="*70)
        print("TRAINING ALL MODELS")
        print("="*70)
        
        models_config = [
            ('Logistic Regression', self.train_logistic_regression),
            ('Random Forest', self.train_random_forest),
            ('Gradient Boosting', self.train_gradient_boosting),
            ('AdaBoost', self.train_adaboost),
            ('SVM', self.train_svm)
        ]
        
        for model_name, train_func in models_config:
            try:
                model = train_func(X_train, y_train, X_val, y_val)
                self.models[model_name] = model
            except Exception as e:
                print(f"Error training {model_name}: {str(e)}")
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model on test data."""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def evaluate_all_models(self, X_test, y_test):
        """Evaluate all trained models."""
        print("\n" + "="*70)
        print("MODEL EVALUATION ON TEST SET")
        print("="*70)
        
        results = {}
        for model_name, model in self.models.items():
            print(f"\n{model_name}:")
            metrics, y_pred, y_pred_proba = self.evaluate_model(model, X_test, y_test, model_name)
            results[model_name] = {
                'metrics': metrics,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")
            
            print(f"\n  Confusion Matrix:")
            cm = confusion_matrix(y_test, y_pred)
            print(f"  {cm}")
        
        # Find best model
        best_model_name = max(results.keys(), 
                             key=lambda x: results[x]['metrics']['ROC-AUC'])
        self.best_model = (best_model_name, self.models[best_model_name])
        
        print(f"\n{'='*70}")
        print(f"Best Model: {best_model_name} (ROC-AUC: {results[best_model_name]['metrics']['ROC-AUC']:.4f})")
        print(f"{'='*70}")
        
        return results
    
    def cross_validate_model(self, model, X_train, y_train, model_name, cv=5):
        """Perform k-fold cross-validation."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }
        
        cv_results = cross_validate(model, X_train, y_train, cv=skf, 
                                   scoring=scoring, return_train_score=True)
        
        print(f"\n{model_name} - {cv}-Fold Cross-Validation Results:")
        for metric in scoring.keys():
            train_mean = cv_results[f'train_{metric}'].mean()
            test_mean = cv_results[f'test_{metric}'].mean()
            test_std = cv_results[f'test_{metric}'].std()
            print(f"  {metric.capitalize()}: {test_mean:.4f} (+/- {test_std:.4f}) [Train: {train_mean:.4f}]")
        
        return cv_results
    
    def get_feature_importance(self, model, model_name, top_n=10):
        """Extract and display feature importance."""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]
            
            print(f"\n{model_name} - Top {top_n} Most Important Features:")
            for i, idx in enumerate(indices):
                print(f"  {i+1}. {self.feature_names[idx]}: {importances[idx]:.4f}")
            
            return importances
        else:
            print(f"\n{model_name} does not support feature importance.")
            return None
    
    def save_model(self, filepath):
        """Save the best trained model."""
        if self.best_model:
            with open(filepath, 'wb') as f:
                pickle.dump(self.best_model[1], f)
            print(f"\nBest model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a saved model."""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        return model


def create_sample_ehr_data(n_samples=2000):
    """Create sample EHR data for demonstration."""
    np.random.seed(42)
    
    data = {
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
    
    # Create target variable with some correlation to features
    readmission_prob = 0.3 + 0.1 * (df['age'] > 60) + 0.1 * (df['diagnosis'] != 'Normal')
    df['readmission'] = (np.random.rand(n_samples) < readmission_prob).astype(int)
    
    return df


def main(dataset_path=None, target_column='readmission', exclude_cols=None):
    """
    Main execution function.
    
    Args:
        dataset_path (str): Path to CSV file. If None, uses sample data.
        target_column (str): Name of target column
        exclude_cols (list): Column names to exclude from features
    """
    print("\n" + "="*70)
    print("EHR MODEL TRAINING PIPELINE")
    print("="*70)
    
    if exclude_cols is None:
        exclude_cols = []
    
    # Step 1: Load data
    print("\n[Step 1] Loading EHR Data...")
    if dataset_path:
        try:
            df = pd.read_csv(dataset_path)
            print(f"Loaded dataset from: {dataset_path}")
        except FileNotFoundError:
            print(f"File not found: {dataset_path}")
            print("Using sample data instead...")
            df = create_sample_ehr_data(n_samples=2000)
    else:
        print("Using sample EHR data...")
        df = create_sample_ehr_data(n_samples=2000)
    
    print(f"Dataset shape: {df.shape}")
    print(f"\nColumn names and types:")
    print(df.dtypes)
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Step 2: Prepare data
    print("\n[Step 2] Preparing Data...")
    
    # Add target column to exclude list
    exclude_list = exclude_cols + [target_column]
    
    trainer = EHRModelTrainer(random_state=42)
    
    # Auto-detect categorical and numerical columns
    categorical_cols, numerical_cols = trainer.auto_detect_columns(df, exclude_list)
    
    print(f"\nAuto-detected categorical columns: {categorical_cols}")
    print(f"Auto-detected numerical columns: {numerical_cols}")
    
    X = df[categorical_cols + numerical_cols]
    y = df[target_column]
    
    # Check if target is binary
    if len(y.unique()) != 2:
        print(f"\nWarning: Target column has {len(y.unique())} classes. This is a multi-class problem.")
        print("Converting to binary (using first two classes)...")
        # Keep only the first two classes
        mask = y.isin(y.unique()[:2])
        X = X[mask]
        y = y[mask]
        y = (y == y.unique()[1]).astype(int)
    
    data_splits = trainer.prepare_data(X, y, categorical_cols)
    
    # Step 3: Train models
    trainer.train_all_models(
        data_splits['X_train'], data_splits['y_train'],
        data_splits['X_val'], data_splits['y_val']
    )
    
    # Step 4: Evaluate models
    results = trainer.evaluate_all_models(data_splits['X_test'], data_splits['y_test'])
    
    # Step 5: Cross-validation
    print("\n" + "="*70)
    print("CROSS-VALIDATION ANALYSIS")
    print("="*70)
    for model_name, model in trainer.models.items():
        trainer.cross_validate_model(model, data_splits['X_train'], 
                                    data_splits['y_train'], model_name, cv=5)
    
    # Step 6: Feature importance
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    best_model_name, best_model = trainer.best_model
    trainer.get_feature_importance(best_model, best_model_name, top_n=10)
    
    # Step 7: Save best model
    trainer.save_model('best_ehr_model.pkl')
    
    print("\n" + "="*70)
    print("EHR MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)


if __name__ == "__main__":
    # Example usage:
    # For sample data:
    # python ehr_model_training.py
    
    # For your own dataset:
    # main(dataset_path='your_dataset.csv', target_column='readmission')
    
    # Or uncomment the line below and specify your file:
    main(dataset_path='your_dataset.csv', target_column='readmission')
