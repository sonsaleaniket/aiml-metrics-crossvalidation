import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, cross_val_score, KFold, 
                                   StratifiedKFold, GridSearchCV, RandomizedSearchCV,
                                   cross_validate, validation_curve)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           r2_score, mean_squared_error, mean_absolute_error,
                           roc_auc_score, roc_curve, confusion_matrix, classification_report,
                           precision_recall_curve, average_precision_score)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Sample dataset: Study hours, previous exam scores, and pass/fail labels
data = {
    'StudyHours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'PrevExamScore': [30, 40, 45, 50, 60, 65, 70, 75, 80, 85],
    'Pass': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]  # 0 = Fail, 1 = Pass
}

df = pd.DataFrame(data)

# Features and target variable
X = df[['StudyHours', 'PrevExamScore']]
y = df['Pass']

# Split the data into training and testing sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f'Accuracy: {accuracy}')
print(f'Precision: {precision}')
print(f'Recall: {recall}')
print(f'F1-Score: {f1}')

# Perform 5-fold cross-validation and calculate accuracy for each fold
cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

# Display the accuracy for each fold and the mean accuracy
print(f'Cross-validation accuracies: {cv_scores}')
print(f'Mean cross-validation accuracy: {np.mean(cv_scores)}')

# Define multiple scoring metrics
scoring = ['accuracy', 'precision', 'recall', 'f1']

# Perform cross-validation
cv_results = cross_validate(model, X, y, cv=5, scoring=scoring)

# Print results for each metric
print(f"Cross-validation Accuracy: {np.mean(cv_results['test_accuracy'])}")
print(f"Cross-validation Precision: {np.mean(cv_results['test_precision'])}")
print(f"Cross-validation Recall: {np.mean(cv_results['test_recall'])}")
print(f"Cross-validation F1-Score: {np.mean(cv_results['test_f1'])}")

# Sample dataset for regression
X_reg = df[['StudyHours']]
y_reg = df['PrevExamScore']

# Initialize a linear regression model
reg_model = LinearRegression()

# Perform 5-fold cross-validation using R-squared as the metric
cv_scores_r2 = cross_val_score(reg_model, X_reg, y_reg, cv=5, scoring='r2')

print(f'Cross-validation R-squared scores: {cv_scores_r2}')
print(f'Mean R-squared score: {np.mean(cv_scores_r2)}')

print("\n" + "="*80)
print("ADVANCED METRICS AND HYPERPARAMETER TUNING")
print("="*80)

# =============================================================================
# ADVANCED METRICS FOR CLASSIFICATION
# =============================================================================

def advanced_classification_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate comprehensive classification metrics"""
    print("\n--- ADVANCED CLASSIFICATION METRICS ---")
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (weighted): {precision:.4f}")
    print(f"Recall (weighted): {recall:.4f}")
    print(f"F1-Score (weighted): {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    # ROC-AUC Score (if probabilities available)
    if y_pred_proba is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_pred_proba)
            print(f"ROC-AUC Score: {roc_auc:.4f}")
        except:
            print("ROC-AUC Score: Not available (binary classification issue)")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }

# =============================================================================
# HYPERPARAMETER TUNING
# =============================================================================

def hyperparameter_tuning_classification(X, y):
    """Perform hyperparameter tuning for classification models"""
    print("\n--- HYPERPARAMETER TUNING FOR CLASSIFICATION ---")
    
    # Define models and their parameter grids
    models = {
        'Logistic Regression': {
            'model': LogisticRegression(random_state=42),
            'params': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            }
        },
        'Decision Tree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [None, 5, 10, 15, 20],
                'min_samples_split': [2, 5, 10, 15],
                'min_samples_leaf': [1, 2, 4, 8]
            }
        },
        'K-Nearest Neighbors': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan', 'minkowski']
            }
        }
    }
    
    best_models = {}
    
    for name, config in models.items():
        print(f"\nTuning {name}...")
        
        # Use GridSearchCV for smaller parameter spaces, RandomizedSearchCV for larger ones
        if len(config['params']) <= 3:
            search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=5, 
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=0
            )
        else:
            search = RandomizedSearchCV(
                config['model'], 
                config['params'], 
                n_iter=20,
                cv=5, 
                scoring='f1_weighted',
                n_jobs=-1,
                random_state=42,
                verbose=0
            )
        
        search.fit(X, y)
        best_models[name] = search.best_estimator_
        
        print(f"Best parameters: {search.best_params_}")
        print(f"Best cross-validation score: {search.best_score_:.4f}")
    
    return best_models

def hyperparameter_tuning_regression(X, y):
    """Perform hyperparameter tuning for regression models"""
    print("\n--- HYPERPARAMETER TUNING FOR REGRESSION ---")
    
    # Define regression models and their parameter grids
    models = {
        'Random Forest Regressor': {
            'model': RandomForestRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'SVR': {
            'model': SVR(),
            'params': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            }
        },
        'Decision Tree Regressor': {
            'model': DecisionTreeRegressor(random_state=42),
            'params': {
                'max_depth': [None, 5, 10, 15, 20],
                'min_samples_split': [2, 5, 10, 15],
                'min_samples_leaf': [1, 2, 4, 8]
            }
        },
        'K-Nearest Neighbors Regressor': {
            'model': KNeighborsRegressor(),
            'params': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan', 'minkowski']
            }
        }
    }
    
    best_models = {}
    
    for name, config in models.items():
        print(f"\nTuning {name}...")
        
        search = RandomizedSearchCV(
            config['model'], 
            config['params'], 
            n_iter=15,
            cv=5, 
            scoring='r2',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        search.fit(X, y)
        best_models[name] = search.best_estimator_
        
        print(f"Best parameters: {search.best_params_}")
        print(f"Best cross-validation R² score: {search.best_score_:.4f}")
    
    return best_models

# =============================================================================
# ADVANCED CROSS-VALIDATION
# =============================================================================

def advanced_cross_validation(X, y, models, task_type='classification'):
    """Perform advanced cross-validation with multiple metrics"""
    print(f"\n--- ADVANCED CROSS-VALIDATION ({task_type.upper()}) ---")
    
    if task_type == 'classification':
        scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'roc_auc']
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    else:
        scoring = ['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error']
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    results = {}
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        
        # Cross-validation with multiple metrics
        cv_results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=True)
        
        results[name] = {}
        
        for metric in scoring:
            test_key = f'test_{metric}'
            train_key = f'train_{metric}'
            
            if test_key in cv_results:
                test_scores = cv_results[test_key]
                train_scores = cv_results.get(train_key, [])
                
                results[name][metric] = {
                    'test_mean': np.mean(test_scores),
                    'test_std': np.std(test_scores),
                    'train_mean': np.mean(train_scores) if len(train_scores) > 0 else None,
                    'train_std': np.std(train_scores) if len(train_scores) > 0 else None
                }
                
                print(f"  {metric}: {np.mean(test_scores):.4f} (+/- {np.std(test_scores)*2:.4f})")
    
    return results

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_model_comparison(results, task_type='classification'):
    """Plot comparison of different models"""
    models = list(results.keys())
    metrics = list(results[models[0]].keys())
    
    # Calculate grid dimensions dynamically
    n_metrics = len(metrics)
    n_cols = min(3, n_metrics)  # Max 3 columns
    n_rows = (n_metrics + n_cols - 1) // n_cols  # Ceiling division
    
    plt.figure(figsize=(5 * n_cols, 4 * n_rows))
    
    x = np.arange(len(models))
    width = 0.35
    
    for i, metric in enumerate(metrics):
        plt.subplot(n_rows, n_cols, i+1)
        test_means = [results[model][metric]['test_mean'] for model in models]
        test_stds = [results[model][metric]['test_std'] for model in models]
        
        plt.bar(x, test_means, width, yerr=test_stds, capsize=5, alpha=0.7)
        plt.xlabel('Models')
        plt.ylabel(metric.replace('_', ' ').title())
        plt.title(f'{metric.replace("_", " ").title()} Comparison')
        plt.xticks(x, models, rotation=45)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_validation_curves(X, y, model, param_name, param_range, task_type='classification'):
    """Plot validation curves for hyperparameter tuning"""
    plt.figure(figsize=(10, 6))
    
    if task_type == 'classification':
        scoring = 'f1_weighted'
    else:
        scoring = 'r2'
    
    train_scores, test_scores = validation_curve(
        model, X, y, param_name=param_name, param_range=param_range,
        cv=5, scoring=scoring, n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.plot(param_range, train_mean, 'o-', color='blue', label='Training Score')
    plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    
    plt.plot(param_range, test_mean, 'o-', color='red', label='Validation Score')
    plt.fill_between(param_range, test_mean - test_std, test_mean + test_std, alpha=0.1, color='red')
    
    plt.xlabel(param_name)
    plt.ylabel(scoring.replace('_', ' ').title())
    plt.title(f'Validation Curve for {param_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# =============================================================================
# MAIN EXECUTION
# =============================================================================

# Run advanced classification analysis
print("\nRunning advanced classification analysis...")
best_classification_models = hyperparameter_tuning_classification(X, y)

# Evaluate best models with advanced metrics
print("\nEvaluating best classification models...")
for name, model in best_classification_models.items():
    print(f"\n--- {name} ---")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Get prediction probabilities for ROC-AUC
    try:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    except:
        y_pred_proba = None
    
    advanced_classification_metrics(y_test, y_pred, y_pred_proba)

# Advanced cross-validation for classification
classification_results = advanced_cross_validation(X, y, best_classification_models, 'classification')

# Run advanced regression analysis
print("\nRunning advanced regression analysis...")
best_regression_models = hyperparameter_tuning_regression(X_reg, y_reg)

# Advanced cross-validation for regression
regression_results = advanced_cross_validation(X_reg, y_reg, best_regression_models, 'regression')

# Plot comparisons
print("\nGenerating visualizations...")
plot_model_comparison(classification_results, 'classification')
plot_model_comparison(regression_results, 'regression')

# Example validation curve
print("\nGenerating validation curve example...")
if 'Random Forest' in best_classification_models:
    plot_validation_curves(X, y, best_classification_models['Random Forest'], 
                          'n_estimators', [50, 100, 150, 200, 250], 'classification')

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)