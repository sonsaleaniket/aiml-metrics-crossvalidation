# Machine Learning Metrics & Cross-Validation

A comprehensive Python project for machine learning model evaluation, hyperparameter tuning, and cross-validation analysis. This project includes both basic and advanced implementations to suit different learning levels and requirements.

## 📚 Project Structure

This project includes two main implementations:

### 🔰 Basic Implementation (`basic_metrics_crossvalidation.py`)
Perfect for beginners learning machine learning fundamentals:

- **Basic Metrics**: Accuracy, Precision, Recall, F1-Score, R²
- **Simple Cross-Validation**: 5-fold cross-validation
- **Two Models**: Logistic Regression (classification) and Linear Regression
- **Clean Code**: Easy to understand and modify
- **Minimal Dependencies**: Only core scikit-learn packages

### 🚀 Advanced Implementation (`advanced_metrics_crossvalidation.py`)
Comprehensive solution for production and research:

- **Advanced Metrics**: ROC-AUC, Confusion Matrix, Classification Reports
- **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV
- **Multiple Algorithms**: 5 classification + 4 regression models
- **Advanced Cross-Validation**: Stratified K-Fold with multiple metrics
- **Visualization**: Model comparison charts and validation curves
- **Statistical Analysis**: Mean, standard deviation, and confidence intervals

## 🚀 Features

### Basic Features (basic_metrics_crossvalidation.py)
- **Essential Metrics**: Core evaluation metrics for ML models
- **Simple Cross-Validation**: 5-fold cross-validation with basic metrics
- **Two Model Types**: Classification and regression examples
- **Educational Focus**: Clear, commented code for learning

### Advanced Features (advanced_metrics_crossvalidation.py)
- **Advanced Metrics**: ROC-AUC, Confusion Matrix, Classification Reports
- **Regression Metrics**: R², MSE, MAE, RMSE
- **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV
- **Multiple Algorithms**: 5 classification + 4 regression models
- **Advanced Cross-Validation**: Stratified K-Fold with multiple metrics
- **Visualization**: Model comparison charts and validation curves
- **Statistical Analysis**: Mean, standard deviation, and confidence intervals

## 📋 Requirements

### Basic Implementation
```bash
pip install numpy pandas scikit-learn
```

### Advanced Implementation
```bash
pip install -r requirements.txt
```

### Dependencies

#### Basic Dependencies
- `numpy` - Numerical computing
- `pandas` - Data manipulation and analysis
- `scikit-learn` - Machine learning algorithms and tools

#### Advanced Dependencies (additional)
- `matplotlib` - Plotting and visualization
- `seaborn` - Enhanced statistical visualizations

## 🛠️ Installation

1. **Clone or download** this repository
2. **Navigate** to the project directory:
   ```bash
   cd aiml_metrics_crossvalidation
   ```
3. **Install dependencies**:
   
   For basic implementation:
   ```bash
   pip install numpy pandas scikit-learn
   ```
   
   For advanced implementation:
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the scripts**:
   
   Basic version:
   ```bash
   python basic_metrics_crossvalidation.py
   ```
   
   Advanced version:
   ```bash
   python advanced_metrics_crossvalidation.py
   ```

## 📊 Usage

### 🔰 Basic Usage (`basic_metrics_crossvalidation.py`)
Perfect for learning the fundamentals:

```bash
python basic_metrics_crossvalidation.py
```

**What the Basic Script Does:**
1. **Data Preparation**
   - Loads sample dataset (study hours, exam scores, pass/fail)
   - Performs train-test split (80% training, 20% testing)

2. **Classification Analysis**
   - Trains Logistic Regression model
   - Evaluates basic metrics: Accuracy, Precision, Recall, F1-Score
   - Performs 5-fold cross-validation

3. **Regression Analysis**
   - Trains Linear Regression model
   - Evaluates R² score
   - Performs 5-fold cross-validation

### 🚀 Advanced Usage (`advanced_metrics_crossvalidation.py`)
Comprehensive analysis for production use:

```bash
python advanced_metrics_crossvalidation.py
```

**What the Advanced Script Does:**

1. **Basic Analysis**
   - Same as basic script but with enhanced output

2. **Advanced Classification**
   - Hyperparameter tuning for 5 models:
     - Logistic Regression
     - Random Forest
     - Support Vector Machine (SVM)
     - Decision Tree
     - K-Nearest Neighbors
   - Advanced metrics: ROC-AUC, Confusion Matrix, Classification Reports
   - Stratified cross-validation with multiple metrics

3. **Advanced Regression**
   - Hyperparameter tuning for 4 models:
     - Random Forest Regressor
     - Support Vector Regressor (SVR)
     - Decision Tree Regressor
     - K-Nearest Neighbors Regressor
   - Comprehensive regression metrics evaluation
   - Advanced cross-validation analysis

4. **Visualization**
   - Model comparison charts
   - Validation curves
   - Performance analysis plots

## 📈 Sample Output

### 🔰 Basic Script Output
```
Accuracy: 1.0
Precision: 1.0
Recall: 1.0
F1-Score: 1.0

Cross-validation accuracies: [1.  1.  1.  1.  0.5]
Mean cross-validation accuracy: 0.9

Cross-validation Accuracy: 0.9
Cross-validation Precision: 0.9
Cross-validation Recall: 1.0
Cross-validation F1-Score: 0.9333333333333333

Cross-validation R-squared scores: [ 0.52933673  0.88503086 -0.60298929  0.88503086 -1.28939909]
Mean R-squared score: 0.08140201560607148
```

### 🚀 Advanced Script Output

#### Classification Results
```
--- Logistic Regression ---
Accuracy: 1.0000
Precision (weighted): 1.0000
Recall (weighted): 1.0000
F1-Score (weighted): 1.0000
ROC-AUC Score: 1.0000

Confusion Matrix:
[[1 0]
 [0 1]]

Classification Report:
              precision    recall  f1-score   support
           0       1.00      1.00      1.00         1
           1       1.00      1.00      1.00         1
    accuracy                           1.00         2
   macro avg       1.00      1.00      1.00         2
weighted avg       1.00      1.00      1.00         2
```

#### Hyperparameter Tuning
```
Tuning Random Forest...
Best parameters: {'n_estimators': 50, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_depth': 10}
Best cross-validation score: 0.8667
```

#### Advanced Cross-Validation Results
```
Evaluating Random Forest Regressor...
  r2: 0.8793 (+/- 0.2092)
  neg_mean_squared_error: -28.1980 (+/- 50.1257)
  neg_mean_absolute_error: -4.3400 (+/- 4.0440)
```

## 🔧 Customization

### Using Your Own Dataset

Replace the sample data with your own:

```python
# Replace this section in the script
data = {
    'Feature1': [your_data],
    'Feature2': [your_data],
    'Target': [your_labels]
}
df = pd.DataFrame(data)
X = df[['Feature1', 'Feature2']]
y = df['Target']
```

### Adding New Models

Extend the model dictionaries:

```python
models = {
    'Your Model': {
        'model': YourModelClass(),
        'params': {
            'param1': [value1, value2],
            'param2': [value3, value4]
        }
    }
}
```

### Custom Metrics

Add new scoring metrics:

```python
scoring = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'roc_auc', 'your_metric']
```

## 📁 Project Structure

```
aiml_metrics_crossvalidation/
├── basic_metrics_crossvalidation.py    # Basic implementation
├── advanced_metrics_crossvalidation.py # Advanced implementation
├── requirements.txt                    # Dependencies for advanced version
└── README.md                          # This file
```

## 🎯 Key Functions

### Basic Functions (`basic_metrics_crossvalidation.py`)
- **Simple model training**: Logistic Regression and Linear Regression
- **Basic metrics calculation**: Accuracy, Precision, Recall, F1-Score, R²
- **Cross-validation**: 5-fold cross-validation with basic metrics
- **Clean output**: Easy-to-read results for learning

### Advanced Functions (`advanced_metrics_crossvalidation.py`)
- **`advanced_classification_metrics()`**: Comprehensive classification evaluation with confusion matrix and ROC-AUC
- **`hyperparameter_tuning_classification()`**: Automated hyperparameter optimization for classification models
- **`hyperparameter_tuning_regression()`**: Automated hyperparameter optimization for regression models
- **`advanced_cross_validation()`**: Multi-metric cross-validation with statistical analysis
- **`plot_model_comparison()`**: Dynamic visualization of model performance across metrics
- **`plot_validation_curves()`**: Hyperparameter sensitivity analysis visualization

## 🔍 Model Algorithms

### Basic Implementation Models
- **Logistic Regression**: Linear classification with regularization
- **Linear Regression**: Simple linear regression

### Advanced Implementation Models

#### Classification Models
- **Logistic Regression**: Linear classification with regularization
- **Random Forest**: Ensemble of decision trees
- **SVM**: Support Vector Machine with multiple kernels
- **Decision Tree**: Single decision tree classifier
- **K-NN**: K-Nearest Neighbors classifier

#### Regression Models
- **Random Forest Regressor**: Ensemble regression
- **SVR**: Support Vector Regression
- **Decision Tree Regressor**: Single tree regression
- **K-NN Regressor**: K-Nearest Neighbors regression

## 🤔 Which Implementation Should I Use?

### Choose Basic Implementation If:
- 🎓 **Learning ML fundamentals** - You're new to machine learning
- ⚡ **Quick setup** - You want to get started immediately
- 📚 **Educational purposes** - You want to understand the basics
- 🔧 **Minimal dependencies** - You prefer lightweight installations
- 📝 **Simple customization** - You want to easily modify the code

### Choose Advanced Implementation If:
- 🚀 **Production use** - You need comprehensive model evaluation
- 🔬 **Research projects** - You require detailed analysis and visualization
- ⚙️ **Hyperparameter tuning** - You want automated optimization
- 📊 **Multiple models** - You need to compare various algorithms
- 📈 **Visualization** - You want charts and graphs for analysis

## 📊 Metrics Explained

### Basic Metrics (Both Implementations)
- **Accuracy**: Correct predictions / Total predictions
- **Precision**: True Positives / (True Positives + False Positives)
- **Recall**: True Positives / (True Positives + False Negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **R² Score**: Coefficient of determination

### Advanced Metrics (Advanced Implementation Only)
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve
- **Confusion Matrix**: Detailed classification performance breakdown
- **Classification Report**: Per-class precision, recall, and F1-score
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error

## 🚨 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Memory Issues**: Reduce parameter grid size or use RandomizedSearchCV

3. **Visualization Issues**: Ensure matplotlib backend is properly configured

4. **Small Dataset**: The sample dataset is intentionally small for demonstration

## 🤝 Contributing

Feel free to contribute by:
- Adding new machine learning models
- Implementing additional metrics
- Improving visualization features
- Adding new cross-validation strategies

## 📝 License

This project is open source and available under the MIT License.

## 📞 Support

For questions or issues, please create an issue in the repository or contact the maintainer.

---

**Happy Machine Learning! 🎉**
