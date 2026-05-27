import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = 'E:/Data Analyst/GEOCHEM_SOILS.csv'
OUTPUT_DIR = 'E:/Data Analyst/assignment4_final_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/plots", exist_ok=True)

def load_and_clean_data(path):
    print("Loading and cleaning data...")
    df = pd.read_csv(path)
    
    # Impute missing values with 0
    df = df.fillna(0)
    
    # Clip negative values to 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].clip(lower=0)
    
    return df

def feature_engineering(df):
    print("Performing feature engineering...")
    # Log transformation for skewed elements
    pathfinders = ['Au_ppb', 'As_ppm', 'Ag_ppm', 'Cu_ppm', 'Pb_ppm', 'Zn_ppm', 'Sb_ppm', 'Bi_ppm']
    for col in pathfinders:
        if col in df.columns:
            df[f'log_{col}'] = np.log1p(df[col])
            
    # Element ratios
    if 'Cu_ppm' in df.columns and 'Zn_ppm' in df.columns:
        df['Cu_Zn_ratio'] = df['Cu_ppm'] / (df['Zn_ppm'] + 0.001)
    if 'As_ppm' in df.columns and 'Sb_ppm' in df.columns:
        df['As_Sb_ratio'] = df['As_ppm'] / (df['Sb_ppm'] + 0.001)
        
    # Define target variable: Mineralization Zones
    if 'Au_ppb' in df.columns:
        q70 = df['Au_ppb'].quantile(0.7)
        q90 = df['Au_ppb'].quantile(0.9)
        
        def categorize_au(val):
            if val <= q70: return 'Low'
            elif val <= q90: return 'Medium'
            else: return 'High'
            
        df['Mineralization_Zone'] = df['Au_ppb'].apply(categorize_au)
        
    return df

def run_eda(df):
    print("Running EDA and generating plots...")
    # Class Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Mineralization_Zone', data=df, order=['Low', 'Medium', 'High'], palette='viridis')
    plt.title('Distribution of Mineralization Zones')
    plt.savefig(f"{OUTPUT_DIR}/plots/class_distribution.png")
    plt.close()
    
    # Correlation Heatmap
    features = [col for col in df.columns if 'log_' in col or 'ratio' in col]
    plt.figure(figsize=(12, 10))
    sns.heatmap(df[features].corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.savefig(f"{OUTPUT_DIR}/plots/feature_correlation.png")
    plt.close()

def train_and_evaluate(df):
    print("Training and evaluating models...")
    features = [col for col in df.columns if 'log_' in col or 'ratio' in col]
    features = [f for f in features if f != 'log_Au_ppb']
    
    X = df[features]
    y = df['Mineralization_Zone']
    
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Naive_Bayes': GaussianNB(),
        'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }
    
    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(f"{OUTPUT_DIR}/plots/cm_{name}.png")
        plt.close()
        
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv", index=False)
    print("Model evaluation complete.")
    return results_df

def main():
    if not os.path.exists(DATA_PATH):
        print(f"Error: Dataset not found at {DATA_PATH}")
        return
        
    df = load_and_clean_data(DATA_PATH)
    df = feature_engineering(df)
    run_eda(df)
    results = train_and_evaluate(df)
    print("\nFinal Model Comparison:")
    print(results)
    print(f"\nAll outputs saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
