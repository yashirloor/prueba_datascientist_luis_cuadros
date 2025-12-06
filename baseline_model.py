"""
Baseline Model - Simple Logistic Regression
Use this as your starting point
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load data
train = pd.read_csv('ecommerce_returns_train.csv')
test = pd.read_csv('ecommerce_returns_test.csv')

def preprocess(df, le_category=None, le_size=None, fit=False):
    """Simple preprocessing pipeline"""
    df_processed = df.copy()
    
    # Encode categorical: product_category
    if fit:
        le_category = LabelEncoder()
        df_processed['product_category_encoded'] = le_category.fit_transform(
            df_processed['product_category']
        )
    else:
        df_processed['product_category_encoded'] = le_category.transform(
            df_processed['product_category']
        )
    
    # Handle missing sizes (Fashion items only have sizes)
    # Electronics y Home_Decor tienen size_purchased = None
    if df_processed['size_purchased'].notna().any():
        if fit:
            # En entrenamiento: rellenar None con la moda antes de crear el encoder
            most_common_size = df_processed['size_purchased'].mode()[0]
            df_processed['size_purchased'].fillna(most_common_size, inplace=True)
            le_size = LabelEncoder()
            df_processed['size_encoded'] = le_size.fit_transform(
                df_processed['size_purchased']
            )
        else:
            # En test: usar el mismo valor de relleno que en train
            # Necesitamos obtener la moda del train, pero como no la tenemos,
            # usamos 'M' como default (que es la moda más común)
            df_processed['size_purchased'].fillna('M', inplace=True)
            # Manejar el caso donde 'M' podría no estar en el encoder
            try:
                df_processed['size_encoded'] = le_size.transform(
                    df_processed['size_purchased']
                )
            except ValueError:
                # Si hay un valor nuevo no visto en train, asignar el más común (M)
                df_processed.loc[~df_processed['size_purchased'].isin(le_size.classes_), 'size_purchased'] = 'M'
                df_processed['size_encoded'] = le_size.transform(
                    df_processed['size_purchased']
                )
    else:
        # Si no hay valores no nulos (todos son None), asignar 0
        df_processed['size_encoded'] = 0
        if fit:
            # Crear un encoder dummy para consistencia, aunque no se use
            le_size = LabelEncoder()
            le_size.fit(['M'])  # Valor dummy para mantener consistencia
    
    # Feature selection
    feature_cols = [
        'customer_age', 'customer_tenure_days', 'product_category_encoded',
        'product_price', 'days_since_last_purchase', 'previous_returns',
        'product_rating', 'size_encoded', 'discount_applied'
    ]
    
    X = df_processed[feature_cols]
    y = df_processed['is_return'] if 'is_return' in df_processed.columns else None
    
    if fit:
        return X, y, le_category, le_size
    else:
        return X, y

# Prepare data
X_train, y_train, le_category, le_size = preprocess(train, fit=True)
X_test, y_test = preprocess(test, le_category=le_category, le_size=le_size, fit=False)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train baseline model
baseline_model = LogisticRegression(random_state=42, max_iter=1000)
baseline_model.fit(X_train_scaled, y_train)

# Predictions
y_pred = baseline_model.predict(X_test_scaled)

# Basic evaluation
print("Baseline Model Performance")
print("=" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save artifacts
joblib.dump(baseline_model, 'baseline_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le_category, 'le_category.pkl')
joblib.dump(le_size, 'le_size.pkl')

print("\n" + "=" * 50)
print("YOUR TASK: Evaluate thoroughly and improve this baseline")
print("=" * 50)
print("\nArtifacts guardados:")
print("  - baseline_model.pkl")
print("  - scaler.pkl")
print("  - le_category.pkl")
print("  - le_size.pkl")