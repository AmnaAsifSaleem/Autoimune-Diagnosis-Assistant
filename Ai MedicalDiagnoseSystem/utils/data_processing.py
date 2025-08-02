# utils/data_processing.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import joblib
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def process_augmented_data():
    # ====== FIX 1: DEFINE PATHS FIRST ======
    input_path = os.path.join(BASE_DIR, "data", "raw", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    output_symptoms = os.path.join(BASE_DIR, "data", "processed", "processed_symptoms.csv")
    output_diagnosis = os.path.join(BASE_DIR, "data", "processed", "processed_diagnosis.csv")
    model_dir = os.path.join(BASE_DIR, "models")

    # 1. Read data with proper handling
    print("🔄 Loading dataset...")
    header = pd.read_csv(input_path, nrows=0)
    symptom_cols = header.columns[1:]

    df = pd.read_csv(
        input_path,
        dtype={header.columns[0]: 'category'}
    )

    # 2. Clean symptom data
    print("🧹 Cleaning symptom data...")
    df[symptom_cols] = df[symptom_cols].replace(r'^i', '', regex=True)
    df[symptom_cols] = df[symptom_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype('int8')

    # 3. Convert to binary
    print("🔧 Converting symptoms to binary values...")
    df[symptom_cols] = np.where(df[symptom_cols] != 0, 1, 0).astype('int8')

    # 4. Filter classes
    print("📊 Analyzing class distribution...")
    class_counts = df.iloc[:, 0].value_counts()
    valid_classes = class_counts[class_counts >= 5].index
    filtered_df = df[df.iloc[:, 0].isin(valid_classes)].copy()

    # 5. Process features
    print("⚙️ Processing features...")
    diseases = filtered_df.iloc[:, 0].astype('category')
    symptoms = filtered_df.iloc[:, 1:]

    # 6. Scale features
    print("📈 Scaling features...")
    scaler = MinMaxScaler()
    symptoms_scaled = scaler.fit_transform(symptoms)

    # 7. Encode labels
    print("🏷️ Encoding diagnoses...")
    le = LabelEncoder()
    encoded_diagnosis = le.fit_transform(diseases)

    # ====== FIX 2: USE DEFINED PATHS ======
    print("💾 Saving processed data...")
    os.makedirs(os.path.dirname(output_symptoms), exist_ok=True)
    pd.DataFrame(symptoms_scaled, columns=symptoms.columns).to_csv(output_symptoms, index=False)
    pd.Series(encoded_diagnosis, name='diagnosis').to_csv(output_diagnosis, index=False)

    print("📦 Saving preprocessing artifacts...")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump({
        'feature_names': symptoms.columns.tolist(),
        'scaler': scaler,
        'label_encoder': le,
        'class_names': le.classes_
    }, os.path.join(model_dir, "preprocessing.pkl"))

    print("\n✅ Processing completed successfully!")

if __name__ == "__main__":
    process_augmented_data()