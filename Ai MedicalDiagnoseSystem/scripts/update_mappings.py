import pandas as pd
import joblib
from collections import defaultdict

def update_doctor_mapping():
    # Load data with error handling
    try:
        df = pd.read_csv("data/raw/Final_Augmented_dataset_Diseases_and_Symptoms.csv")
        specialist_rules = pd.read_csv(
            "data/medical/specialist_rules.csv",
            header=0,  # Ensure header row exists
            names=['diagnosis', 'symptom', 'specialist']  # Explicit column names
        )
    except FileNotFoundError as e:
        print(f"Error: {e.filename} not found!")
        return

    mapping = defaultdict(list)
    
    for disease, group in df.groupby(df.columns[0]):
        symptoms = group.iloc[:,1:].mean()
        present_symptoms = symptoms[symptoms > 0.5].index.tolist()
        
        specialists = []
        for symptom in present_symptoms:
            # Match rules (with error handling)
            try:
                matches = specialist_rules[
                    (specialist_rules['diagnosis'].str.lower() == disease.lower()) & 
                    (specialist_rules['symptom'].str.lower() == symptom.lower())
                ]
                specialists.extend(matches['specialist'].tolist())
            except KeyError:
                print(f"Column error in specialist_rules.csv - check column names")
                return

        # Assign specialist
        if specialists:
            mapping[disease] = max(set(specialists), key=specialists.count)
        else:
            mapping[disease] = "General Physician"

    # Save mapping
    joblib.dump(dict(mapping), "models/doctor_mapping.pkl")
    print("Doctor mapping updated successfully!")

if __name__ == "__main__":
    update_doctor_mapping()