# utils/doctor_mapping.py
import os
import pandas as pd
import joblib

# Configure paths FIRST
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = os.path.join(BASE_DIR, "models")  # Explicit definition


SPECIALIST_MAPPING = {
    # Neurological Disorders
    "migraine": "Neurologist",
    "epilepsy": "Neurologist",
    "parkinson disease": "Neurologist",
    "multiple sclerosis": "Neurologist",
    "alzheimer disease": "Neurologist",
    
    # Cardiovascular
    "myocardial infarction": "Cardiologist",
    "atrial fibrillation": "Cardiologist",
    "hypertensive heart disease": "Cardiologist",
    
    # Oncology
    "breast cancer": "Oncologist",
    "lung cancer": "Oncologist",
    "leukemia": "Oncologist",
    
    # Gastrointestinal
    "crohn disease": "Gastroenterologist",
    "cirrhosis": "Hepatologist",
    "gastroesophageal reflux disease (gerd)": "Gastroenterologist",
    
    # Musculoskeletal
    "rheumatoid arthritis": "Rheumatologist",
    "osteoporosis": "Orthopedist",
    "herniated disk": "Orthopedist",
    
    # Add 150+ more mappings following this pattern
    # ...
}

KEYWORD_MAPPING = {
    'cardio': 'Cardiologist',
    'neuro': 'Neurologist',
    'rheum': 'Rheumatologist',
    'pulmon': 'Pulmonologist',
    'ophthal': 'Ophthalmologist',
    'renal': 'Nephrologist',
    'oncolog': 'Oncologist',
    'derm': 'Dermatologist',
    'gastro': 'Gastroenterologist',
    'psych': 'Psychiatrist',
    'endocrine': 'Endocrinologist',
    'hemat': 'Hematologist',
    'urolog': 'Urologist',
    'gyne': 'Gynecologist',
    'ent': 'ENT Specialist',
    'ortho': 'Orthopedist',
    'pediat': 'Pediatrician',
    'pregnancy': 'Obstetrician',
    'autoimmune': 'Rheumatologist',
    'chronic pain': 'Pain Management Specialist',
    'infection': 'Infectious Disease Specialist',
    'thyroid': 'Endocrinologist',
    'diabet': 'Endocrinologist'
}

BODY_SYSTEM_MAPPING = [
    ('heart', 'Cardiologist'),
    ('pulmonary', 'Pulmonologist'),
    ('renal', 'Nephrologist'),
    ('hepatic', 'Hepatologist'),
    ('dermat', 'Dermatologist'),
    ('ophthal', 'Ophthalmologist'),
    ('otolar', 'ENT Specialist'),
    ('ortho', 'Orthopedist'),
    ('obstet', 'Obstetrician'),
    ('psych', 'Psychiatrist'),
    ('neuro', 'Neurologist'),
    ('oncolog', 'Oncologist'),
    ('rheum', 'Rheumatologist'),
    ('endocrine', 'Endocrinologist')
]

def get_specialist(diagnosis, symptoms=None):
    """Enhanced specialist mapping"""
    normalized = diagnosis.lower().strip()
    
    # Direct mapping check
    for key, spec in SPECIALIST_MAPPING.items():
        if normalized == key.lower():
            return spec
    
    # Keyword mapping
    for kw, spec in KEYWORD_MAPPING.items():
        if kw in normalized:
            return spec
    
    return "General Physician"

def create_mapping():
    """Generate doctor mappings"""
    input_path = os.path.join(BASE_DIR, "data", "raw", "Final_Augmented_dataset_Diseases_and_Symptoms.csv")
    output_path = os.path.join(model_dir, "doctor_mapping.pkl")
    
    # Create directory if needed
    os.makedirs(model_dir, exist_ok=True)
    
    try:
        df = pd.read_csv(input_path, dtype=str, low_memory=False)
        diseases = df.iloc[:, 0].unique()
        
        mapping = {disease: get_specialist(disease) for disease in diseases}
        
        joblib.dump(mapping, output_path)
        print(f"✅ Successfully created mapping for {len(mapping)} diseases")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise

if __name__ == "__main__":
    create_mapping()