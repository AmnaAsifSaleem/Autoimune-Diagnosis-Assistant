import os
import pandas as pd
from typing import Dict, List, Union

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TREATMENT_DB = {
    # Cardiovascular
    "hypertension": {
        "medications": ["Amlodipine", "Losartan", "Hydrochlorothiazide"],
        "therapies": ["Blood pressure monitoring", "Dietary counseling"],
        "lifestyle": ["Low-sodium diet", "Regular exercise", "Stress management"],
        "source": "ACC/AHA Guidelines"
    },
    
    # Diabetes
    "type 2 diabetes": {
        "medications": ["Metformin", "Insulin glargine", "Empagliflozin"],
        "therapies": ["Blood glucose monitoring", "Nutrition counseling"],
        "lifestyle": ["Carbohydrate counting", "Regular physical activity"],
        "source": "ADA Standards of Care"
    },
    
    # Respiratory
    "asthma": {
        "medications": ["Albuterol", "Fluticasone", "Montelukast"],
        "therapies": ["Peak flow monitoring", "Allergen avoidance training"],
        "lifestyle": ["Avoid triggers", "Breathing exercises"],
        "source": "GINA Guidelines"
    },
}

TREATMENT_CATEGORIES = {
    "cardiovascular": {
        "medications": ["Antihypertensives", "Anticoagulants", "Statins"],
        "therapies": ["Cardiac rehab", "ECG monitoring"],
        "lifestyle": ["Heart-healthy diet", "Smoking cessation"],
        "source": "Cardiology Guidelines"
    },
    
    "neurological": {
        "medications": ["Antiepileptics", "Triptans", "Dopamine agonists"],
        "therapies": ["Neuro rehab", "Cognitive training"],
        "lifestyle": ["Stress reduction", "Sleep hygiene"],
        "source": "Neurology Protocols"
    },
    
    "infectious": {
        "medications": ["Antibiotics", "Antivirals", "Antifungals"],
        "therapies": ["Infection control", "Vaccination"],
        "lifestyle": ["Hygiene practices", "Immune support"],
        "source": "IDSA Guidelines"
    },
}

EMERGENCY_PROTOCOLS = {
    "pulmonary embolism": {
        "medications": ["Anticoagulants", "Thrombolytics"],
        "therapies": ["Oxygen therapy", "Emergency thrombectomy"],
        "lifestyle": ["Immediate hospitalization"],
        "source": "Emergency Protocol"
    },
    "myocardial infarction": {
        "medications": ["Aspirin", "Nitroglycerin", "Morphine"],
        "therapies": ["PCI", "ECG monitoring"],
        "lifestyle": ["Immediate hospitalization"],
        "source": "Emergency Protocol"
    },
}

def get_treatments(diagnosis: str) -> Dict[str, Union[List[str], str]]:
    normalized = diagnosis.strip().lower()
    
    # 1. Check emergency protocols first
    if normalized in EMERGENCY_PROTOCOLS:
        return {
            **EMERGENCY_PROTOCOLS[normalized],
            'is_emergency': True,
            'specialist': 'Emergency Physician'
        }
    
    # 2. Check exact match in treatment DB
    if normalized in TREATMENT_DB:
        return TREATMENT_DB[normalized]
    
    # 3. Category-based approach
    category = categorize_diagnosis(normalized)
    if category in TREATMENT_CATEGORIES:
        return TREATMENT_CATEGORIES[category]
    
    # 4. Fallback
    return {
        **treatment_data,
        'is_emergency': False
    }
def categorize_diagnosis(diagnosis: str) -> str:
    categories = {
        "cardiovascular": ["heart", "cardio", "hypertension", "arrhythmia"],
        "neurological": ["neuro", "migraine", "epilepsy", "parkinson"],
        "endocrine": ["diabet", "thyroid", "endocrine"],
        "infectious": ["infection", "bacterial", "viral", "fungal"]
    }
    
    for cat, keywords in categories.items():
        if any(kw in diagnosis for kw in keywords):
            return cat
    return "general"

def validate_with_contraindications(treatment_plan, patient_profile):
    # Implementation using contraindications.csv
    return treatment_plan

# Add this at the end of the file
def is_emergency(diagnosis: str) -> bool:
    """Check if diagnosis is an emergency condition"""
    return diagnosis.lower() in {k.lower(): v for k, v in EMERGENCY_PROTOCOLS.items()}