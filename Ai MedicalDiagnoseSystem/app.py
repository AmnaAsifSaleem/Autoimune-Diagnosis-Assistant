# app.py (complete corrected version)
import os
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from collections import defaultdict
from utils.treatment_recommender import get_treatments, is_emergency
from streamlit_option_menu import option_menu
from utils.threshold import ThresholdChecker

# SET PAGE CONFIG FIRST!
st.set_page_config(
    page_title="Autoimmune Diagnosis Assistant",
    layout="wide",
    page_icon="🩺",
    initial_sidebar_state="expanded"
)

# Configure paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(BASE_DIR, "models")
medical_data_dir = os.path.join(BASE_DIR, "data", "medical")

# Define major symptoms (can be customized)
MAJOR_SYMPTOMS = [
    'headache', 'fatigue', 'fever', 'joint_pain', 'muscle_pain',
    'skin_rash', 'shortness_of_breath', 'chest_pain', 'nausea',
    'dizziness', 'abdominal_pain', 'back_pain', 'neck_pain'
]

# Load artifacts with enhanced medical data
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(os.path.join(model_dir, "preprocessing.pkl"))
    medical_data = {
        'treatment_db': pd.DataFrame(),
        'contraindications': pd.DataFrame(),
        'specialist_rules': pd.DataFrame()
    }

    try:
        # Load and validate medical data with error handling
        medical_data.update({
            'treatment_db': pd.read_csv(os.path.join(medical_data_dir, "treatments.csv")),
            'contraindications': pd.read_csv(os.path.join(medical_data_dir, "contraindications.csv")),
            'specialist_rules': pd.read_csv(
                os.path.join(medical_data_dir, "specialist_rules.csv"),
                header=0,
                names=['diagnosis', 'symptom', 'specialist'],
                on_bad_lines='skip',
                engine='python',
                quotechar='"'
            )
        })

        # Validate specialist rules columns
        required_rules_columns = ['diagnosis', 'symptom', 'specialist']
        if not all(col in medical_data['specialist_rules'].columns for col in required_rules_columns):
            st.error("Invalid specialist rules format! Required columns: diagnosis, symptom, specialist")
            medical_data['specialist_rules'] = pd.DataFrame(columns=required_rules_columns)

    except FileNotFoundError as e:
        st.error(f"Missing medical data file: {e.filename}")
    except pd.errors.ParserError as e:
        st.error(f"CSV parsing error: {str(e)}")
    except Exception as e:
        st.error(f"Error loading medical data: {str(e)}")

    artifacts.update({
        'rf_model': joblib.load(os.path.join(model_dir, "rf_model.pkl")),
        'mlp_model': joblib.load(os.path.join(model_dir, "mlp_model.pkl")),
        'csp_rules': joblib.load(os.path.join(model_dir, "csp_rules.pkl")),
        'doctor_mapping': joblib.load(os.path.join(model_dir, "doctor_mapping.pkl")),
        **medical_data
    })
    return artifacts

artifacts = load_artifacts()

def create_input_dataframe(input_data, features):
    """Create DataFrame with proper feature names"""
    return pd.DataFrame([input_data], columns=features)

def show_healthy_message():
    """Display message for healthy patients"""
    st.success("🎉 No significant symptoms detected! Maintain regular health checkups.")

# --- Core Diagnostic Flows ---
def progressive_diagnosis_flow():
    st.subheader("🔍 Progressive Symptom Assessment")
    
    # Phase 1: Major symptoms
    st.markdown("### Phase 1: Initial Symptoms")
    symptom_inputs = {}
    cols = st.columns(4)
    
    for idx, feature in enumerate(MAJOR_SYMPTOMS):
        if feature in artifacts['feature_names']:
            with cols[idx%4]:
                symptom_inputs[feature] = 1.0 if st.radio(
                    label=feature.replace("_", " ").title(),
                    options=["No", "Yes"],
                    index=0,
                    horizontal=True,
                    key=f"phase1_{feature}"
                ) == "Yes" else 0.0
    
    if st.button("🚀 Analyze Initial Symptoms"):
        if not any(symptom_inputs.values()):
            show_healthy_message()
            return
            
        with st.spinner("Identifying potential conditions..."):
            input_data = [symptom_inputs.get(f, 0) for f in artifacts['feature_names']]
            input_df = create_input_dataframe(input_data, artifacts['feature_names'])
            
            input_normalized = artifacts['scaler'].transform(input_df)
            rf_probs = artifacts['rf_model'].predict_proba(input_normalized)[0]
            top3_idx = np.argsort(rf_probs)[-3:][::-1]
            candidates = artifacts['label_encoder'].inverse_transform(top3_idx)
            
            additional_symptoms = get_relevant_symptoms(candidates, artifacts['feature_names'])
            
            st.session_state.update({
                'phase1_symptoms': symptom_inputs,
                'candidates': candidates,
                'additional_symptoms': additional_symptoms
            })
            
    # Phase 2: Additional symptoms
    if 'additional_symptoms' in st.session_state:
        st.markdown("### Phase 2: Follow-up Symptoms")
        st.info("Based on initial analysis, please answer these additional questions:")
        
        additional_inputs = {}
        cols = st.columns(4)
        
        for idx, feature in enumerate(st.session_state['additional_symptoms']):
            with cols[idx%4]:
                additional_inputs[feature] = 1.0 if st.radio(
                    label=feature.replace("_", " ").title(),
                    options=["No", "Yes"],
                    index=0,
                    horizontal=True,
                    key=f"phase2_{feature}"
                ) == "Yes" else 0.0
        
        if st.button("🔍 Finalize Diagnosis"):
            all_inputs = {**st.session_state['phase1_symptoms'], **additional_inputs}
            
            # Generate full feature list with 0s for unselected symptoms
            input_data = [all_inputs.get(feature, 0) for feature in artifacts['feature_names']]
            
            input_df = create_input_dataframe(input_data, artifacts['feature_names'])
            
            input_normalized = artifacts['scaler'].transform(input_df)
            rf_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['rf_model'].predict(input_normalized)[0]])[0]
            mlp_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['mlp_model'].predict(input_normalized)[0]])[0]
            
            final_diagnosis = rf_pred if validate_with_csp(all_inputs, rf_pred) else mlp_pred
            doctor = get_specialist(final_diagnosis, all_inputs)
            
            st.session_state.update({
                'current_page': 'diagnosis',
                'final_diagnosis': final_diagnosis,
                'doctor': doctor,
                'rf_pred': rf_pred,
                'mlp_pred': mlp_pred,
                'all_inputs': all_inputs
            })

def full_symptom_diagnosis():
    st.subheader("🔍 Comprehensive Symptom Assessment")
    st.warning("Note: This interface shows all possible symptoms at once")
    
    symptom_inputs = {}
    cols = st.columns(4)
    
    for idx, feature in enumerate(artifacts['feature_names']):
        with cols[idx%4]:
            symptom_inputs[feature] = 1.0 if st.radio(
                label=feature.replace("_", " ").title(),
                options=["No", "Yes"],
                index=0,
                horizontal=True,
                key=f"full_{feature}"
            ) == "Yes" else 0.0
    
    if st.button("🚀 Get Diagnosis", use_container_width=True):
        if not any(symptom_inputs.values()):
            show_healthy_message()
            return
            
        with st.spinner("Analyzing symptoms..."):
            input_df = create_input_dataframe(list(symptom_inputs.values()), artifacts['feature_names'])
            input_normalized = artifacts['scaler'].transform(input_df)
            
            rf_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['rf_model'].predict(input_normalized)[0]])[0]
            mlp_pred = artifacts['label_encoder'].inverse_transform(
                [artifacts['mlp_model'].predict(input_normalized)[0]])[0]
            
            final_diagnosis = rf_pred if validate_with_csp(symptom_inputs, rf_pred) else mlp_pred
            doctor = get_specialist(final_diagnosis, symptom_inputs)
            
            st.session_state.update({
                'current_page': 'diagnosis',
                'final_diagnosis': final_diagnosis,
                'doctor': doctor,
                'rf_pred': rf_pred,
                'mlp_pred': mlp_pred,
                'all_inputs': symptom_inputs
            })

# --- Medical Logic Functions ---
def validate_with_csp(symptoms, diagnosis):
    """CSP-based validation using generated rules"""
    rules = artifacts['csp_rules'].get(diagnosis, [])
    return all(
        condition_func(symptoms.get(symptom, 0))
        for symptom, condition_func in rules
    )

def get_relevant_symptoms(diagnosis_candidates, all_features):
    """Get symptoms most associated with potential diagnoses"""
    symptom_counts = defaultdict(int)
    for disease in diagnosis_candidates:
        rules = artifacts['csp_rules'].get(disease, [])
        for symptom, _ in rules:
            symptom_counts[symptom] += 1
    
    relevant = [s for s in sorted(symptom_counts, key=symptom_counts.get, reverse=True) 
               if s not in MAJOR_SYMPTOMS and s in all_features]
    return relevant[:10]

def get_specialist(diagnosis, symptoms):
    """Dynamic specialist determination with enhanced logic"""
    try:
        if not diagnosis or not isinstance(symptoms, dict):
            return "General Physician"

        rules = artifacts['specialist_rules']
        specialist = None
        
        # 1. Check direct mapping first
        specialist = artifacts['doctor_mapping'].get(diagnosis)
        if specialist:
            return specialist
        
        # 2. Check for emergency conditions
        if is_emergency(diagnosis):
            return "Emergency Physician"
        
        # 3. Check specialist rules with symptom context
        matched_rules = rules[
            (rules['diagnosis'].str.lower() == diagnosis.lower()) |
            (rules['symptom'].isin([k for k,v in symptoms.items() if v == 1.0]))
        ]
        if not matched_rules.empty:
            return matched_rules.iloc[0]['specialist']
        
        # 4. Symptom-based scoring fallback
        symptom_scores = defaultdict(float)
        for symptom, present in symptoms.items():
            if present == 1.0:
                specialists = rules[rules['symptom'] == symptom]['specialist']
                for spec in specialists:
                    symptom_scores[spec] += 1
        if symptom_scores:
            return max(symptom_scores, key=symptom_scores.get)
        
        # 5. Body system fallback
        system_mapping = {
            'neuro': 'Neurologist',
            'cardio': 'Cardiologist',
            'rheum': 'Rheumatologist',
            'derm': 'Dermatologist',
            'endo': 'Endocrinologist'
        }
        for keyword, spec in system_mapping.items():
            if keyword in diagnosis.lower():
                return spec

        return "General Physician"
    except Exception as e:
        st.error(f"Specialist mapping error: {str(e)}")
        return "General Physician"

def get_evidence_based_treatments(diagnosis, patient_profile=None, symptoms=None):
    """Get treatment recommendations with symptom context"""
    try:
        clean_diag = diagnosis.strip().lower()
        treatments = artifacts['treatment_db']
        specialist = get_specialist(diagnosis, symptoms or {})
        
        # Try exact match first
        exact_match = treatments[treatments['diagnosis'].str.strip().str.lower() == clean_diag]
        if not exact_match.empty:
            treatment = exact_match.iloc[0]
        else:
            # Partial match fallback
            partial_match = treatments[treatments['diagnosis'].str.strip().str.lower().str.contains(clean_diag)]
            treatment = partial_match.iloc[0] if not partial_match.empty else None

        if treatment is not None:
            meds = treatment['medications'].split('|')
            if patient_profile:
                contra = artifacts['contraindications']
                dangerous = contra[contra['drug'].isin(meds) & contra['condition'].isin(patient_profile)]
                meds = [m for m in meds if m not in dangerous['drug'].values]
            
            return {
                'medications': meds[:3],
                'therapies': treatment['therapies'].split('|')[:2],
                'lifestyle': treatment['lifestyle'].split('|')[:3],
                'specialist': specialist,
                'source': treatment.get('source', 'Clinical Guidelines')
            }
        
        # Fallback recommendations
        return {
            'medications': [f"Consult {specialist}"],
            'therapies': ["Medical evaluation needed"],
            'lifestyle': ["Maintain health journal"],
            'specialist': specialist,
            'source': 'General Guidelines'
        }
        
    except Exception as e:
        st.error(f"Treatment error: {str(e)}")
        return {
            'medications': ["Consult specialist"],
            'therapies': [],
            'lifestyle': [],
            'specialist': "General Physician",
            'source': 'Fallback'
        }

def show_diagnosis_page(final_diagnosis, rf_pred, mlp_pred):
    """Display diagnosis results with enhanced specialist recommendations"""
    # Add restart button at the top
    if st.button("🔄 Get Another Diagnosis", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    
    symptoms = st.session_state['all_inputs']
    patient_profile = st.session_state.get('patient_profile', [])
    
    treatments = get_evidence_based_treatments(
        final_diagnosis, 
        patient_profile,
        symptoms
    )
    
    # Emergency handling
    if is_emergency(final_diagnosis):
        st.error("""⚠️ **Critical Emergency** 
        Immediate medical attention required! Proceed to emergency department.""")
    
    col1, col2 = st.columns([2, 3])
    
    with col1:
        st.markdown(f"""
        ### 🩺 Diagnosis Details
        **Confirmed Condition**: {final_diagnosis}
        **Recommended Specialist**: {treatments['specialist']}
        """)
        
        if treatments['specialist'] == "General Physician":
            st.warning("""
            ℹ️ Specialist recommendation not found for this condition.
            Please consult a General Physician for further evaluation.
            """)
        
        st.markdown("### 💊 Treatment Plan")
        st.markdown("**Medications:**")
        for med in treatments["medications"]:
            st.markdown(f"- {med}")
            
        st.markdown("**Therapies:**")
        for therapy in treatments["therapies"]:
            st.markdown(f"- {therapy}")
            
        st.markdown("**Lifestyle:**")
        for mod in treatments["lifestyle"]:
            st.markdown(f"- {mod}")
        
        st.markdown("---")
        st.error(f"""
        🚨 **Critical Next Steps**  
        1. Schedule appointment with {treatments['specialist']}  
        2. Do not self-medicate  
        3. Seek urgent care if symptoms worsen  
        """)

    with col2:
        st.markdown(f"### 🔍 Diagnostic Analysis")
        st.markdown(f"""
        - **Random Forest Prediction**: {rf_pred}
        - **Neural Network Prediction**: {mlp_pred}
        """)
        
        st.markdown(f"### 🧬 Clinical Guidelines")
        st.markdown(f"Source: *{treatments['source']}*")
        
        st.markdown("**Lifestyle Recommendations:**")
        for item in treatments['lifestyle']:
            st.markdown(f"- {item}")
        
        st.markdown("### 🚨 Next Steps")
        st.markdown("1. Schedule specialist appointment\n"
                    "2. Review medication instructions\n"
                    "3. Monitor symptoms daily")
        
        if treatments['specialist'] != "General Physician":
            st.markdown(f"🔍 Search for {treatments['specialist']} near you:")
            st.write(f"[Find {treatments['specialist']}](https://www.healthgrades.com/find-a-doctor?specialty={treatments['specialist'].replace(' ', '%20')})")

# --- Main Application ---
def main():
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/580/580769.png", width=100)
    
    with st.sidebar.expander("🩺 Patient Profile"):
        conditions = artifacts['contraindications']['condition'].unique()
        st.session_state['patient_profile'] = st.multiselect(
            "Medical History:", 
            options=conditions,
            help="Select any pre-existing conditions"
        )
    
    st.sidebar.markdown("""
    ## About This System
    Combines:
    - Machine Learning Models
    - Clinical Guidelines
    - Specialist Mapping
    - Medication Safety Checks
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ⚠️ **Disclaimer**:  
    This is a decision support system, not a replacement for professional medical care.
    Always consult a qualified healthcare provider.
    """)

    if 'current_page' in st.session_state and st.session_state.current_page == 'diagnosis':
        show_diagnosis_page(
            st.session_state['final_diagnosis'],
            st.session_state['rf_pred'],
            st.session_state['mlp_pred']
        )
    else:
        st.title("🩺 Autoimmune Diagnosis Assistant")
        st.markdown("*Combining AI with Clinical Expertise*")
        
        selected = option_menu(
            menu_title=None,
            options=["Progressive Diagnosis", "Full Symptom List"],
            icons=["clipboard-plus", "clipboard2-pulse"],
            menu_icon="cast",
            default_index=0,
            orientation="horizontal"
        )
        
        if selected == "Progressive Diagnosis":
            progressive_diagnosis_flow()
        else:
            full_symptom_diagnosis()

if __name__ == "__main__":
    main()