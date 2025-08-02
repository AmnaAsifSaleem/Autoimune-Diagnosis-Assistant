# utils/drug_checker.py
class MedicationValidator:
    def __init__(self):
        self.drug_db = pd.read_csv("data/medical/drugs_com.csv")
        
    def get_safe_alternatives(self, drug, patient_profile):
        """Check contraindications"""
        contraindications = self.drug_db[
            (self.drug_db.drug == drug) & 
            (self.drug_db.contraindication.isin(patient_profile))
        ]
        
        return self.drug_db[
            (self.drug_db.indication == drug.indication) &
            (~self.drug_db.contraindication.isin(patient_profile))
        ][:3]