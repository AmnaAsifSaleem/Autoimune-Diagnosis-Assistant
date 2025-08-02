# utils/safety.py
import pandas as pd

class MedicalSafety:
    def __init__(self):
        self.contraindications = pd.read_csv("data/medical/contraindications.csv")
        
    def check_interactions(self, medications, conditions):
        dangerous = self.contraindications[
            self.contraindications['drug'].isin(medications) &
            self.contraindications['condition'].isin(conditions)
        ]
        return dangerous.to_dict('records')