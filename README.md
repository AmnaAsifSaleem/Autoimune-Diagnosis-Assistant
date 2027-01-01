# Autoimmune Diagnosis Assistant

A student project in Python and Streamlit. You answer questions about symptoms, and the app suggests possible autoimmune conditions.

**This is not a medical tool.** It has not been checked by doctors. Please see a doctor about any real symptoms.

## How it works

1. Two scikit-learn models, a random forest and a small neural network, look at the symptoms you pick.
2. A set of rules built from the dataset checks the result.
3. The app shows information about treatments and the type of specialist to see.

You can answer questions step by step or choose from the full symptom list.

## What is in it

- `app.py`: the Streamlit app
- `model_training.py`: trains the two models
- `utils/`: rules, treatment lookup, specialist lookup and safety checks

Everything is inside the `Ai MedicalDiagnoseSystem` folder.

## Before you run it

The dataset and the trained models are **not in this repository**, so the app will not start from a fresh copy. You need the symptom dataset in `data/raw`, the medical CSV files in `data/medical`, and the trained models in `models`.

Main packages: `streamlit`, `streamlit-option-menu`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `tqdm`.
