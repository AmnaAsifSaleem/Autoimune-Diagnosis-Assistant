import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/Final_Augmented_dataset_Diseases_and_Symptoms.csv")

# Extract first column and remove duplicates
unique_diseases = df.iloc[:, 0].drop_duplicates().reset_index(drop=True)

# Save to new file
unique_diseases.to_csv("data/processed/unique_diseases.csv", index=False, header=["Disease"])
# Keep only the first occurrence of each disease
dedup_df = df.drop_duplicates(subset=[df.columns[0]], keep='first')
dedup_df.to_csv("data/processed/deduplicated_dataset.csv", index=False)
# Group by disease and calculate mean of symptoms
grouped_df = df.groupby(df.columns[0]).mean().reset_index()
grouped_df.to_csv("data/processed/grouped_dataset.csv", index=False)