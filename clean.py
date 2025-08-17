# ===========================
# Step 1: Load & Clean Dataset
# ===========================
import pandas as pd
import re

# Load dataset (spam.csv in same folder)
data = pd.read_csv("spam.csv", encoding='ISO-8859-1')

# Keep only useful columns (v1=label, v2=message)
data = data[['v1', 'v2']]
data = data.rename(columns={'v1': 'label', 'v2': 'message'})

# Map labels: ham=0, spam=1
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Text cleaning function
def clean_text(text):
    text = str(text).lower()                        # lowercase
    text = re.sub(r"http\S+|www\S+", " url ", text) # replace links
    text = re.sub(r"\d+", " number ", text)         # replace numbers
    text = re.sub(r"[^a-z\s]", " ", text)           # remove special chars
    text = re.sub(r"\s+", " ", text).strip()        # remove extra spaces
    return text

# Apply cleaning
data['message'] = data['message'].apply(clean_text)

print("Dataset cleaned successfully!")
print(data.head())
