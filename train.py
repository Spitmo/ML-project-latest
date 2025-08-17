# train.py
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# ---------------------------
# 1. Normalization Function
# ---------------------------
def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' URL ', s)        # replace URLs
    s = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', ' EMAIL ', s) # replace Emails
    s = re.sub(r'₹|\$', ' CURRENCY ', s)                    # replace currency symbols
    s = re.sub(r'\b\d+\b', ' NUMBER ', s)                   # replace numbers
    s = re.sub(r'\s+', ' ', s).strip()                      # clean spaces
    return s

# ---------------------------
# 2. Load spam.csv Dataset
# ---------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df[['v1','v2']].rename(columns={'v1':'label','v2':'message'})
df['label'] = df['label'].map({'ham':0, 'spam':1})

# ---------------------------
# 3. Advanced Custom Examples
# ---------------------------
advanced_examples = [
    (1, """Hey Rohan, hope you’re doing well! Members-only event next week —
    they’re giving away gadgets worth ₹50,000 for free to early sign-ups.
    I claimed mine here: http://exclusive-offers-now.com — register before it closes!"""),

    (1, """Your account has been flagged for unusual activity. To avoid restriction,
    please confirm your details at https://secure-update-login.co.in within 24 hours."""),

    (1, """We shortlisted you for a remote role paying ₹1,20,000/month. No interview required.
    Fast-track onboarding fee applies — pay here: https://hiring-fasttrack.win"""),

    (0, """Hey, sharing the notes from today’s meeting. Let me know if you want me to
    book the conference room for Monday. No urgency."""),

    (0, """Docs for tomorrow’s standup are on the company wiki: https://intranet.example.com/wiki
    Please review section 3.2 before 11 AM."""),
]

adv_df = pd.DataFrame(advanced_examples, columns=['label','message'])

# ---------------------------
# 4. Merge Datasets
# ---------------------------
df['message'] = df['message'].apply(normalize_text)
adv_df['message'] = adv_df['message'].apply(normalize_text)

full_df = pd.concat([df, adv_df], ignore_index=True).sample(frac=1.0, random_state=42)

print("Dataset size:", len(full_df))

# ---------------------------
# 5. Train/Test Split
# ---------------------------
X = full_df['message']
y = full_df['label']

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# 6. TF-IDF Vectorizer
# ---------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    min_df=2,
    max_df=0.95,
    stop_words='english',
    strip_accents='unicode',
    token_pattern=r'\b\w+\b'
)

X_train = vectorizer.fit_transform(X_train_text)
X_test  = vectorizer.transform(X_test_text)

# ---------------------------
# 7. Train Model
# ---------------------------
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# ---------------------------
# 8. Evaluate
# ---------------------------
y_pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------------------
# 9. Save Model + Vectorizer
# ---------------------------
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model & Vectorizer saved as spam_model.pkl and vectorizer.pkl")
