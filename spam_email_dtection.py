
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Simple Data
data = {
    'text': [
        'Call me when you are free',
        'congratulations! You won a free iphone',
        'can we meet tomorrow for the project',
        'Urgent claim your reward now'
     
    ],
    'label': [0, 1, 0, 1]  # 0 = Normal Email, 1 = Spam
}
df = pd.DataFrame(data)

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.25, random_state=42)

# 3. Convert Text to Numbers
cv = CountVectorizer()
X_train_cv = cv.fit_transform(X_train)

# 4. Train Model
model = MultinomialNB()
model.fit(X_train_cv, y_train)

# 5. Predict Input
print("--- Spam Detector Terminal ---")
while True:
    user_msg = input("\nEnter message (or type 'exit'): ")
    if user_msg.lower() == 'exit':
        break
    msg_cv = cv.transform([user_msg])
    prediction = model.predict(msg_cv)

    if prediction[0] == 1:
        print("🚨 Result: SPAM")
    else:
        print("✅ Result: SAFE (HAM)")