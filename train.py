import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df=pd.read_csv("news.csv")

def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-zA]','',text)
    return text
df['text']=df['text'].apply(clean_text)
x=df['text']
y=df['label']
vectorizer=TfidfVectorizer()
x=vectorizer.fit_transform(x)
X_train,X_test,y_train,y_test=train_test_split(x, y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(X_train,y_train)
pred=model.predict(X_test)
print("Accuracy:",accuracy_score(y_test, pred))
pickle.dump(model,open("model.pkl","wb"))
pickle.dump(vectorizer,open("vectorizer.pkl","wb"))
print("Model saved Successfully")