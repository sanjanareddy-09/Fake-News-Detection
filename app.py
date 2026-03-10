from flask import Flask, render_template, request
import pickle
import re
import numpy as np

# Initialize Flask App
app = Flask(__name__)

# Load trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA]', '', text)
    return text


# Home Route
@app.route('/')
def home():
    return render_template('index.html')


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    news_text = request.form['news']

    # Check empty input
    if news_text.strip() == "":
        return render_template('index.html',
                               prediction="Please enter some news text",
                               confidence=0)

    # Clean the text
    cleaned = clean_text(news_text)

    # Convert to vector
    vector_input = vectorizer.transform([cleaned])

    # If text contains no known vocabulary words
    if vector_input.nnz == 0:
        return render_template('index.html',
                               prediction="UNKNOWN DATA",
                               confidence=0)

    # Predict normally
    prediction = model.predict(vector_input)[0]

    # Get probability
    probabilities = model.predict_proba(vector_input)
    confidence = round(np.max(probabilities) * 100, 2)

    return render_template('index.html',
                           prediction=prediction,
                           confidence=confidence)


# Run the app
if __name__ == '__main__':
    app.run(debug=True)