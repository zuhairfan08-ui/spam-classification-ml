# app.py
from flask import Flask, request, jsonify, render_template
import pickle
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ✅ Create app FIRST
app = Flask(__name__)

# ✅ Load model files
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# ✅ NLP setup
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ✅ Clean function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

# ✅ HOME PAGE (HTML)
@app.route('/')
def home():
    return render_template('index.html')

# ✅ WEB FORM PREDICTION
@app.route('/predict_web', methods=['POST'])
def predict_web():
    message = request.form['message']
    cleaned = clean_text(message)
    vect = tfidf.transform([cleaned])
    pred = model.predict(vect)
    label = le.inverse_transform(pred)[0]

    return render_template('index.html', prediction=label, message=message)

# ✅ API (JSON)
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    message = data.get('message', '')
    cleaned = clean_text(message)
    vect = tfidf.transform([cleaned])
    pred = model.predict(vect)
    label = le.inverse_transform(pred)[0]

    return jsonify({'message': message, 'prediction': label})

# ✅ RUN
if __name__ == '__main__':
    app.run(debug=True)