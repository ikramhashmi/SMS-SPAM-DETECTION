# SMS Spam Detection

SMS Spam Detection is a Flask web app that classifies a message as spam or ham (not spam). Type a message into the form, and the app vectorizes it with the saved TF-IDF vectorizer and runs it through the saved trained classifier in models/spam_classifier.pkl, then shows the result on the page.

## Features

- Simple web form to paste in a message
- TF-IDF vectorizer and a trained spam classifier loaded from the models folder
- Instant Spam or Ham result in the browser

## Tech stack

- Python, Flask
- scikit-learn, joblib, NumPy, pandas
- HTML template in templates/index.html

## Setup

```bash
git clone https://github.com/ikramhashmi/SMS-SPAM-DETECTION.git
cd SMS-SPAM-DETECTION
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

Open http://localhost:5000 in your browser, paste a message, and submit it to see whether it is classified as Spam or Ham.
