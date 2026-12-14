NLP Chatbot README
 · MD
NLP Chatbot

An intent-based chatbot built with Python and classical NLP. It reads a user's message, predicts the intent behind it with a trained machine learning model, and replies with a matching response defined in intents.json.

How it works
Intents: intents.json defines each intent with example user phrases and possible responses.
Training: the example phrases are converted to numerical features with a text vectorizer, and a classifier is trained to map a phrase to its intent.
Saved artifacts: the trained vectorizer and model are saved as vectorizer.pkl and model.pkl.
Chat: at runtime, the user's message is vectorized, the model predicts the intent, and the app returns a response for that intent.
<!-- Edit the steps above if your pipeline differs (for example, if you use a different vectorizer, classifier or a fallback for low-confidence predictions). -->
Project structure
.
├── .devcontainer/       # Dev container configuration
├── app.py               # Chat application / user interface
├── chatbot_model.py     # Model training and prediction logic
├── intents.json         # Intents: patterns and responses
├── model.pkl            # Trained intent classifier
├── vectorizer.pkl       # Fitted text vectorizer
├── requirements.txt     # Python dependencies
└── .gitignore
Tech stack

Python, scikit-learn, NLP (text vectorization and classification)


Getting started
bash
# Clone the repository
git clone https://github.com/palakbaisla/NLP-Chatbot.git
cd NLP-Chatbot

# Install dependencies
pip install -r requirements.txt

# Run the app

Customizing the chatbot

To teach the bot new topics, add an entry to intents.json with example phrases and responses, then retrain the model with chatbot_model.py so that model.pkl and vectorizer.pkl are regenerated.


Possible improvements
Add a fallback reply when the model's confidence is low
Replace TF-IDF features with sentence embeddings (for example SBERT) for better handling of paraphrases
Add conversation context so the bot can handle follow-up questions
Evaluate accuracy on a held-out test set and report it here
Author

Palak Baisla: GitHub · LinkedIn
