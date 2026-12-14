# NLP Chatbot (Greetbot)

A small intent-based chatbot built with Streamlit and classic machine-learning tools. It classifies each message into one of the intents in `intents.json`, then displays a randomly selected response for that intent. It is a learning project, not a generative AI assistant.

![Chatbot processing flow](docs/overview.svg)

## How it works

1. `intents.json` provides example phrases and response options for each intent.
2. `CountVectorizer` turns the message into word-count features.
3. A `LogisticRegression` classifier predicts an intent tag.
4. The app chooses one of that intent's responses and displays it in the chat.

The included data covers greetings, goodbyes, thanks, name, and help. Since the model only knows these examples and has no conversation memory, it may give an unexpected reply to unfamiliar messages.

## Run locally

Requires Python 3. Install dependencies and start Streamlit:

```bash
git clone https://github.com/palakbaisla/NLP-Chatbot.git
cd NLP-Chatbot
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Retrain the model

The repository includes `model.pkl` and `vectorizer.pkl`. To regenerate them from the examples in `intents.json`, run:

```bash
python chatbot_model.py
```

Add examples and response options under an intent in `intents.json` before retraining. Keep the tags consistent and make sure each intent has at least one pattern and response.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit chat interface and prediction flow |
| `chatbot_model.py` | Trains and saves the vectorizer and classifier |
| `intents.json` | Intent tags, example phrases, and responses |
| `vectorizer.pkl`, `model.pkl` | Pre-trained model artifacts |
| `requirements.txt` | Python dependencies |

## Technology

Python, Streamlit, scikit-learn, `CountVectorizer`, and logistic regression.
