import os
import re
import pickle
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================
# Configuration
# ==========================
MODEL = "spam_model.keras"
TOKENIZER_FILE = "tokenizer.pkl"

MAX_WORDS = 5000
MAX_LEN = 50


# ==========================
# Clean Text
# ==========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ==========================
# Train Model
# ==========================
def train_model():

    print("Training Model...")

    # Load dataset
    df = pd.read_csv("spam.csv", encoding="latin-1")

    # Keep only required columns
    df = df[['v1', 'v2']]
    df.columns = ['label', 'text']

    # Convert labels
    df['label'] = df['label'].map({
        'ham': 0,
        'spam': 1
    })

    # Clean text
    df['text'] = df['text'].apply(clean_text)

    # Tokenizer
    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(df['text'])

    sequences = tokenizer.texts_to_sequences(df['text'])

    X = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding='post'
    )

    y = df['label'].values

    # Save tokenizer
    with open(TOKENIZER_FILE, "wb") as f:
        pickle.dump(tokenizer, f)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Build model
    model = Sequential()

    model.add(
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=128,
            input_length=MAX_LEN
        )
    )

    model.add(SimpleRNN(128))

    model.add(Dense(32, activation='relu'))

    model.add(Dense(1, activation='sigmoid'))

    # Compile
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Train
    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2
    )

    # Save model
    model.save(MODEL)

    print("Model Saved Successfully!")

    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test)

    print("\nAccuracy:", accuracy * 100)

    predictions = (model.predict(X_test) > 0.5).astype(int)

    print("\nClassification Report\n")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix\n")
    print(confusion_matrix(y_test, predictions))


# ==========================
# Prediction Function
# ==========================
def predict_spam(message):

    with open(TOKENIZER_FILE, "rb") as f:
        tokenizer = pickle.load(f)

    model = load_model(MODEL)

    message = clean_text(message)

    sequence = tokenizer.texts_to_sequences([message])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding='post'
    )

    prediction = model.predict(padded, verbose=0)[0][0]

    if prediction > 0.5:
        return "Spam", prediction
    else:
        return "Ham", prediction


# ==========================
# Train only once
# ==========================
if not os.path.exists(MODEL) or not os.path.exists(TOKENIZER_FILE):
    train_model()


# ==========================
# Streamlit UI
# ==========================
st.title("📩 SMS Spam Detection using Simple RNN")

st.write("Enter an SMS message below.")

message = st.text_area("Message")

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        prediction, probability = predict_spam(message)

        st.success(f"Prediction : {prediction}")

        st.write(f"Probability : {probability:.4f}")