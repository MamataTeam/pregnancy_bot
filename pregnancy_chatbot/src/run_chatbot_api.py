from flask import Flask, request, jsonify
from flask_cors import CORS
from chatbot_core import PregnancyChatbot
import os
import logging
import threading

# Disable flask logs
log = logging.getLogger('werkzeug')
log.disabled = True

app = Flask(__name__)
CORS(app)

# Model path
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "model",
    "llama-2-7b-chat.Q3_K_M.gguf"
)

MODEL_PATH = os.path.abspath(MODEL_PATH)

chatbot = None


# Load chatbot in background
def load_chatbot():

    global chatbot

    chatbot = PregnancyChatbot(model_path=MODEL_PATH)

    print("🚀 Chatbot Ready!")


threading.Thread(target=load_chatbot).start()


# CHAT ROUTE
@app.route("/chat", methods=["GET", "POST"])
def chat():
    global chatbot

    if chatbot is None:
        return jsonify({"response": "Chatbot still loading, please wait..."})

    if request.method == "GET":
        return jsonify({"response": "Use POST method to chat"})

    try:
        data = request.get_json()
        user_message = data.get("message", "")

        # ✅ LOG THE MESSAGE
        print("Received message from frontend:", user_message)

        if user_message == "":
            return jsonify({"response": "Please send message"})

        bot_response = chatbot.chat(user_message)

        # ✅ LOG THE RESPONSE
        print("Bot responding with:", bot_response)

        return jsonify({"response": bot_response})

    except Exception as e:
        print("API Error:", e)
        return jsonify({"response": "Error occurred"})

# HEALTH ROUTE
@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "chatbot_loaded": chatbot is not None
    })


# RUN
if __name__ == "__main__":

    print("🌐 Starting Flask Server...")

    app.run(
        host="0.0.0.0",
        port=5000,
        threaded=True
    )