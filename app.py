# app.py
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_cors import CORS
from file_processor import extract_text
from werkzeug.utils import secure_filename

import os
import json
import numpy as np
from datetime import datetime
import traceback

# --- Import core assistant modules ---
# Assuming these files are in the same directory
from embedder import Embedder
from retriever import Retriever
from user_profile import load_profile, save_profile
from model_adapter import generate_with_llama
from drift import detect_drift, mean_embedding
from trainer import fine_tune_embedder

# --- Flask App Configuration ---
app = Flask(__name__)
# IMPORTANT: Use a random, secure key in a real app
app.config['SECRET_KEY'] = 'a-super-secret-key-that-is-not-for-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(os.path.abspath(os.path.dirname(__file__)), 'site.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)
CORS(app)
UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --- Flask-Login Configuration ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'info'

# --- Database Models ---
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    # legacy relation kept for compatibility; new conv/message models below
    chat_history = db.relationship('ChatEntry', backref='author', lazy='dynamic')

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.email}>'

class ChatEntry(db.Model):
    # legacy single-table chat entries (kept for backwards compatibility)
    id = db.Column(db.Integer, primary_key=True)
    query = db.Column(db.String(500), nullable=False)
    response = db.Column(db.String(2000), nullable=False)
    timestamp = db.Column(db.DateTime, index=True, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))

class Conversation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), default="New Chat")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    messages = db.relationship('Message', backref='conversation', lazy='dynamic', cascade="all, delete-orphan")

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    speaker = db.Column(db.String(10), nullable=False)  # 'user' or 'assistant'
    text = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversation.id'), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# --- Helpers for per-user storage (embeddings + history) ---
USER_DATA_DIR = os.path.join(os.path.abspath(os.path.dirname(__file__)), "user_data")

def ensure_user_dir(user_id):
    p = os.path.join(USER_DATA_DIR, str(user_id))
    os.makedirs(p, exist_ok=True)
    return p

def user_history_path(user_id):
    return os.path.join(ensure_user_dir(user_id), "history.json")

def user_embeddings_path(user_id):
    return os.path.join(ensure_user_dir(user_id), "embeddings.npy")

def append_user_history(user_id, entry):
    p = user_history_path(user_id)
    data = []
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except Exception:
                data = []
    data.append(entry)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_user_history(user_id):
    p = user_history_path(user_id)
    if not os.path.exists(p):
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def append_user_embedding(user_id, emb_vec):
    p = user_embeddings_path(user_id)
    if os.path.exists(p):
        arr = np.load(p)
        arr = np.vstack([arr, emb_vec])
    else:
        arr = np.array([emb_vec])
    np.save(p, arr)

def load_user_embeddings(user_id):
    p = user_embeddings_path(user_id)
    if os.path.exists(p):
        return np.load(p)
    return np.empty((0,))  # empty

# --- Core Assistant Logic Functions ---
def make_prompt(query, context_passages, profile, chat_history_messages):
    system = "You are an assistant specialized in Computer Science and coding. Answer concisely and accurately. Use the context when relevant."
    persona = ""
    if profile.get("name"):
        persona += f"User: {profile['name']}\n"
    if profile.get("expertise_keywords"):
        persona += "User expertise: " + ", ".join(profile["expertise_keywords"]) + "\n"
    persona += "Preferred style: " + profile.get("preferred_style","concise") + "\n"
    
    is_conversational_query = any(word in query.lower() for word in ["last question", "last answer", "previous question", "previous answer", "what was that"])
    
    from embedder import Embedder
    temp_embedder = Embedder()
    
    context = ""
    MAX_CONTEXT_TOKENS = 300
    current_tokens = 0
    
    if not is_conversational_query:
        for i, p in enumerate(context_passages):
            passage_text = f"[{i+1}] (score={p.get('score',0):.3f}) {p.get('title','')}\n{p.get('text','')}\nSource: {p.get('url','')}\n\n"
            try:
                passage_tokens = len(temp_embedder.model.tokenize(passage_text)['input_ids'])
            except Exception:
                passage_tokens = len(passage_text.split())
            
            if current_tokens + passage_tokens > MAX_CONTEXT_TOKENS:
                break
            
            context += passage_text
            current_tokens += passage_tokens
        
        context = "\n\n--- Retrieved passages ---\n" + context

    history_string = ""
    if chat_history_messages:
        history_string = "\n\n--- Conversation History ---\n"
        # include last 2 messages (user+assistant pairs)
        last_msgs = chat_history_messages[-6:]  # more defensive
        for m in last_msgs:
            prefix = "User:" if m['speaker']=='user' else "Assistant:"
            history_string += f"{prefix} {m['text']}\n"

    prompt = f"{system}\n{persona}\n{history_string}\nGiven the query: {query}\nUse the retrieved context to answer. If context is insufficient, be honest and give pointers."

    if not is_conversational_query:
        prompt = prompt + "\n\n" + context
    
    return prompt

def re_train_for_user(user_id, embedder_instance, training_examples):
    """
    Fine-tune only on this user's training examples.
    training_examples: list of dicts {"query":..., "positive":...}
    """
    if not training_examples:
        return False, "No training examples available."

    try:
        # trainer.fine_tune_embedder expects a SentenceTransformer model object (embedder.model)
        print(f"[retrain] starting fine-tune for user {user_id} with {len(training_examples)} examples")
        output_path = os.path.join(ensure_user_dir(user_id), "fine_tuned_embedder")
        fine_tune_embedder(embedder_instance.model, training_examples, epochs=1, output_path=output_path)
        return True, f"Fine-tuned user embedder saved to {output_path}"
    except Exception as e:
        return False, str(e)

# --- New API Endpoints (Conversations / Messages) ---
@app.route('/api/conversations', methods=['GET'])
@login_required
def list_conversations():
    convs = Conversation.query.filter_by(user_id=current_user.id).order_by(Conversation.created_at.desc()).all()
    out = []
    for c in convs:
        last_msg = c.messages.order_by(Message.timestamp.desc()).first()
        out.append({
            "id": c.id,
            "title": c.title,
            "created_at": c.created_at.isoformat(),
            "last_message": last_msg.text if last_msg else "",
            "last_timestamp": last_msg.timestamp.isoformat() if last_msg else c.created_at.isoformat()
        })
    return jsonify(out)

@app.route('/api/upload', methods=['POST'])
@login_required
def upload_file():

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    filename = secure_filename(file.filename)

    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(file_path)

    try:

        extracted_text = extract_text(file_path)

        if not extracted_text:
            return jsonify({"error": "Text extraction failed"}), 400

        return jsonify({
            "message": "File processed successfully",
            "text": extracted_text[:500]
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    
@app.route('/api/conversations/<int:conv_id>', methods=['DELETE'])
@login_required
def delete_conversation(conv_id):
    """
    Deletes a conversation and all its messages.
    Only the owner of the conversation can delete it.
    """

    conv = Conversation.query.filter_by(
        id=conv_id,
        user_id=current_user.id
    ).first()

    if not conv:
        return jsonify({"error": "Conversation not found"}), 404

    try:
        db.session.delete(conv)
        db.session.commit()
        return jsonify({"message": "Conversation deleted successfully"}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({"error": str(e)}), 500

@app.route('/api/new_chat', methods=['POST'])
@login_required
def create_new_chat():
    data = request.get_json() or {}
    title = data.get("title", "New Chat")
    conv = Conversation(title=title, user_id=current_user.id)
    db.session.add(conv)
    db.session.commit()
    return jsonify({"id": conv.id, "title": conv.title})

@app.route('/api/conversations/<int:conv_id>', methods=['GET'])
@login_required
def get_conversation(conv_id):
    conv = Conversation.query.filter_by(id=conv_id, user_id=current_user.id).first()
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404
    msgs = conv.messages.order_by(Message.timestamp.asc()).all()
    out = [{"id": m.id, "speaker": m.speaker, "text": m.text, "timestamp": m.timestamp.isoformat()} for m in msgs]
    return jsonify({"id": conv.id, "title": conv.title, "messages": out})

@app.route('/api/conversations/<int:conv_id>/message', methods=['POST'])
@login_required
def post_message(conv_id):
    """
    POST body: { "query": "text" }
    This endpoint:
      - saves the user message to Message
      - retrieves relevant passages
      - generates assistant answer
      - saves assistant message
      - updates per-user embeddings/history and runs drift detection; if drift detected, triggers a per-user fine-tune
    """
    data = request.get_json() or {}
    user_query = data.get("query")
    # limit query size to avoid exceeding LLM context
    
    if not user_query:
        return jsonify({"error": "No query provided"}), 400
    
    # CLEAN OCR text
    user_query = user_query.replace("\n", " ")
    user_query = user_query.replace("*", " ")
    user_query = user_query.strip()

    # smarter truncation (keep meaningful part)
    if len(user_query) > 500:
        user_query = user_query[:500].rsplit(" ", 1)[0]

    conv = Conversation.query.filter_by(id=conv_id, user_id=current_user.id).first()
    if not conv:
        return jsonify({"error": "Conversation not found"}), 404

    # 1) save user message
    user_msg = Message(speaker="user", text=user_query, conversation=conv)
    db.session.add(user_msg)
    db.session.commit()

    # 2) retrieval & embed
    try:
        embedder = Embedder()
        retriever = Retriever(embedder)
        profile = load_profile()
        # fetch conversation messages to provide history context
        msgs = conv.messages.order_by(Message.timestamp.asc()).all()
        history_for_prompt = [{"speaker": m.speaker, "text": m.text} for m in msgs]

        passages = retriever.retrieve(user_query, top_k_passages=5)
        
        # 3) build prompt and generate answer
        # ALWAYS use prompt (even if no passages)
        prompt = make_prompt(user_query, passages or [], profile, history_for_prompt)

        try:
            answer = generate_with_llama(
            prompt,
            model_path="mistral-7b-instruct-v0.2.Q4_K_M.gguf"
        )
        except Exception as e:
            print("LLM Error:", e)
            answer = "Sorry, I could not generate a response."

        # 4) save assistant message
        assistant_msg = Message(speaker="assistant", text=answer, conversation=conv)
        db.session.add(assistant_msg)
        db.session.commit()

        # 5) record top passage for training pairs (if available)
        top_passage = None
        if passages:
            top_passage = passages[0]
            hist_entry = {
                "query": user_query,
                "top_passage": {
                    "text": top_passage.get("text",""),
                    "title": top_passage.get("title",""),
                    "url": top_passage.get("url","")
                },
                "timestamp": datetime.utcnow().isoformat()
            }
            append_user_history(current_user.id, hist_entry)

        # 6) compute embeddings and append to per-user embedding store
        try:
            q_emb = embedder.embed([user_query])[0]  # (d,)
            append_user_embedding(current_user.id, q_emb)
        except Exception as e:
            # non-fatal; continue
            print("Embedding error:", e)

        # 7) RUN drift detection for this user (compare baseline vs recent mean)
        try:
            user_embs = load_user_embeddings(current_user.id)
            # require at least some historical embeddings
            drift_flag = False
            drift_score = 1.0
            if isinstance(user_embs, np.ndarray) and user_embs.shape[0] >= 6:
                # baseline = mean of all previous excluding last N
                N_RECENT = 5
                baseline_emb = np.mean(user_embs[:-N_RECENT], axis=0) if user_embs.shape[0] > N_RECENT else np.mean(user_embs, axis=0)
                recent_emb = np.mean(user_embs[-N_RECENT:], axis=0)
                drift_flag, drift_score = detect_drift(baseline_emb, recent_emb, threshold=0.85)

                if drift_flag:
                    # build training examples from user history: pair query -> top_passage.text
                    hist = load_user_history(current_user.id)
                    training_examples = []
                    for h in hist[-200:]:  # limit size for safety
                        tp = h.get("top_passage", {})
                        txt = tp.get("text","")
                        if txt:
                            training_examples.append({"query": h.get("query",""), "positive": txt})
                    # call fine-tune on this user's embedder.model (note: this triggers training in-process)
                    ok, msg = re_train_for_user(current_user.id, embedder, training_examples)
                    print("[drift] retrain result:", ok, msg)
        except Exception as e:
            print("Drift detection error:", e)

        return jsonify({"answer": answer, "drift": {"flag": bool(drift_flag), "score": float(drift_score)}})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# Backwards-compatible old single-endpoint kept (calls into conv  default)
@app.route('/api/chat', methods=['POST'])
@login_required
def chat_api_old():
    # convenience: if client doesn't manage conversations, auto-create/choose latest
    data = request.get_json() or {}
    user_query = data.get('query')
    if not user_query:
        return jsonify({"error": "No query provided"}), 400

    # get or create latest conversation
    conv = Conversation.query.filter_by(user_id=current_user.id).order_by(Conversation.created_at.desc()).first()
    if not conv:
        conv = Conversation(title="Auto-created", user_id=current_user.id)
        db.session.add(conv)
        db.session.commit()

    # forward to message endpoint
    return post_message(conv.id)

# --- Routes for Authentication / UI ---
@app.route('/')
def home():
    if current_user.is_authenticated:
        return redirect(url_for('chat'))
    return redirect(url_for('login'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('chat'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        user = User.query.filter_by(email=email).first()
        if user:
            flash('Email address already exists.')
            return redirect(url_for('signup'))

        new_user = User(email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Account created successfully! Please log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('chat'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('chat'))
        else:
            flash('Invalid email or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# --- UI Core Route updated to show conversation sidebar by default ---
@app.route('/chat')
@login_required
def chat():
    # For the initial render we can pass nothing; the JS will fetch conversation list and first conversation.
    return render_template('chat.html')

@app.route('/profile')
@login_required
def profile():
    return render_template('profile.html', user=current_user)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
