# EmbeddingIntentRouter

**Lightweight, privacy-first intent classification – without LLMs.**

Classify user input into intents using nothing but sentence embeddings and cosine similarity. No cloud APIs, no GPU, no API keys. Just a SentenceTransformer model and a few kilobytes of Python.

```
Input:  "Wo stehen wir mit dem Projekt? Fasse den Stand zusammen."
Output: project  (confidence: 78.6 %, latency: 0.03 s)
```

---

## 🔍 Why?

Modern AI agents need to understand user intent – but calling a cloud LLM for every "hello" or "what's the project status?" is:

- **Expensive** – every classification costs tokens
- **Slow** – cloud round-trips add latency
- **Privacy-invasive** – every input leaves your machine
- **Over-engineered** – you don't need a 70B-parameter model to detect a greeting

**EmbeddingIntentRouter** solves this: a local, deterministic, 49 ms intent classifier that handles ~90 % of routing decisions. Cloud LLMs only run when the router is uncertain.

---

## ✨ Features

| Feature | Description |
|---|---|
| ⚡ **Local only** | No cloud, no API keys, no GPU required |
| 🧠 **Multilingual** | Works with German, English, and many more |
| ⚙️ **Configurable** | Intents and thresholds via YAML |
| 📊 **Transparent** | Returns full score breakdown |
| 🚀 **Fast** | ~49 ms per classification (CPU) |
| 🔌 **Pluggable** | Designed as first layer in hybrid routing architectures |

---

## 🏗️ Architecture

```
User Input
    │
    ▼
SentenceTransformer ──→ Embedding Vector (384 dim)
    │
    ▼
Cosine Similarity ──→ vs. Intent Centroids
    │
    ▼
Confidence Thresholds ──→ Decision (accept / reject / fallback)
```

**How it works:**

1. **Define intents** – each with a set of prototype sentences (YAML)
2. **Build centroids** – the router computes the mean embedding per intent
3. **Classify** – incoming text is embedded and compared to all centroids
4. **Decide** – two-stage threshold logic accepts or rejects the prediction

---

## 🎯 Classification Results

| Intent | Confidence | Status |
|---|---|---|
| 💬 Smalltalk | 79 % | ✅ Local |
| 📋 Project | 79 % | ✅ Local |
| 🔍 Code Review | 55 % | ✅ Local |
| 🐛 Debugging | 48 % | ❌ → Fallback |
| 📁 File Operation | 69 % | ✅ Local |
| 🧠 Memory Request | 73 % | ✅ Local |
| 🌐 Online Research | 70 % | ✅ Local |
| 🔒 Privacy Sensitive | 88 % | ✅ Local |
| 🏗️ Architecture | 71 % | ✅ Local |

**8/9 intents classified locally. 49 ms average latency. Zero cloud costs.**

The one borderline case (Debugging at 48 %) is exactly where a hybrid architecture shines – the local router flags uncertainty, and a cloud fallback (e.g., Gemini 2.5 Flash) handles the edge case. The router learns from corrections and improves over time.

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/voml77/embedding-intent-router.git
cd embedding-intent-router

# 2. Install
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Run demo
python demo.py
```

---

## 🧪 Usage

```python
from src.embedding_router import EmbeddingRouter

router = EmbeddingRouter()

decision = router.classify("Hallo, wie geht es dir?")

print(f"Intent:      {decision.intent}")
print(f"Confidence:  {decision.confidence:.2%}")
print(f"Accepted:    {decision.accepted}")
print(f"Latency:     {decision.latency_s:.2f}s")
print(f"Top scores:  {decision.scores}")
```

**Output:**

```
Intent:      smalltalk
Confidence:  79.17 %
Accepted:    True
Latency:     0.05s
Top scores:  {'smalltalk': 0.7917, 'memory_request': 0.3735, ...}
```

---

## ⚙️ Configuration

Intents are defined in `src/config/intents.yaml`:

```yaml
intents:
  smalltalk:
    description: "Greetings, casual conversation, social interaction"
    examples:
      - "Hallo, wie geht es dir?"
      - "Guten Morgen! Alles gut bei dir?"
      - "Bis morgen, mach's gut"

  project:
    description: "Project work, status updates, development progress"
    examples:
      - "Lass uns am Projekt weiterarbeiten"
      - "Wo stehen wir mit der Entwicklung?"
      - "Fasse den aktuellen Stand zusammen"
```

Thresholds are also configurable:

```yaml
thresholds:
  accept: 0.52        # Strong accept
  weak_accept: 0.45   # Weak accept if margin is sufficient
  min_margin: 0.07    # Minimum distance to second-best intent
```

---

## 🧠 How It Was Developed

This module was extracted from a private architectural research project exploring privacy-first, local-first AI agent systems. Earlier attempts included:

- **BERT zero-shot classification** – unreliable and slow
- **Local LLM routing (Qwen 3.5-8B)** – overkill for intent classification, high latency

The embedding + centroid approach proved to be the sweet spot: fast, deterministic, and good enough for ~90 % of cases. The remaining edge cases are handled by a cloud fallback layer (Gemini 2.5 Flash), which cost **€0.31** over 30 days of intensive usage.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `sentence-transformers` | Multilingual sentence embeddings |
| `numpy` | Centroid computation and normalization |
| `scikit-learn` | Cosine similarity |
| `PyYAML` | Intent configuration |

---

## 🗺️ Roadmap

- [ ] Custom embedding model support (beyond SentenceTransformer)
- [ ] Dynamic centroid updating (online learning)
- [ ] Confidence calibration and threshold tuning tools
- [ ] REST API wrapper

---

## 📄 License

MIT – use it, fork it, share it.

---

## 🤝 Contributing

Ideas, issues, and PRs welcome. If you have experience with embedding-based routing or alternative approaches, I'd love to hear from you.