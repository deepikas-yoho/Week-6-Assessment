"""Task 1 - Embeddings and cosine similarity."""
import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

load_dotenv()
pd.set_option("display.width", 200)

SENTENCES = [
    "The doctor examined the patient in the hospital.",          # 0
    "A physician checked the sick person at the clinic.",        # 1  (no shared content words with 0)
    "I forgot my password and cannot log in.",                   # 2
    "How do I reset my account credentials?",                    # 3
    "The football team won the championship last night.",        # 4
    "Our squad took the title in yesterday's final.",            # 5
    "Fresh vegetables are essential for a healthy diet.",        # 6
    "Eating greens daily keeps you in good shape.",              # 7
    "The stock market fell sharply on Monday.",                  # 8
    "Share prices dropped heavily at the start of the week.",    # 9
]

# ---------------------------------------------------------------- 1. local vs API
print("=== 1. Local vs API embeddings ===")
t0 = time.perf_counter()
local = SentenceTransformer("all-MiniLM-L6-v2")
print(f"Local model load time: {time.perf_counter() - t0:.2f}s (one-off)")
local.encode(SENTENCES[:2])  # warm-up
t0 = time.perf_counter()
E = local.encode(SENTENCES)
t_local = time.perf_counter() - t0
print(f"Local  all-MiniLM-L6-v2      dims={E.shape[1]}  time={t_local * 1000:.1f} ms")

if os.getenv("OPENAI_API_KEY"):
    from openai import OpenAI
    t0 = time.perf_counter()
    r = OpenAI().embeddings.create(model="text-embedding-3-small", input=SENTENCES)
    t_api = time.perf_counter() - t0
    E_api = np.array([d.embedding for d in r.data])
    print(f"API    text-embedding-3-small dims={E_api.shape[1]}  time={t_api * 1000:.1f} ms")
else:
    print("API    skipped (set OPENAI_API_KEY in .env)")


# ---------------------------------------------------------------- 2. cosine from scratch
def cosine_similarity(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity undefined for a zero vector")
    return float(np.dot(a, b) / (na * nb))


print("\n=== 2. cosine_similarity (mine vs scikit-learn) ===")
tests = [([1, 2, 3], [2, 4, 6], 1.0), ([1, 0], [0, 1], 0.0), ([1, 0], [-1, 0], -1.0)]
parts = []
for a, b, expected in tests:
    mine = round(cosine_similarity(a, b), 6) + 0.0
    sk = round(float(sk_cosine([a], [b])[0, 0]), 6) + 0.0
    assert mine == expected == sk, (a, b, mine, sk)
    parts.append(f"{a} vs {b} -> {mine}")
print(" | ".join(parts))

# ---------------------------------------------------------------- 3. matrix + top pairs
print("\n=== 3. Similarity matrix ===")
S = sk_cosine(E)
print(pd.DataFrame(S, index=range(10), columns=range(10)).round(2))

pairs = sorted(((S[i, j], i, j) for i in range(10) for j in range(i + 1, 10)), reverse=True)
print("\nTop 3 pairs:")
for s, i, j in pairs[:3]:
    print(f"  {s:.3f}  [{i}] {SENTENCES[i]}  <->  [{j}] {SENTENCES[j]}")


def content_words(s):
    return {w.strip(".,?!'").lower() for w in s.split()} - ENGLISH_STOP_WORDS


no_overlap = [(s, i, j) for s, i, j in pairs if not content_words(SENTENCES[i]) & content_words(SENTENCES[j])]
s, i, j = no_overlap[0]
print(f"\nNo common (content) words but high similarity: {s:.3f}\n  {SENTENCES[i]}\n  {SENTENCES[j]}")

# ---------------------------------------------------------------- 4. use cases
print("\n=== 4a. Semantic search ===")
DOCS = [
    "Employees get 24 days of paid annual leave per year.",
    "Submit your expense report within 30 days of travel.",
    "The VPN must be used when working from a public network.",
    "Laptops are replaced every three years.",
    "Sick leave requires a medical certificate after two days.",
    "Passwords must be at least 12 characters long.",
    "Remote work is allowed up to three days a week.",
    "Meals during business trips are reimbursed up to 50 USD per day.",
]
D = local.encode(DOCS)
for q in ["How many vacation days do I have?", "Can I work from home?", "What is the password rule?"]:
    sims = sk_cosine(local.encode([q]), D)[0]
    best = np.argsort(-sims)[:2]
    print(f"Q: {q}")
    for b in best:
        print(f"   {sims[b]:.3f}  {DOCS[b]}")

print("\n=== 4b. Duplicate detection (threshold 0.75) ===")
TICKETS = [
    "My internet connection keeps dropping.", "WiFi disconnects every few minutes.",
    "I want a refund for my last order.", "Please give my money back for the order I made.",
    "The app crashes when I open settings.", "Settings page makes the application crash.",
    "How do I change my email address?", "What are your opening hours?",
]
T = local.encode(TICKETS)
TS = sk_cosine(T)
THRESHOLD = 0.75
for i in range(len(TICKETS)):
    for j in range(i + 1, len(TICKETS)):
        if TS[i, j] >= THRESHOLD:
            print(f"  DUPLICATE {TS[i, j]:.2f}: '{TICKETS[i]}' ~ '{TICKETS[j]}'")

print("\n=== 4c. K-Means clustering (k=3) with named clusters ===")
HEADLINES = {
    "Sports": ["The striker scored twice in the final.", "The coach resigned after the defeat.",
               "She won gold in the 100m sprint.", "The tournament starts next weekend."],
    "Technology": ["The new smartphone has a faster chip.", "Developers released a major software update.",
                   "The startup launched an AI assistant.", "A new laptop with longer battery life was announced."],
    "Food": ["The bakery sells fresh sourdough bread.", "This pasta recipe takes ten minutes.",
             "The restaurant serves authentic dosa.", "Add chili and garlic to the curry."],
}
texts = [t for v in HEADLINES.values() for t in v]
truth = [k for k, v in HEADLINES.items() for _ in v]
H = local.encode(texts)
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(H)
for c in range(3):
    members = [i for i, l in enumerate(km.labels_) if l == c]
    name = pd.Series([truth[i] for i in members]).mode()[0]      # name = majority true topic
    centre = members[int(np.argmax(sk_cosine(H[members], km.cluster_centers_[c:c + 1])[:, 0]))]
    print(f"Cluster {c} = '{name}'  (representative: '{texts[centre]}')")
    for i in members:
        print("    -", texts[i])

# ---------------------------------------------------------------- 5. local vs API
print("\n=== 5. Local vs API model ===")
print("1. Local (MiniLM): free, private, no network, low latency - good for sensitive documents and high volume.")
print("2. API (text-embedding-3-small): higher quality, multilingual, no GPU/RAM to manage - but per-token cost and data leaves the company.")
print("3. Dimensions differ (384 vs 1536): bigger vectors mean more storage and slower search; changing model means re-embedding everything.")
print("4. Choice: start local for policy documents (private, cheap); move to an API model only if evaluation shows a clear quality gain.")
