"""Analysis pipeline: anonymise conversations, find topics, score sentiment, score account health.

Reads ./data/{accounts,usage_weekly,conversations}.csv and writes:
    conversations_enriched.csv  anonymised text + topic + sentiment
    topics.csv                  one row per topic with keywords and size
    account_health.csv          health score, risk band and reasons per account

Columns starting with "_" are synthetic ground truth. They are never used by the pipeline,
only to print an evaluation at the end.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data"
N_TOPICS = 12
SEED = 42

# --------------------------------------------------------------------------- 1. anonymisation
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"\+?\d[\d ]{7,}\d")
# Two capitalised words, optionally with a Dutch/French particle ("De Smet", "van Dam").
NAME_RE = re.compile(r"\b[A-Z][a-zà-ÿ]+ (?:(?:De|de|Van|van|Le|le) )?[A-Z][a-zà-ÿ]+\b")
# Capitalised words that start sentences or name products/places, never people.
NOT_NAME_WORDS = {
    "Hi", "Hello", "Good", "Great", "Just", "Our", "The", "Is", "Do", "Can", "Could", "How", "Where",
    "We", "After", "Some", "Sales", "Voice", "Visit", "Opportunities", "Sync", "Accuracy", "Mixed",
    "Half", "Finance", "Works", "Android", "Bavarian", "French", "German", "English", "Dutch",
    "Power", "Excel", "Salesforce", "HubSpot", "Dynamics", "Wallonia", "Best", "Thanks", "Cheers", "You",
}


def _mask_name(m: re.Match) -> str:
    words = m.group(0).split()
    return m.group(0) if words[0] in NOT_NAME_WORDS or words[-1] in NOT_NAME_WORDS else "<PERSON>"


def _presidio_engine():
    """Use Microsoft Presidio when it is installed, otherwise fall back to regex rules."""
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine
        return AnalyzerEngine(), AnonymizerEngine()
    except Exception:
        return None


def anonymise(texts: pd.Series) -> tuple[pd.Series, str]:
    engine = _presidio_engine()
    if engine:
        analyzer, anonymizer = engine
        def run(t: str) -> str:
            res = analyzer.analyze(text=t, language="en",
                                   entities=["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"])
            return anonymizer.anonymize(text=t, analyzer_results=res).text
        return texts.map(run), "presidio"

    def run(t: str) -> str:
        t = EMAIL_RE.sub("<EMAIL>", t)
        t = PHONE_RE.sub("<PHONE>", t)
        return NAME_RE.sub(_mask_name, t)
    return texts.map(run), "regex"


# --------------------------------------------------------------------------- 2. topics
GREETING_RE = re.compile(r"^(Hi|Hello|Good morning)[^,]*,\s*")
SIGNOFF_RE = re.compile(r"\s*(Thanks|Best regards|Cheers|You can call me)[^.]*?(<PERSON>|<PHONE>|<EMAIL>).*$")


def core_text(t: str) -> str:
    """Strip greetings and sign-offs so clustering focuses on the actual request."""
    return SIGNOFF_RE.sub("", GREETING_RE.sub("", t)).strip()


def embed(texts: list[str]) -> tuple[np.ndarray, str]:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(texts, normalize_embeddings=True, show_progress_bar=False), "sentence-transformers"
    except Exception:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
        return normalize(vec.fit_transform(texts)).toarray(), "tf-idf"


# A CS/Product taxonomy: each topic is described by a few example phrasings. Conversations are
# assigned to the closest topic by embedding similarity (zero-shot, no labelled training data).
# Anything that is not close to any topic goes to "Other / new theme", which the clustering
# step below then helps to explore.
TAXONOMY = {
    "CRM sync issues": ["notes are not syncing to the CRM", "Salesforce or HubSpot sync error",
                        "CRM records overwritten by the sync", "sync is slow, managers can't see visits"],
    "Transcription quality": ["transcription gets words wrong", "speech recognition misses product names",
                              "poor accuracy with accents or in the car",
                              "the summary leaves out details the rep mentioned"],
    "Language support": ["record in Dutch, French or German", "interface in another language",
                         "mixed languages in one recording", "support for dialects"],
    "Offline / connectivity": ["no network signal at customer site", "offline mode",
                               "recording lost when connection drops", "no network in a basement or plant"],
    "Onboarding & training": ["training session for new reps", "user guide for new users",
                              "how to add users and teams", "help setting up templates"],
    "Manager reporting & analytics": ["dashboard for sales managers", "export insights to Excel or Power BI",
                                      "trends across all visit notes", "weekly overview of customer mentions"],
    "Billing, seats & renewal": ["reduce seats at renewal", "invoice request", "pricing for more users",
                                 "reviewing tools before renewal"],
    "Privacy & compliance": ["where are recordings stored", "data processing agreement DPA",
                             "remove customer names from transcripts", "works council review"],
    "Mobile app bugs": ["app drains battery", "app logs me out", "app freezes or crashes when editing"],
    "Positive feedback": ["reps love the product", "saves a lot of time", "great update, much better",
                          "big hit with the team", "less admin work since we rolled it out",
                          "the follow-up email drafts are really useful"],
}
OTHER = "Other / new theme"


def classify_taxonomy(vectors: np.ndarray, threshold: float = 0.35) -> tuple[list[str], np.ndarray]:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    names = list(TAXONOMY)
    centroids = np.vstack([model.encode(TAXONOMY[n], normalize_embeddings=True).mean(axis=0) for n in names])
    centroids = normalize(centroids)
    sims = vectors @ centroids.T
    best = sims.argmax(axis=1)
    conf = sims.max(axis=1)
    return [names[b] if c >= threshold else OTHER for b, c in zip(best, conf)], conf


def topic_keywords(texts: pd.Series, labels: np.ndarray, top_n: int = 5) -> dict[int, list[str]]:
    """class-based TF-IDF: words frequent in one cluster but rare in the others."""
    stop = list(ENGLISH_STOP_WORDS | {"person", "email", "phone", "team", "hi", "thanks", "want", "just", "does"})
    docs = texts.groupby(labels).apply(" ".join)
    cv = CountVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=1)
    counts = cv.fit_transform(docs).toarray().astype(float)
    tf = counts / counts.sum(axis=1, keepdims=True)
    idf = np.log(1 + counts.sum() / (counts.sum(axis=0) + 1))
    scores = tf * idf
    vocab = np.array(cv.get_feature_names_out())
    return {int(c): list(vocab[np.argsort(-scores[i])[:top_n]]) for i, c in enumerate(docs.index)}


# --------------------------------------------------------------------------- 3. sentiment
NEG = ["not ", "failed", "error", "problem", "poor", "lost", "crash", "freezes", "drains", "logs me out",
       "strange", "struggle", "overwritten", "instead of", "misses", "hard to", "can't", "reduce",
       "wrong", "serious", "twice", "leave out", "no signal", "no coverage", "don't use", "gone"]
POS = ["love", "great job", "thanks team", "big hit", "saves them", "much better", "went down a lot"]


def sentiment(t: str) -> str:
    low = t.lower()
    score = sum(w in low for w in POS) - sum(w in low for w in NEG)
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


# --------------------------------------------------------------------------- 4. account health
WEIGHTS = {"usage_trend": .35, "seat_utilisation": .20, "sync_errors": .15, "negative_share": .20, "renewal_signal": .10}
RENEWAL_RE = re.compile(r"reduce the number of seats|renewal|don't use it|reviewing all our sales tools", re.I)


def account_health(accounts: pd.DataFrame, usage: pd.DataFrame, conv: pd.DataFrame) -> pd.DataFrame:
    usage = usage.assign(week_start=pd.to_datetime(usage["week_start"]))
    conv = conv.assign(date=pd.to_datetime(conv["date"]))
    last_week = usage["week_start"].max()
    rows = []
    for acc in accounts.rename(columns={"_story": "story"}).itertuples():
        u = usage[usage.account_id == acc.account_id].sort_values("week_start")
        recent = u[u.week_start > last_week - pd.Timedelta(weeks=4)]
        before = u[(u.week_start <= last_week - pd.Timedelta(weeks=4)) & (u.week_start > last_week - pd.Timedelta(weeks=12))]
        weeks_live = (last_week - pd.Timestamp(acc.contract_start)).days // 7
        is_new = weeks_live < 12

        trend = recent.active_users.mean() / before.active_users.mean() - 1 if len(before) >= 3 else 0.0
        util = recent.active_users.mean() / acc.seats_purchased
        err = recent.crm_sync_errors.sum() / max(recent.crm_syncs.sum(), 1)
        c = conv[(conv.account_id == acc.account_id) & (conv.date > last_week - pd.Timedelta(weeks=8))]
        neg_share = (c.sentiment == "negative").mean() if len(c) else 0.0
        renewal_hits = int(c.text_anonymised.str.contains(RENEWAL_RE).sum())

        # Each component is turned into a 0–1 risk.
        risk = {
            "usage_trend": float(np.clip(-trend / 0.4, 0, 1)),                    # -40% or worse = max risk
            "seat_utilisation": 0.0 if is_new else float(np.clip((0.6 - util) / 0.4, 0, 1)),
            "sync_errors": float(np.clip((err - 0.03) / 0.12, 0, 1)),             # >15% errors = max risk
            "negative_share": float(np.clip((neg_share - 0.25) / 0.45, 0, 1)),
            "renewal_signal": float(min(renewal_hits, 2) / 2),
        }
        total = sum(WEIGHTS[k] * v for k, v in risk.items())
        health = round(100 * (1 - total))
        reasons = []
        if risk["usage_trend"] > .3:
            reasons.append(f"Active users {trend:+.0%} vs previous 8 weeks")
        if risk["seat_utilisation"] > .3:
            reasons.append(f"Only {util:.0%} of seats active")
        if risk["sync_errors"] > .3:
            reasons.append(f"CRM sync error rate {err:.0%}")
        if risk["negative_share"] > .3:
            reasons.append(f"{neg_share:.0%} of recent conversations negative")
        if renewal_hits:
            reasons.append("Seat reduction / renewal review mentioned")
        if is_new:
            reasons.append(f"New account ({weeks_live} weeks live), still ramping up")
        band = "High risk" if health < 60 else "Watch" if health < 75 else "Healthy"
        rows.append({
            "account_id": acc.account_id, "account_name": acc.account_name, "industry": acc.industry,
            "country": acc.country, "plan": acc.plan, "arr_eur": acc.arr_eur, "renewal_date": acc.renewal_date,
            "health_score": health, "risk_band": band,
            "usage_trend": round(trend, 3), "seat_utilisation": round(util, 3),
            "sync_error_rate": round(err, 3), "negative_share_8w": round(neg_share, 3),
            "conversations_8w": len(c), "reasons": "; ".join(reasons) or "No warning signals",
            "_story": acc.story,
        })
    return pd.DataFrame(rows).sort_values("health_score").reset_index(drop=True)


# --------------------------------------------------------------------------- main
def main() -> None:
    accounts = pd.read_csv(DATA / "accounts.csv")
    usage = pd.read_csv(DATA / "usage_weekly.csv")
    conv = pd.read_csv(DATA / "conversations.csv")

    conv["text_anonymised"], anon_method = anonymise(conv["text"])
    core = conv["text_anonymised"].map(core_text)

    vectors, embed_method = embed(core.tolist())
    # 2a. taxonomy topics (what CS and Product track over time)
    if embed_method == "sentence-transformers":
        conv["topic"], conv["topic_confidence"] = classify_taxonomy(vectors)
    else:
        conv["topic"], conv["topic_confidence"] = OTHER, 0.0
    # 2b. unsupervised clusters (to discover themes the taxonomy does not cover yet)
    km = KMeans(n_clusters=N_TOPICS, random_state=SEED, n_init=10).fit(vectors)
    conv["cluster_id"] = km.labels_
    keywords = topic_keywords(core, km.labels_)
    conv["cluster_keywords"] = conv["cluster_id"].map(lambda t: ", ".join(keywords[t]))
    conv["sentiment"] = core.map(sentiment)

    topics = (conv.groupby("topic")
              .agg(conversations=("conversation_id", "count"),
                   accounts=("account_id", "nunique"),
                   negative_share=("sentiment", lambda s: round((s == "negative").mean(), 3)))
              .reset_index().sort_values("conversations", ascending=False))

    health = account_health(accounts, usage, conv)

    out_cols = ["conversation_id", "account_id", "date", "channel", "text_anonymised", "topic",
                "topic_confidence", "cluster_id", "cluster_keywords", "sentiment", "_true_topic", "_true_sentiment"]
    conv[out_cols].to_csv(DATA / "conversations_enriched.csv", index=False)
    topics.to_csv(DATA / "topics.csv", index=False)
    health.to_csv(DATA / "account_health.csv", index=False)

    # ----------------------------------------------------------- evaluation against ground truth
    truth_map = {"crm_sync": "CRM sync issues", "transcription": "Transcription quality",
                 "language": "Language support", "offline": "Offline / connectivity",
                 "onboarding": "Onboarding & training", "manager_reporting": "Manager reporting & analytics",
                 "billing_seats": "Billing, seats & renewal", "privacy": "Privacy & compliance",
                 "mobile_bugs": "Mobile app bugs", "praise": "Positive feedback"}
    topic_acc = (conv.topic == conv._true_topic.map(truth_map)).mean()
    purity = conv.groupby("cluster_id")["_true_topic"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    weighted_purity = (purity * conv.cluster_id.value_counts(normalize=True).sort_index()).sum()
    sent_acc = (conv.sentiment == conv._true_sentiment).mean()
    at_risk_truth = health._story.isin(["declining", "friction"])
    flagged = health.risk_band == "High risk"
    recall = (flagged & at_risk_truth).sum() / at_risk_truth.sum()
    precision = (flagged & at_risk_truth).sum() / max(flagged.sum(), 1)
    leaks = conv.text_anonymised.str.contains(EMAIL_RE).sum() + conv.text_anonymised.str.contains(r"\+32").sum()

    print(f"anonymisation: {anon_method} | embeddings: {embed_method} | leaked emails/phones: {leaks}")
    print(f"taxonomy topic accuracy: {topic_acc:.0%} | cluster purity (weighted): {weighted_purity:.0%}")
    print(f"sentiment accuracy: {sent_acc:.0%}")
    print(f"churn flag: recall {recall:.0%}, precision {precision:.0%} ({flagged.sum()} accounts flagged)")
    print("\nTopics:")
    print(topics.to_string(index=False))
    wrong = conv[conv.topic != conv._true_topic.map(truth_map)]
    print("\nMisclassified examples:")
    for text, g in wrong.groupby(wrong.text_anonymised.map(core_text)):
        print(f"  {len(g):>3}x [{g._true_topic.iloc[0]} -> {g.topic.iloc[0]}] {text[:90]}")


if __name__ == "__main__":
    main()
