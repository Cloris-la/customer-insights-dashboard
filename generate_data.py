"""Generate a synthetic dataset that mimics a field-sales AI assistant's customer base.

All companies, people and numbers are fictional. The goal is a realistic shape of data
(accounts, weekly product usage, customer conversations) so the analysis pipeline and
dashboard can be demonstrated without access to real customer data.

Outputs (in ./data):
    accounts.csv       one row per customer account
    usage_weekly.csv   26 weeks of product usage per account
    conversations.csv  support tickets, CS call notes and in-app chats (raw, contains fake PII)
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ACCOUNTS = 30
N_WEEKS = 26
END_DATE = date(2026, 12, 14)  # Monday of the last week in the data
OUT = Path(__file__).parent / "data"

rng = np.random.default_rng(SEED)
random.seed(SEED)

# --------------------------------------------------------------------------- accounts
PREFIXES = ["Northwind", "Brightline", "Vandermeer", "Kestrel", "Ostend", "Helix", "Meridian",
            "Ardenne", "Solvic", "Polaris", "Lumen", "Scheldt", "Corvid", "Alder", "Brabant",
            "Tidewater", "Quarry", "Halcyon", "Ironbridge", "Verdant", "Nordkap", "Bellwether",
            "Castellan", "Rivage", "Zephyr", "Granite", "Hollis", "Mosan", "Fjord", "Lys"]
SUFFIXES = {
    "Industrial equipment": ["Pumps", "Compressors", "Machinery", "Hydraulics", "Tools"],
    "Medtech": ["Medical", "Orthopedics", "Diagnostics", "Surgical"],
    "Consumer goods": ["Foods", "Beverages", "Bakeries", "Home Care"],
    "Energy": ["Energy", "Power Systems", "Solar", "Grid Services"],
}
COUNTRIES = [("Belgium", "nl"), ("Belgium", "fr"), ("Netherlands", "nl"), ("Germany", "de"),
             ("France", "fr"), ("United Kingdom", "en"), ("United States", "en")]
PLANS = [("Starter", 10, 25), ("Growth", 25, 80), ("Enterprise", 80, 250)]
CSMS = ["Team A", "Team B", "Team C"]

# Hidden "story" per account so patterns emerge in the data:
#   healthy   – stable or growing usage, mostly neutral/positive conversations
#   declining – usage slides over the last ~10 weeks, frustration grows  (churn risk)
#   friction  – CRM sync errors spike, many negative tickets               (churn risk)
#   new       – onboarded recently, ramping up
STORIES = ["healthy"] * 17 + ["declining"] * 5 + ["friction"] * 4 + ["new"] * 4


def make_accounts() -> pd.DataFrame:
    rows = []
    stories = STORIES.copy()
    random.shuffle(stories)
    for i in range(N_ACCOUNTS):
        industry = random.choice(list(SUFFIXES))
        name = f"{PREFIXES[i]} {random.choice(SUFFIXES[industry])}"
        country, lang = random.choice(COUNTRIES)
        plan, lo, hi = random.choice(PLANS)
        seats = int(rng.integers(lo, hi))
        story = stories[i]
        if story == "new":
            start = END_DATE - timedelta(weeks=int(rng.integers(6, 12)))
        else:
            start = END_DATE - timedelta(weeks=int(rng.integers(30, 110)))
        renewal = start + timedelta(days=365)
        while renewal < END_DATE:
            renewal += timedelta(days=365)
        rows.append({
            "account_id": f"ACC-{i + 1:03d}",
            "account_name": name,
            "industry": industry,
            "country": country,
            "primary_language": lang,
            "plan": plan,
            "seats_purchased": seats,
            "arr_eur": seats * {"Starter": 540, "Growth": 600, "Enterprise": 660}[plan],
            "contract_start": start.isoformat(),
            "renewal_date": renewal.isoformat(),
            "csm_team": random.choice(CSMS),
            "_story": story,  # ground truth, used only to evaluate the pipeline
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- usage
def make_usage(accounts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    weeks = [END_DATE - timedelta(weeks=N_WEEKS - 1 - w) for w in range(N_WEEKS)]
    for acc in accounts.rename(columns={"_story": "story"}).itertuples():
        start = date.fromisoformat(acc.contract_start)
        base_util = rng.uniform(0.55, 0.9)
        for w, wk in enumerate(weeks):
            if wk < start:
                continue
            weeks_live = (wk - start).days // 7
            util = base_util
            sync_err_rate = rng.uniform(0.005, 0.02)
            if acc.story == "new":
                util = min(base_util, 0.15 + 0.08 * weeks_live)
            elif acc.story == "declining" and w >= N_WEEKS - 11:
                util = base_util * (1 - 0.075 * (w - (N_WEEKS - 11)))
            elif acc.story == "friction" and w >= N_WEEKS - 9:
                sync_err_rate = rng.uniform(0.12, 0.3)
                util = base_util * (1 - 0.03 * (w - (N_WEEKS - 9)))
            # holiday dip
            if wk.month == 8 and wk.day < 22:
                util *= 0.6
            util = float(np.clip(util + rng.normal(0, 0.04), 0.02, 1.0))
            active = int(round(acc.seats_purchased * util))
            recordings = int(rng.poisson(max(active, 1) * 6.5))
            crm_syncs = int(recordings * rng.uniform(0.85, 0.98))
            sync_errors = int(rng.binomial(max(crm_syncs, 1), sync_err_rate))
            rows.append({
                "account_id": acc.account_id,
                "week_start": wk.isoformat(),
                "active_users": active,
                "recordings": recordings,
                "crm_syncs": crm_syncs,
                "crm_sync_errors": sync_errors,
                "insights_opened": int(rng.poisson(max(active, 1) * 2.0)),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- conversations
FIRST = ["Sarah", "Pieter", "Julie", "Thomas", "Lena", "Marc", "Sofie", "Jan", "Claire", "Lukas",
         "Emma", "Bram", "Camille", "Jonas", "Anna", "Wout", "Chloé", "Felix", "Nina", "Koen"]
LAST = ["Peeters", "Janssens", "Dubois", "Müller", "De Smet", "Lambert", "Willems", "Schmidt",
        "Maes", "Laurent", "Claes", "Wagner", "Mertens", "Fontaine", "Jacobs", "Becker"]
CRM = ["Salesforce", "HubSpot", "Dynamics"]

# Each topic: (true_label, sentiment_bias, list of templates). {crm}, {name}, {lang} are filled in.
TOPICS = {
    "crm_sync": ("negative", [
        "Visit notes are not showing up in {crm} since yesterday. Our reps are logging everything twice now.",
        "The {crm} sync failed again for three of my reps. Can you check what is going on?",
        "Opportunities in {crm} get overwritten when the note syncs. This is a serious problem for our pipeline reviews.",
        "Sync to {crm} takes hours instead of minutes. Managers can't see this week's visits.",
        "We keep getting a sync error on custom fields in {crm}. Is there a fix planned?",
    ]),
    "transcription": ("negative", [
        "The transcription misses a lot of product names, especially our part numbers.",
        "Voice notes recorded in the car are hard to understand for the app, lots of wrong words.",
        "Accuracy is poor when reps speak with a strong accent. Can we train it on our vocabulary?",
        "Some summaries leave out the next steps the rep clearly mentioned in the recording.",
    ]),
    "language": ("neutral", [
        "Can reps record in {lang} and still get the summary in English for the manager?",
        "Our French-speaking team in Wallonia wants the interface in French. Is that on the roadmap?",
        "Mixed {lang} and English in one recording gives strange summaries. Any tips?",
        "Do you support German dialects? Our Bavarian reps struggle a bit.",
    ]),
    "offline": ("negative", [
        "Reps often have no signal at customer sites. The recording is lost when the connection drops.",
        "Is there an offline mode? Half of our visits are in plants with no coverage.",
        "The app crashed in a basement with no network and the whole visit note was gone.",
    ]),
    "onboarding": ("neutral", [
        "We have 12 new reps starting next month. Can you run a training session for them?",
        "Where can I find a short guide to share with new users?",
        "How do I add new users and assign them to the right team?",
        "Could you help us set up the templates for our visit reports?",
    ]),
    "manager_reporting": ("neutral", [
        "Sales managers would love a weekly overview of what customers mention most.",
        "Is it possible to export all visit insights to Excel or Power BI?",
        "Can we get a dashboard per region showing competitor mentions?",
        "Our VP asked if we can see trends across all visit notes, not just per rep.",
    ]),
    "billing_seats": ("neutral", [
        "We want to reduce the number of seats at renewal, several reps don't use it.",
        "Can you send the invoice for Q3 again? Finance can't find it.",
        "How does pricing work if we add another business unit?",
        "We are reviewing all our sales tools before the renewal. Can you share usage numbers per rep?",
    ]),
    "privacy": ("neutral", [
        "Our legal team asks where the recordings are stored and for how long.",
        "Do you have a DPA we can sign? Works council wants to review the tool.",
        "Can customer names be removed automatically from the transcripts?",
    ]),
    "praise": ("positive", [
        "Just wanted to say the reps love the meeting prep, it saves them a lot of time.",
        "Great job on the last update, the summaries are much better now.",
        "Our admin time went down a lot since we rolled out the app. Thanks team!",
        "The follow-up email drafts are a big hit with the team.",
    ]),
    "mobile_bugs": ("negative", [
        "The Android app drains the battery very fast during long drives.",
        "After the last update the app logs me out every day.",
        "The iPhone app freezes when I try to edit a note.",
    ]),
}

CHANNELS = ["support_ticket", "cs_call_note", "in_app_chat"]
OPENERS = ["Hi team, ", "Hello, ", "", "Hi {agent}, ", "Good morning, "]
CLOSERS = [" Thanks, {name}", " Best regards, {name} ({email})", " You can call me on {phone}. {name}", "", " Cheers, {name}"]

# Topic mix per story: probabilities over TOPICS keys
MIX_DEFAULT = {"crm_sync": .08, "transcription": .09, "language": .09, "offline": .06, "onboarding": .12,
               "manager_reporting": .14, "billing_seats": .06, "privacy": .07, "praise": .2, "mobile_bugs": .09}
MIX_DECLINING = {**MIX_DEFAULT, "billing_seats": .25, "transcription": .15, "praise": .05, "manager_reporting": .08}
MIX_FRICTION = {**MIX_DEFAULT, "crm_sync": .4, "mobile_bugs": .12, "praise": .04, "onboarding": .05}
MIX_NEW = {**MIX_DEFAULT, "onboarding": .35, "language": .15, "praise": .1}


def _norm(d: dict) -> tuple[list[str], list[float]]:
    keys = list(d)
    p = np.array([d[k] for k in keys], dtype=float)
    return keys, list(p / p.sum())


def make_conversations(accounts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    start_window = END_DATE - timedelta(weeks=N_WEEKS - 1)
    lang_name = {"nl": "Dutch", "fr": "French", "de": "German", "en": "Dutch"}
    for acc in accounts.rename(columns={"_story": "story"}).itertuples():
        n = int(rng.integers(12, 30)) if acc.story != "friction" else int(rng.integers(25, 40))
        acc_start = max(date.fromisoformat(acc.contract_start), start_window)
        span = (END_DATE + timedelta(days=6) - acc_start).days
        for _ in range(n):
            d = acc_start + timedelta(days=int(rng.integers(0, span)))
            late = d >= END_DATE - timedelta(weeks=10)
            if acc.story == "declining" and late:
                mix = MIX_DECLINING
            elif acc.story == "friction" and d >= END_DATE - timedelta(weeks=9):
                mix = MIX_FRICTION
            elif acc.story == "new":
                mix = MIX_NEW
            else:
                mix = MIX_DEFAULT
            keys, p = _norm(mix)
            topic = rng.choice(keys, p=p)
            base_sent, templates = TOPICS[topic]
            first, last = random.choice(FIRST), random.choice(LAST)
            name = f"{first} {last}"
            email = f"{first.lower()}.{last.lower().replace(' ', '')}@{acc.account_name.split()[0].lower()}.example"
            phone = f"+32 4{rng.integers(70, 99)} {rng.integers(10, 99)} {rng.integers(10, 99)} {rng.integers(10, 99)}"
            body = random.choice(templates).format(crm=random.choice(CRM), lang=lang_name[acc.primary_language])
            text = (random.choice(OPENERS).format(agent=random.choice(["Jo", "Wout", "Lisa"]))
                    + body + random.choice(CLOSERS).format(name=name, email=email, phone=phone))
            sentiment = base_sent
            if acc.story in ("declining", "friction") and late and sentiment == "neutral" and rng.random() < .5:
                sentiment = "negative"
            rows.append({
                "conversation_id": None,
                "account_id": acc.account_id,
                "date": d.isoformat(),
                "channel": rng.choice(CHANNELS, p=[.5, .3, .2]),
                "text": text,
                "_true_topic": topic,
                "_true_sentiment": sentiment,
            })
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["conversation_id"] = [f"CONV-{i + 1:05d}" for i in range(len(df))]
    return df


def main() -> None:
    OUT.mkdir(exist_ok=True)
    accounts = make_accounts()
    usage = make_usage(accounts)
    conversations = make_conversations(accounts)
    accounts.to_csv(OUT / "accounts.csv", index=False)
    usage.to_csv(OUT / "usage_weekly.csv", index=False)
    conversations.to_csv(OUT / "conversations.csv", index=False)
    print(f"accounts: {len(accounts)}  usage rows: {len(usage)}  conversations: {len(conversations)}")
    print(accounts["_story"].value_counts().to_string())


if __name__ == "__main__":
    main()
