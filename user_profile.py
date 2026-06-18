# profile.py
import json
from pathlib import Path

PROFILE_PATH = Path("user_profile.json")

DEFAULT_PROFILE = {
    "name": None,
    "expertise_keywords": [],  # e.g., ["python","algorithms","ml"]
    "preferred_style": "concise",  # or "detailed"
    "favorites": []
}

def load_profile():
    if PROFILE_PATH.exists():
        with open(PROFILE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        return DEFAULT_PROFILE.copy()

def save_profile(profile):
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

