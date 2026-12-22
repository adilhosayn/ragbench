import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "corpus")
QUESTIONS = os.path.join(ROOT, "data", "questions.jsonl")
NEAR_DUPS = os.path.join(ROOT, "data", "near_duplicates.json")
BASELINE = os.path.join(ROOT, "baseline.json")
