import os

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)


@pytest.fixture
def toy_dir():
    return os.path.join(HERE, "fixtures", "toy_corpus")


@pytest.fixture
def toy_questions_path():
    return os.path.join(HERE, "fixtures", "toy_questions.jsonl")


@pytest.fixture
def real_corpus_dir():
    return os.path.join(ROOT, "corpus")


@pytest.fixture
def real_questions_path():
    return os.path.join(ROOT, "data", "questions.jsonl")
