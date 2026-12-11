"""DATA LAYER: loads the question bank and defines the topic prerequisite graph."""
import random, os
from collections import namedtuple

Q = namedtuple("Q", "id topic diff text options answer")   # one question
TOPICS = ["Search", "Logic", "Machine Learning", "Optimization", "Neural Networks"]

# Prerequisite graph: GRAPH[a][b] = hours of study needed to go from topic a to topic b
GRAPH = {
    "Intro": {"Search": 2, "Logic": 1, "Machine Learning": 3, "Neural Networks": 8},
    "Search": {"Optimization": 3},
    "Logic": {"Optimization": 4},
    "Machine Learning": {"Optimization": 2, "Neural Networks": 3},
    "Optimization": {"Neural Networks": 2},
    "Neural Networks": {},
}
LEVEL = {"Intro": 0, "Search": 1, "Logic": 1, "Machine Learning": 1,
         "Optimization": 2, "Neural Networks": 3}   # used by the A* heuristic


def load_questions(path=None, seed=1):
    """Read questions.txt (topic|difficulty|text|correct;wrong;wrong;wrong).
    The FIRST option in the file is the correct one; options are shuffled here."""
    path = path or os.path.join(os.path.dirname(__file__), "questions.txt")
    rng, qs = random.Random(seed), []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        topic, d, text, opts = line.strip().split("|")
        opts = opts.split(";"); correct = opts[0]; rng.shuffle(opts)
        qs.append(Q(len(qs), topic, int(d), text, opts, opts.index(correct)))
    return qs
