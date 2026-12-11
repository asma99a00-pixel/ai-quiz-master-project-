"""LEARNING MODULE: predict P(student answers correctly) and use it to adapt the quiz."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix
from data import TOPICS


def feat(acc, seen, diff, topic):
    """Features: student's accuracy so far, questions seen, question difficulty, topic one-hot."""
    return [acc, seen / 25, diff] + [1.0 if topic == t else 0.0 for t in TOPICS]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def true_p(theta, skill, q):
    """Hidden 'ground truth' used only by the simulator: ability + topic skill - difficulty."""
    return sigmoid(theta + skill[q.topic] - (q.diff - 2) * 1.2)


def new_student(rng):
    return rng.normal(), {t: rng.normal(0, 0.5) for t in TOPICS}


def simulate(qs, n_students=300, per=25, seed=0):
    """Fake student answer history (replace with real data if you have it)."""
    rng = np.random.default_rng(seed); X, y = [], []
    for _ in range(n_students):
        theta, skill = new_student(rng); c = 0
        for s, i in enumerate(rng.permutation(len(qs))[:per]):
            q = qs[i]; ok = rng.random() < true_p(theta, skill, q)
            X.append(feat(c / s if s else 0.5, s, q.diff, q.topic)); y.append(int(ok)); c += ok
    return np.array(X), np.array(y)


def train_compare(X, y):
    """Train 3 models with grid-search tuning + a majority baseline."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    res = {"Baseline": dict(acc=accuracy_score(yte, base.predict(Xte)), params={}, cm=None)}
    models = {}
    grids = {"Logistic Regression": (LogisticRegression(max_iter=500), {"C": [0.1, 1, 10]}),
             "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 15, 31]}),
             "Decision Tree": (DecisionTreeClassifier(random_state=0), {"max_depth": [2, 3, 4, 6]})}
    for name, (m, grid) in grids.items():
        gs = GridSearchCV(m, grid, cv=3).fit(Xtr, ytr); pred = gs.predict(Xte)
        res[name] = dict(acc=accuracy_score(yte, pred), params=gs.best_params_,
                         cm=confusion_matrix(yte, pred))
        models[name] = gs.best_estimator_
    return res, models


def pick_next(model, pool, acc, seen, target=0.7):
    """ADAPTIVE LOGIC: choose the question whose predicted P(correct) is closest to 70%
    (not too easy, not too hard)."""
    p = model.predict_proba([feat(acc, seen, q.diff, q.topic) for q in pool])[:, 1]
    return pool[int(np.argmin(np.abs(p - target)))]


def adaptive_vs_random(model, qs, n_students=150, n_q=10, seed=1):
    """Average |true P(correct) - 0.7| per question. Lower = better matched to the student."""
    rng = np.random.default_rng(seed); gap = {"adaptive": [], "random": []}
    for _ in range(n_students):
        theta, skill = new_student(rng)
        for mode in gap:
            pool, c = list(qs), 0
            for s in range(n_q):
                q = pick_next(model, pool, c / s if s else 0.5, s) if mode == "adaptive" \
                    else pool[rng.integers(len(pool))]
                p = true_p(theta, skill, q); gap[mode].append(abs(p - 0.7))
                c += rng.random() < p; pool.remove(q)
    return {k: float(np.mean(v)) for k, v in gap.items()}
