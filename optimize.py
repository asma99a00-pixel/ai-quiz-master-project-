"""OPTIMIZATION MODULE: genetic algorithm that evolves the best quiz."""
import random, statistics as st
from collections import Counter
from data import TOPICS

TARGET = {1: 0.3, 2: 0.4, 3: 0.3}      # wanted share of easy / medium / hard


def fitness(ind, qs, target=TARGET):
    """Higher is better (max = 2.0): topic coverage + topic balance
       - difficulty mismatch - 1 per duplicate question."""
    n = len(ind); sel = [qs[i] for i in ind]
    tc, dc = Counter(q.topic for q in sel), Counter(q.diff for q in sel)
    coverage = len(tc) / len(TOPICS)
    counts = [tc[t] for t in TOPICS]
    balance = 1 - (max(counts) - min(counts)) / n
    diff_err = sum(abs(dc[d] / n - target[d]) for d in target)
    return coverage + balance - diff_err - (n - len(set(ind)))


def random_quiz(m, n, rng):
    return [rng.randrange(m) for _ in range(n)]        # chromosome = n question ids


def ga(qs, n=10, pop=40, gens=40, mut=0.1, seed=0):
    """Returns (best_chromosome, best_fitness_per_generation)."""
    rng, m = random.Random(seed), len(qs)
    P, hist = [random_quiz(m, n, rng) for _ in range(pop)], []
    fit = lambda a: fitness(a, qs)
    for _ in range(gens):
        P.sort(key=fit, reverse=True); hist.append(fit(P[0]))
        new = P[:2]                                              # elitism
        while len(new) < pop:
            a = max(rng.sample(P, 3), key=fit)                   # tournament selection
            b = max(rng.sample(P, 3), key=fit)
            cut = rng.randrange(1, n); child = a[:cut] + b[cut:]  # one-point crossover
            child = [rng.randrange(m) if rng.random() < mut else g for g in child]  # mutation
            new.append(child)
        P = new
    P.sort(key=fit, reverse=True)
    return P[0], hist


def random_baseline(qs, n=10, budget=1600, seed=0):
    """Baseline: random quizzes, same number of fitness evaluations as the GA.
    Returns (average fitness, best fitness)."""
    rng = random.Random(seed)
    f = [fitness(random_quiz(len(qs), n, rng), qs) for _ in range(budget)]
    return st.mean(f), max(f)
