"""Entry point.   python main.py experiments   |   python main.py play"""
import sys, os, statistics as st
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_questions, TOPICS
from search import bfs, dfs, astar, csp_quiz
from learn import simulate, train_compare, adaptive_vs_random, pick_next
from optimize import ga, random_baseline, fitness


def experiments():
    os.makedirs("results", exist_ok=True); qs = load_questions(); out = []

    out.append("== SEARCHING: study path Intro -> Neural Networks ==")
    for name, f in [("BFS", bfs), ("DFS", dfs), ("A*", astar)]:
        path, cost, nodes = f("Intro", "Neural Networks")
        out.append(f"{name:4} hours={cost} nodes_expanded={nodes} path={' > '.join(path)}")
    quiz, nodes = csp_quiz(qs, 10, 2, {1: 3, 2: 4, 3: 3})
    out.append(f"CSP quiz (2+ per topic, 3 easy/4 medium/3 hard): {[q.id for q in quiz]} after {nodes} nodes")

    out.append("\n== LEARNING: predict if a student answers correctly ==")
    X, y = simulate(qs); res, models = train_compare(X, y)
    for name, r in res.items():
        out.append(f"{name:20} accuracy={r['acc']:.3f} best_params={r['params']}")
    out.append(f"Confusion matrix (Logistic Regression):\n{res['Logistic Regression']['cm']}")
    gap = adaptive_vs_random(models["Logistic Regression"], qs)
    out.append(f"Adaptive vs random question choice, mean |P(correct)-0.7| "
               f"(lower is better): {gap}")
    plt.figure(); plt.bar(res.keys(), [r["acc"] for r in res.values()])
    plt.xticks(rotation=20); plt.ylabel("Test accuracy"); plt.title("Model comparison")
    plt.tight_layout(); plt.savefig("results/models.png"); plt.close()

    out.append("\n== OPTIMIZATION: GA vs random baseline (same 1600 evaluations, 10 runs) ==")
    runs = [ga(qs, seed=s) for s in range(10)]
    finals = [h[-1] for _, h in runs]
    rb = [random_baseline(qs, seed=s) for s in range(10)]
    out.append(f"GA best fitness        mean={st.mean(finals):.3f}")
    out.append(f"Random avg quiz        mean={st.mean(a for a, _ in rb):.3f}")
    out.append(f"Random best-of-1600    mean={st.mean(b for _, b in rb):.3f}   (max possible 2.0)")
    for mut in (0.02, 0.1, 0.3):
        f = st.mean(ga(qs, mut=mut, seed=s)[1][-1] for s in range(5))
        out.append(f"Tuning: mutation rate {mut}: mean final fitness {f:.3f}")
    plt.figure()
    plt.plot(np.mean([h for _, h in runs], axis=0), label="GA (mean of 10 runs)")
    plt.axhline(st.mean(a for a, _ in rb), color="r", ls="--", label="Random quiz (avg)")
    plt.xlabel("Generation"); plt.ylabel("Best fitness"); plt.legend()
    plt.title("GA convergence"); plt.savefig("results/ga_convergence.png"); plt.close()

    text = "\n".join(out); print(text)
    open("results/summary.txt", "w", encoding="utf-8").write(text)


def play():
    qs = load_questions(); X, y = simulate(qs)
    model = train_compare(X, y)[1]["Logistic Regression"]
    best, _ = ga(qs); pool = [qs[i] for i in dict.fromkeys(best)]
    print(f"\nAI Quiz Master: {len(pool)} questions, chosen by a genetic algorithm.\n")
    score, seen, per = 0, 0, {t: [0, 0] for t in TOPICS}
    while pool:
        q = pick_next(model, pool, score / seen if seen else 0.5, seen); pool.remove(q)
        print(f"Q{seen + 1} [{q.topic}, level {q.diff}] {q.text}")
        for i, o in enumerate(q.options):
            print(f"  {'abcd'[i]}) {o}")
        ans = ""
        while ans not in list("abcd"):
            ans = input("Your answer: ").strip().lower()
        ok = "abcd".index(ans) == q.answer
        print("Correct!\n" if ok else f"Wrong. Answer: {'abcd'[q.answer]}\n")
        score += ok; seen += 1; per[q.topic][0] += ok; per[q.topic][1] += 1
    print(f"Final score: {score}/{seen}")
    for t, (c, n) in per.items():
        if n:
            print(f"  {t}: {c}/{n}")
    weak = min((t for t in per if per[t][1]), key=lambda t: per[t][0] / per[t][1])
    path, hours, _ = astar("Intro", weak)
    print(f"\nWeakest topic: {weak}. Suggested study path (A*): {' > '.join(path)} ({hours} h)")


if __name__ == "__main__":
    {"experiments": experiments, "play": play}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
