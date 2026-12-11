"""Web GUI.  Run with:  streamlit run app.py"""
import os, random
import pandas as pd
import streamlit as st
from data import load_questions, TOPICS, GRAPH
from search import bfs, dfs, astar
from learn import simulate, train_compare, pick_next
from optimize import ga

st.set_page_config(page_title="AI Quiz Master", page_icon="🧠")
st.title("🧠 AI Quiz Master")
s = st.session_state


@st.cache_resource
def setup():
    """Load questions and train the ML model once."""
    qs = load_questions(); X, y = simulate(qs)
    return qs, train_compare(X, y)[1]["Logistic Regression"]


qs, model = setup()


def next_question():
    """LEARNING: the model picks the question closest to a 70% chance of success."""
    acc = s.score / s.seen if s.seen else 0.5
    s.q = pick_next(model, s.pool, acc, s.seen) if s.pool else None
    if s.q:
        s.pool.remove(s.q)


def new_quiz():
    """OPTIMIZATION: the genetic algorithm builds a fresh quiz."""
    best, _ = ga(qs, seed=random.randrange(10**6))
    s.pool = [qs[i] for i in dict.fromkeys(best)]
    s.total, s.score, s.seen, s.last = len(s.pool), 0, 0, None
    s.per = {t: [0, 0] for t in TOPICS}
    next_question()


tab1, tab2, tab3 = st.tabs(["Take the quiz", "Study path (Searching)", "Results"])

with tab1:
    if "pool" not in s:
        st.write("A genetic algorithm builds your quiz, and a machine-learning "
                 "model picks each next question to match your level.")
        st.button("Start quiz", on_click=new_quiz, type="primary")
    else:
        if s.last:
            (st.success if s.last[0] else st.error)(s.last[1])
        if s.q is not None:
            q = s.q
            st.progress(s.seen / s.total)
            st.subheader(f"Question {s.seen + 1} of {s.total}")
            st.caption(f"Topic: {q.topic} · Level {q.diff}")
            with st.form(f"form{s.seen}"):
                ans = st.radio(q.text, q.options, index=None)
                submitted = st.form_submit_button("Submit answer")
            if submitted:
                if ans is None:
                    st.warning("Please choose an answer first.")
                else:
                    ok = q.options.index(ans) == q.answer
                    s.score += ok; s.seen += 1
                    s.per[q.topic][0] += ok; s.per[q.topic][1] += 1
                    s.last = (ok, "Correct!" if ok else f"Wrong. Correct answer: {q.options[q.answer]}")
                    next_question(); st.rerun()
        else:
            st.header(f"Final score: {s.score} / {s.total}")
            rows = [{"Topic": t, "Correct": c, "Asked": n} for t, (c, n) in s.per.items() if n]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            weak = min((r for r in rows), key=lambda r: r["Correct"] / r["Asked"])["Topic"]
            path, hours, _ = astar("Intro", weak)
            st.info(f"Weakest topic: **{weak}**. Suggested study path (A*): "
                    f"{' → '.join(path)} ({hours} hours)")
            st.button("Play again", on_click=new_quiz, type="primary")

with tab2:
    st.write("Compare three search algorithms on the topic prerequisite graph.")
    a, b = st.columns(2)
    start = a.selectbox("Start topic", list(GRAPH), index=0)
    goal = b.selectbox("Goal topic", list(GRAPH), index=len(GRAPH) - 1)
    rows = []
    for name, f in [("BFS", bfs), ("DFS", dfs), ("A*", astar)]:
        r = f(start, goal)
        if r:
            rows.append({"Algorithm": name, "Hours": r[1], "Nodes expanded": r[2],
                         "Path": " → ".join(r[0])})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.warning("No path between these topics.")

with tab3:
    if os.path.exists("results/summary.txt"):
        st.code(open("results/summary.txt", encoding="utf-8").read())
        for img in ("models.png", "ga_convergence.png"):
            if os.path.exists(f"results/{img}"):
                st.image(f"results/{img}")
    else:
        st.info("Run `python main.py experiments` first to create the results.")
