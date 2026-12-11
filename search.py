"""SEARCHING MODULE: (1) path search on the topic graph, (2) CSP quiz builder."""
import heapq, random
from collections import deque, Counter
from data import GRAPH, LEVEL


def path_cost(path):
    return sum(GRAPH[a][b] for a, b in zip(path, path[1:]))


def bfs(start, goal):
    """Fewest topics (edges), ignores study hours. Returns (path, cost, nodes_expanded)."""
    queue, seen, nodes = deque([[start]]), {start}, 0
    while queue:
        path = queue.popleft(); n = path[-1]; nodes += 1
        if n == goal:
            return path, path_cost(path), nodes
        for m in GRAPH[n]:
            if m not in seen:
                seen.add(m); queue.append(path + [m])


def dfs(start, goal):
    """Goes deep first; finds *a* path, not necessarily a cheap one."""
    stack, seen, nodes = [[start]], set(), 0
    while stack:
        path = stack.pop(); n = path[-1]
        if n in seen:
            continue
        seen.add(n); nodes += 1
        if n == goal:
            return path, path_cost(path), nodes
        for m in GRAPH[n]:
            stack.append(path + [m])


def astar(start, goal):
    """Cheapest path in study hours. h(n) = levels left to the goal (admissible,
    because every step costs at least 1 hour per level climbed)."""
    h = lambda n: max(0, LEVEL[goal] - LEVEL[n])
    pq, best, nodes = [(h(start), 0, [start])], {}, 0
    while pq:
        f, g, path = heapq.heappop(pq); n = path[-1]
        if n in best and best[n] <= g:
            continue
        best[n] = g; nodes += 1
        if n == goal:
            return path, g, nodes
        for m, c in GRAPH[n].items():
            heapq.heappush(pq, (g + c + h(m), g + c, path + [m]))


def csp_quiz(qs, n, per_topic, diff_mix, seed=0):
    """Backtracking CSP. Pick n distinct questions such that
       - every topic has >= per_topic questions
       - exactly diff_mix[d] questions of each difficulty d.
    Returns (list_of_questions, nodes_visited)."""
    order = list(range(len(qs))); random.Random(seed).shuffle(order)
    topics = {q.topic for q in qs}; nodes = [0]
    chosen, tc, dc = [], Counter(), Counter()

    def solve(i):
        nodes[0] += 1
        if len(chosen) == n:
            return all(tc[t] >= per_topic for t in topics)
        if i == len(order):
            return False
        need = sum(max(0, per_topic - tc[t]) for t in topics)   # pruning
        if need > n - len(chosen):
            return False
        q = qs[order[i]]
        if dc[q.diff] < diff_mix.get(q.diff, 0):                # try taking it
            chosen.append(q); tc[q.topic] += 1; dc[q.diff] += 1
            if solve(i + 1):
                return True
            chosen.pop(); tc[q.topic] -= 1; dc[q.diff] -= 1     # backtrack
        return solve(i + 1)                                     # try skipping it

    return (list(chosen) if solve(0) else None), nodes[0]
