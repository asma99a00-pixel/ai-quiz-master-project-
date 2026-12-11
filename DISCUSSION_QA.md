# Discussion prep: questions the examiner may ask (every member should know ALL answers)

## General
- **What does the project do?** Builds a quiz with a genetic algorithm, adapts the next question to the student with an ML model, and suggests a study path with A*.
- **Where are Searching, Learning and Optimization?** search.py, learn.py, optimize.py.
- **What data did you use?** 30 labelled questions (questions.txt) and *simulated* student answers, because we had no real student data.
- **Biggest limitation?** Simulated data: the model learns the pattern we built into the simulator. Real data is the next step.

## Searching
- **Why A* over BFS?** BFS minimises the number of steps, A* minimises study hours. In our graph BFS gave 8 hours, A* gave 6.
- **What is the heuristic and is it admissible?** h(n) = levels left to the goal. Every step costs at least 1 hour per level climbed, so it never overestimates.
- **Why did DFS expand fewer nodes?** It went straight down the first branch, but it does not guarantee the cheapest path.
- **How does the CSP work?** Variables are the chosen questions. Constraints: distinct questions, at least 2 per topic, exact difficulty mix. Backtracking undoes a choice when a rule is broken. Pruning stops early when topic minimums can no longer be met.

## Learning
- **What are the features and the label?** Accuracy so far, questions seen, difficulty, topic (one-hot). Label: answered correctly or not.
- **Why 3 models and a baseline?** To compare them. The majority baseline got 47.1%, Logistic Regression 69.5%.
- **How did you tune?** GridSearchCV with 3-fold cross-validation (C for LR, k for KNN, max depth for the tree).
- **How is the quiz adaptive?** pick_next chooses the question whose predicted chance of a correct answer is closest to 70%.
- **How did you prove adaptivity helps?** Average distance from 70% success: 0.16 (adaptive) vs 0.27 (random).
- **What does the confusion matrix show?** How many correct/incorrect predictions the model got right and wrong. See results/summary.txt.

## Optimization
- **What is a chromosome?** A list of 10 question IDs.
- **What is the fitness function?** Coverage + topic balance - difficulty mismatch - duplicates (max 2.0).
- **Which GA operators?** Elitism (2 best), tournament selection (size 3), one-point crossover, per-gene mutation.
- **Why compare with random?** To show the GA adds value. Random average is -0.17, GA is 2.00. Best of 1600 random quizzes is 1.90, so the GA is only slightly better than a large random search. Be honest about this.
- **Effect of the mutation rate?** 0.02 and 0.1 reach 2.00. 0.3 is too random (1.92).

## "What would you improve?"
Real student data, a bigger question bank and topic graph, using the model's prediction inside the GA fitness, and a web UI.
