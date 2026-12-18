import re
import numpy as np
from kb import embed, load_kb

# Chapter 1: Search Techniques  (question, page)
tests1 = [
    ("What qualities are used to compare search methods?", 6),
    ("Which methods search without extra knowledge about the goal?", 9),
    ("Which methods use knowledge about where the goal is?", 10),
    ("Which search explores level by level?", 12),
    ("Which search goes as deep as possible before backtracking?", 14),
    ("Which method proposes a solution and then checks it?", 16),
    ("What makes a good solution generator?", 17),
    ("Which local method keeps moving uphill?", 18),
    ("What is a local maximum?", 20),
    ("Why would someone choose hill climbing?", 23),
    ("How can hill climbing get stuck?", 24),
    ("What are the steps that use an OPEN and CLOSED list to pick the lowest h(n)?", 26),
    ("How do we solve a big task by dividing it into smaller ones?", 29),
    ("What does an arc joining two subtasks mean?", 30),
    ("What is a rule of thumb for solving problems faster?", 31),
    ("How do we solve a problem that has restrictions to satisfy?", 32),
    ("Which strategy reduces the difference between current and goal state?", 34),
    ("Which popular method is a form of best-first search using a star?", 37),
    ("What are the strengths of A star?", 39),
    ("What are the weaknesses of A star?", 40),
    ("Which algorithm works on AND-OR graphs?", 42),
    ("How can knowledge be drawn as a graph of linked nodes?", 50),
    ("Which structure groups related information about an object?", 53),
    ("How is knowledge stored as if-then rules?", 55),
    ("What are statements that are either true or false?", 56),
    ("Which logic extends statements with predicates?", 57),
    ("How is an 'is a' relationship between concepts shown?", 60),
    ("Why do frames make programming easier?", 62),
    ("What is a drawback of the frame system?", 63),
    ("Which proof method first converts facts into first-order logic?", 64),
    ("Which method can waste time going down a wrong branch forever?", 14),
    ("Which approach can switch between going wide and going deep?", 28),
    ("How can one goal need two things at the same time?", 30),
    ("How is the cost calculation of AND-OR search related to A star?", 46),
    ("How do we write that a meat eater eats something?", 58),
]

# Chapter 2: Dynamic Programming  (question, page)
tests2 = [
    ("Which technique solves a big problem by reusing answers to smaller ones?", 3),
    ("When is it better to use DP instead of brute force?", 4),
    ("What two properties must a problem have for DP to work?", 5),
    ("Why can the best smaller solutions combine into the best overall one?", 5),
    ("Which approach starts from the original problem and saves answers it already computed?", 6),
    ("Which approach uses recursion with a cache to avoid repeated work?", 6),
    ("Which approach fills a table from the smallest cases upward?", 7),
    ("How do we pick items for maximum value without passing a weight limit, using each item once?", 8),
    ("What rule decides whether an item fits in the knapsack table?", 9),
    ("How do we express taking an item or leaving it?", 9),
    ("Which loops fill the knapsack table?", 10),
    ("How do we find the fewest coins for a target amount?", 11),
    ("What does each entry of the coin table store?", 12),
    ("How do we find the cheapest order to multiply several matrices?", 15),
    ("How do we decide the best way to bracket a chain of matrices?", 15),
    ("Why does the order of multiplying matrices change the cost but not the answer?", 16),
    ("What value does the matrix chain table start with for a single matrix?", 17),
    ("How do we find the longest common sequence of characters in two strings?", 18),
    ("Which worked example lists the subsequences shared by two strings?", 19),
    ("How is a cell of the common subsequence table computed?", 20),
    ("How are the first row and column of the common subsequence table set?", 21),
    ("How do we find shortest paths between every pair of vertices?", 22),
    ("Which two algorithms solve all-pairs shortest path, and which handles negative weights?", 23),
    ("How do we check if any route exists between two vertices, ignoring length?", 24),
    ("What logical formula updates the transitive closure matrix?", 25),
    ("How does the shortest path method use an intermediate vertex?", 26),
    ("Which algorithm tests every vertex as a possible stop-over?", 26),
    ("What is the time and space cost of the all-pairs shortest path DP?", 28),
    ("Where can all the DP problems be compared side by side?", 29),
    ("How do we decide if an overlapping smaller problem repeats inside a bigger one?", 4),
]

tests = ([(q, "notes.pdf", p) for q, p in tests1] +
         [(q, "notes2.pdf", p) for q, p in tests2])

chunks, vectors = load_kb()

def words_of(text):
    return set(re.findall(r"\w+", text.lower()))

kw_hits = ai_hits = 0
for question, file, page in tests:
    kw = np.array([len(words_of(question) & words_of(c[2])) for c in chunks])
    ai = vectors @ embed(question)
    kw_top = [(chunks[i][0], chunks[i][1]) for i in kw.argsort()[::-1][:3]]
    ai_top = [(chunks[i][0], chunks[i][1]) for i in ai.argsort()[::-1][:3]]
    kw_hits += (file, page) in kw_top
    ai_hits += (file, page) in ai_top
    if (file, page) not in ai_top:
        print("MISS:", question, "| expected", file, page, "| found", ai_top)

print(f"Keyword: {kw_hits}/{len(tests)}   AI: {ai_hits}/{len(tests)}")