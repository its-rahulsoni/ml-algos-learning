# =====================================================================
# numpy_toolkit_for_decision_tree.py
# Every numpy building block needed for Project 5 (Decision Trees).
# Run the file top to bottom. Each section prints labelled values.
# Data: the 8-row teaching dataset used throughout the project.
# =====================================================================

# load numpy, the library that gives us arrays and fast array operations
import numpy as np

# os lets us find the folder this script lives in (to save plots there)
import os

# matplotlib is the drawing library; plt is its usual short name
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# SECTION 1: ARRAYS, THE DATA WE WORK WITH
# ---------------------------------------------------------------------
print("\n===== SECTION 1: ARRAYS =====")

# radius of the 8 rows, stored as a 1D array (one number per row)
radius = np.array([10, 11, 12, 14, 15, 17, 18, 20])

# a second made-up feature (texture) so we can practise with 2 features
texture = np.array([20, 25, 19, 24, 22, 21, 26, 23])

# labels of the 8 rows, stored as an array of strings
labels = np.array(["B", "B", "B", "M", "B", "M", "M", "M"])

# column_stack glues 1D arrays side by side into a 2D array
# result: 8 rows (samples) and 2 columns (features). This is our X.
X = np.column_stack([radius, texture])

# y is the usual name for the labels array
y = labels

# print the radius array
print("radius: ", radius)

# print the labels array
print("labels: ", labels)

# print the 2D feature matrix X
print("X:\n", X)

# shape = (number of rows, number of columns). Here (8, 2)
print("X.shape: ", X.shape)

# len() of an array = number of rows (first dimension). Here 8
print("len(y): ", len(y))


# ---------------------------------------------------------------------
# SECTION 2: BOOLEAN MASKS (the heart of splitting)
# A mask holds ONE True/False PER ROW. Never radius values.
# ---------------------------------------------------------------------
print("\n===== SECTION 2: BOOLEAN MASKS =====")

# ask the question "radius <= 13 ?" for every row at once
# note: <= means equal values answer True (they go LEFT)
mask = radius <= 13

# the mask has 8 values, one per row: True where the answer is yes
print("mask (radius <= 13): ", mask)

# labels[mask] keeps the labels at positions where mask is True (LEFT group)
print("labels[mask]: ", labels[mask])

# ~ flips every True to False and every False to True
print("~mask: ", ~mask)

# labels[~mask] keeps the labels where the question was NO (RIGHT group)
print("labels[~mask]: ", labels[~mask])

# True counts as 1 and False as 0, so sum = number of rows going LEFT
print("mask.sum(): ", mask.sum())

# number of rows going RIGHT = total rows minus left rows
print("(~mask).sum(): ", (~mask).sum())

# the boundary case: radius 15 with the question "radius <= 15" is True
print("radius <= 15: ", radius <= 15)

# a mask on radius can also select the radius values themselves
print("radius[mask]: ", radius[mask])


# ---------------------------------------------------------------------
# SECTION 3: 2D INDEXING, X[:, j] AND X[mask]
# ---------------------------------------------------------------------
print("\n===== SECTION 3: 2D INDEXING =====")

# X[:, 0] means "all rows (the colon), column 0". That is the radius column
print("X[:, 0]: ", X[:, 0])

# X[:, 1] means "all rows, column 1". That is the texture column
print("X[:, 1]: ", X[:, 1])

# j is the feature index we loop over inside best_split
j = 0

# t is a candidate threshold we try
t = 13

# THE key line of the project: mask for the question "feature j <= t"
mask_j = X[:, j] <= t

# print that mask (same as before because j = 0 is radius and t = 13)
print("X[:, j] <= t with j=0, t=13: ", mask_j)

# X[mask_j] keeps whole ROWS (all columns) where mask is True
print("X[mask_j]:\n", X[mask_j])

# X[~mask_j] keeps whole ROWS where mask is False
print("X[~mask_j]:\n", X[~mask_j])

# the labels must be split with the SAME mask so rows and labels stay matched
y_left = y[mask_j]

# right side uses the flipped mask
y_right = y[~mask_j]

# show both label groups
print("y_left: ", y_left)
print("y_right: ", y_right)


# ---------------------------------------------------------------------
# SECTION 4: np.unique WITH return_counts
# ---------------------------------------------------------------------
print("\n===== SECTION 4: np.unique =====")

# the right group from the hand tree: rows 4 to 8
group = np.array(["M", "B", "M", "M", "M"])

# classes = distinct labels (sorted alphabetically)
# counts = how many times each appears, in the same order
classes, counts = np.unique(group, return_counts=True)

# print the distinct labels
print("classes: ", classes)

# print their counts (they must add up to the number of rows)
print("counts: ", counts)

# sanity check: counts add up to len(group)
print("counts.sum() == len(group): ", counts.sum() == len(group))

# np.unique WITHOUT return_counts gives sorted distinct values only
# we use this on feature values to find candidate thresholds
print("np.unique(radius): ", np.unique(radius))


# ---------------------------------------------------------------------
# SECTION 5: PROPORTIONS AND THE gini FUNCTION
# Gini = 1 - sum of pk squared
# ---------------------------------------------------------------------
print("\n===== SECTION 5: GINI =====")

# dividing an array by a number divides EVERY element (no loop needed)
p = counts / len(group)

# proportions of B and M in the group: [1 4] / 5 = [0.2 0.8]
print("p: ", p)

# ** 2 squares every element
print("p ** 2: ", p ** 2)

# np.sum adds all elements of the array
print("np.sum(p ** 2): ", np.sum(p ** 2))

# Gini is 1 minus that sum. Hand answer for this group: 0.32
print("gini by hand-lines: ", 1 - np.sum(p ** 2))


# gini(y_node): returns the Gini impurity of the labels in one node
def gini(y_node):
    # count how many rows of each class are in this node
    classes, counts = np.unique(y_node, return_counts=True)

    # turn counts into proportions pk
    p = counts / len(y_node)

    # Gini = 1 - sum of pk squared
    return 1 - np.sum(p ** 2)


# whole 8-row dataset: 4B and 4M, so expect 0.5
print("gini(y) (4B,4M): ", gini(y))

# a pure node: expect 0.0
print("gini(['M','M','M']): ", gini(np.array(["M", "M", "M"])))

# 3B and 1M: expect 0.375
print("gini(['B','B','M','B']): ", gini(np.array(["B", "B", "M", "B"])))

# the right group again: expect 0.32
print("gini(group): ", gini(group))


# ---------------------------------------------------------------------
# SECTION 6: PURE CHECK AND MAJORITY CLASS (leaf rules)
# ---------------------------------------------------------------------
print("\n===== SECTION 6: PURE CHECK AND MAJORITY =====")


# is_pure(y_node): True when every row has the same label
def is_pure(y_node):
    # if only 1 distinct label exists, the node is pure (Gini = 0)
    return len(np.unique(y_node)) == 1


# rows 6,7,8 are M,M,M: expect True
print("is_pure(['M','M','M']): ", is_pure(np.array(["M", "M", "M"])))

# rows 4,5 are M,B: expect False
print("is_pure(['M','B']): ", is_pure(np.array(["M", "B"])))


# majority_class(y_node): the label that appears most often
def majority_class(y_node):
    # classes are sorted alphabetically, counts follow the same order
    classes, counts = np.unique(y_node, return_counts=True)

    # np.argmax returns the POSITION of the biggest count
    # on a tie it returns the FIRST position = alphabetical first
    # that is exactly our tie rule (benign before malignant)
    return classes[np.argmax(counts)]


# argmax on its own: "position" of the largest value (first one on ties)
# np.argmax returns the position (index) of the largest value in an array, not the largest value itself. 
# Indexing starts at 0, so the first element is position 0, the second is position 1, and so on.
print("np.argmax([1 4]): ", np.argmax(np.array([1, 4])))

# argmax on a tie: returns 0 (the first)
print("np.argmax([2 2]): ", np.argmax(np.array([2, 2])))

# 1B and 4M: expect M
print("majority_class(group): ", majority_class(group))

# 2B and 1M: expect B
print("majority_class(['B','B','M']): ", majority_class(np.array(["B", "B", "M"])))

# tie 1M and 1B: expect B (alphabetical rule)
print("majority_class(['M','B']) tie: ", majority_class(np.array(["M", "B"])))


# ---------------------------------------------------------------------
# SECTION 7: CANDIDATE THRESHOLDS (midpoints of sorted unique values)
# ---------------------------------------------------------------------
print("\n===== SECTION 7: CANDIDATE THRESHOLDS =====")

# sorted distinct values of the radius column
vals = np.unique(X[:, 0])

# print them
print("vals: ", vals)

# vals[:-1] = every value except the LAST (the lower neighbour a)
print("vals[:-1]: ", vals[:-1])

# vals[1:] = every value except the FIRST (the upper neighbour b)
print("vals[1:]: ", vals[1:])

# pairing the two arrays position by position gives neighbours (a, b)
# midpoint = (a + b) / 2, done for every pair at once
thresholds = (vals[:-1] + vals[1:]) / 2

# expect 7 candidates: 10.5 11.5 13 14.5 16 17.5 19
print("thresholds: ", thresholds)

# n unique values give n - 1 candidates
print("len(vals), len(thresholds): ", len(vals), len(thresholds))


# ---------------------------------------------------------------------
# SECTION 8: WEIGHTED GINI AND REDUCTION FOR ONE SPLIT
# 3-step recipe: child Ginis, weighted Gini, reduction
# ---------------------------------------------------------------------
print("\n===== SECTION 8: ONE SPLIT SCORE =====")

# gini of the parent node (all 8 rows): 0.5
parent_gini = gini(y)

# print it
print("parent_gini: ", parent_gini)

# try the question "radius <= 13"
mask = X[:, 0] <= 13

# split the labels using the mask and its flip
y_left = y[mask]
y_right = y[~mask]

# number of rows in each child and in total
n_left = len(y_left)
n_right = len(y_right)
n_total = len(y)

# print the sizes
print("n_left, n_right, n_total: ", n_left, n_right, n_total)

# step 1: Gini of each child
g_left = gini(y_left)
g_right = gini(y_right)

# print the child Ginis (left is pure = 0.0, right is 0.32)
print("g_left: ", g_left)
print("g_right: ", g_right)

# step 2: weighted Gini = (left/total) * g_left + (right/total) * g_right
# note the brackets: (n_left / n_total) is the weight
weighted = (n_left / n_total) * g_left + (n_right / n_total) * g_right

# print the weighted Gini: (3/8)*0 + (5/8)*0.32 = 0.2
print("weighted: ", weighted)

# step 3: reduction = parent Gini - weighted Gini (ONE number)
reduction = parent_gini - weighted

# expect 0.3, matching the hand table for threshold 13
print("reduction: ", reduction)


# ---------------------------------------------------------------------
# SECTION 9: BEST SPLIT (loops over features and thresholds)
# Preview of E2, here only to show how the pieces fit together.
# ---------------------------------------------------------------------
# NOTE: The explanation of thismehtod is present in the file: learning_best_split_method.md
print("\n===== SECTION 9: BEST SPLIT PREVIEW =====")

# best_split(X, y): returns (best_feature, best_threshold, best_reduction)
def best_split(X, y):
    # Gini of the rows that reached this node
    parent = gini(y)

    # total rows in this node
    n = len(y)

    # start with "nothing found". -1 is lower than any real reduction
    best_feature = None
    best_threshold = None
    best_reduction = -1.0

    # loop over every feature (column index 0, 1, ...)
    # X.shape[1] = number of columns
    for j in range(X.shape[1]):

        # sorted distinct values of this feature
        vals = np.unique(X[:, j])

        # midpoints of neighbouring values = candidate thresholds
        thresholds = (vals[:-1] + vals[1:]) / 2

        # loop over every candidate threshold
        for t in thresholds:

            # mask for the question "feature j <= t"
            mask = X[:, j] <= t

            # labels going left and right
            y_left = y[mask]
            y_right = y[~mask]

            # weighted Gini of the two children
            weighted = (len(y_left) / n) * gini(y_left) + (len(y_right) / n) * gini(y_right)

            # reduction = parent minus weighted (one number)
            reduction = parent - weighted

            # tie rule: replace only if STRICTLY better (first best wins)
            if reduction > best_reduction:
                best_feature = j
                best_threshold = t
                best_reduction = reduction

    # hand the winner back
    return best_feature, best_threshold, best_reduction


# run it on the full 8 rows
# radius is column 0; expect feature 0, threshold 13.0, reduction 0.3
# (texture may not beat 0.3, so radius should win)
f, t, r = best_split(X, y)

# print each part of the result with a label
print("best feature: ", f)
print("best threshold: ", t)
print("best reduction: ", r)

# the right child only (rows 4 to 8): expect threshold 16, reduction 0.12
# we use radius only here to match the hand trace
f2, t2, r2 = best_split(X[~(X[:, 0] <= 13)][:, [0]], y[~(X[:, 0] <= 13)])
print("right child best feature: ", f2)
print("right child best threshold: ", t2)
print("right child best reduction: ", r2)


# ---------------------------------------------------------------------
# SECTION 10: ACCURACY (comparing predictions with truth)
# ---------------------------------------------------------------------
print("\n===== SECTION 10: ACCURACY =====")

# pretend predictions from the depth-1 tree (row 5 wrong)
pred = np.array(["B", "B", "B", "M", "M", "M", "M", "M"])

# == compares element by element and gives a True/False array
print("pred == y: ", pred == y)

# mean of True/False = fraction of Trues (True = 1, False = 0)
# 7 correct out of 8 = 0.875
print("accuracy (pred == y).mean(): ", (pred == y).mean())

# fraction of agreement between two prediction arrays uses the same idea
# (needed in Part H to compare my tree with sklearn)
pred_other = np.array(["B", "B", "B", "M", "B", "M", "M", "M"])
print("agreement (pred == pred_other).mean(): ", (pred == pred_other).mean())


# ---------------------------------------------------------------------
# SECTION 11: MESHGRID, RAVEL, RESHAPE + THE PLOT (for plot_boundary, Part G)
# Panel 1: tiny 3 x 2 grid so you can verify by hand.
# Panel 2: finer grid coloured by a simple rule = a mini plot_boundary.
# ---------------------------------------------------------------------
print("\n===== SECTION 11: MESHGRID =====")

# ----- PART A: the tiny grid (numbers only) -----

# x positions across and y positions up
gx = np.array([0, 1, 2])
gy = np.array([10, 20])

# meshgrid makes two 2D arrays: every (x, y) combination of the grid
xx, yy = np.meshgrid(gx, gy)

# xx repeats x values along each row
print("xx:\n", xx)

# yy repeats y values down each column
print("yy:\n", yy)

# shape of the grid: (2 rows, 3 columns)
print("xx.shape: ", xx.shape)

# ravel flattens a 2D array into a 1D list of values
print("xx.ravel(): ", xx.ravel())
print("yy.ravel(): ", yy.ravel())

# column_stack pairs them: one (x, y) row per grid point
grid_points = np.column_stack([xx.ravel(), yy.ravel()])

# this is what model.predict gets: shape (6, 2), 6 points, 2 features
print("grid_points:\n", grid_points)
print("grid_points.shape: ", grid_points.shape)

# pretend predictions: one answer per grid point (6 of them)
fake_pred = np.array([0, 1, 0, 1, 0, 1])

# reshape puts the flat predictions back into the grid shape
# contourf needs this 2D shape to colour the regions
print("fake_pred.reshape(xx.shape):\n", fake_pred.reshape(xx.shape))

# ----- PART B: a finer grid with a simple rule (mini plot_boundary) -----
# the "model" is a rule: class 1 if x > 1.0, else class 0
# this gives a blocky, axis-aligned boundary, like a depth-1 tree

# 50 x positions and 50 y positions between the same limits
fx = np.linspace(0, 2, 50)
fy = np.linspace(10, 20, 50)

# the fine grid: both arrays have shape (50, 50)
fxx, fyy = np.meshgrid(fx, fy)

# flatten and pair: shape (2500, 2). This is what model.predict receives
fine_points = np.column_stack([fxx.ravel(), fyy.ravel()])

# the rule predicts for every grid point: True where x > 1.0, then 0 or 1
fine_pred = (fine_points[:, 0] > 1.0).astype(int)

# reshape back to the grid shape so contourf can colour the regions
fine_pred_grid = fine_pred.reshape(fxx.shape)

# labelled prints of the shapes at each step
print("fine_points.shape: ", fine_points.shape)
print("fine_pred.shape: ", fine_pred.shape)
print("fine_pred_grid.shape: ", fine_pred_grid.shape)

# ----- PART C: draw both panels -----

# one figure with two side-by-side panels
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Panel 1: the 6 grid points, coloured by fake_pred
ax = axes[0]

# scatter the 6 points; c colours each one by its prediction (0 or 1)
ax.scatter(grid_points[:, 0], grid_points[:, 1], c=fake_pred, s=250,
           cmap="coolwarm", edgecolor="black")

# write the flat index (0 to 5) on each point to show the ravel order
for i, (px, py) in enumerate(grid_points):
    ax.text(px, py, str(i), ha="center", va="center", color="white",
            fontweight="bold")

# title and axis labels
ax.set_title("6 grid points (number = ravel order)")
ax.set_xlabel("x (like radius)")
ax.set_ylabel("y (like texture)")

# keep some room around the points
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(5, 25)

# Panel 2: contourf on the fine grid
ax = axes[1]

# contourf colours each region by the predicted class on the grid
ax.contourf(fxx, fyy, fine_pred_grid, alpha=0.4, cmap="coolwarm")

# draw a few grid points faintly so you can see the grid exists
ax.scatter(fine_points[::40, 0], fine_points[::40, 1], s=6, color="black")

# title and axis labels
ax.set_title("Fine grid + rule 'x > 1.0' = blocky boundary")
ax.set_xlabel("x (like radius)")
ax.set_ylabel("y (like texture)")

# tidy spacing between panels
plt.tight_layout()

# save the figure in the same folder as this script
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "meshgrid_plot.png")
plt.savefig(out_path, dpi=120)
print("saved plot to: ", out_path)

print("\nDone. Every line above is a tool we use in Parts E to H.")

# show the figure window (keep this last: the script waits until you close it)
plt.show()

print("\nDone. Every line above is a tool we use in Parts E to H.")


"""
Trace, one line at a time

Row	radius	radius<= 13	    mask
1	10	    yes	            True
2	11	    yes	            True
3	12	    yes	            True
4	14	    no	            False
5	15	    no	            False
6	17	    no	            False
7	18	    no	            False
8	20	    no	            False

print(mask) gives [ True True True False False False False False]

labels[mask] keeps only the positions with True, so rows 1, 2, 3: ['B' 'B' 'B']. This is the left group.

labels[~mask] keeps the other positions, rows 4 to 8: ['M' 'B' 'M' 'M' 'M']. This is the right group.

mask.sum() is 3, the number of rows going left.

What to remember: labels[mask] means “give me the labels of the rows where the question was yes”.
"""


# =====================================================================
# SECTION 12: THE REMAINING METHODS (append to numpy_toolkit_for_decision_tree.py)
# Uses gini, is_pure, majority_class and best_split already defined above.
#
# A tree is stored as nested dicts. Two kinds of node:
#   LEAF     : {"leaf": True,  "prediction": "B"}
#   QUESTION : {"leaf": False, "feature": 0, "threshold": 13.0,
#               "left": <node>, "right": <node>}
# =====================================================================
print("\n===== SECTION 12: BUILD TREE, PREDICT =====")


# ---------------------------------------------------------------------
# build_tree: TRAINING. Finds the questions and stores them.
# X = 2D feature array of the rows that reached this node
# y = labels of those same rows
# depth = how many questions were already asked to get here (root = 0)
# max_depth = allowed number of questions in a row (None = no limit)
# returns a node (a leaf dict or a question dict)
# ---------------------------------------------------------------------
def build_tree(X, y, depth=0, max_depth=None):

    # CHECK 1 (stopping rule 1): all rows have the same label -> leaf
    if is_pure(y):
        # the leaf answers with the one label that exists
        return {"leaf": True, "prediction": majority_class(y)}

    # CHECK 2 (stopping rule 2): used all allowed questions -> leaf
    # "max_depth is not None" lets max_depth=None mean "no limit"
    if max_depth is not None and depth >= max_depth:
        # the leaf answers with the majority label (ties: alphabetical first)
        return {"leaf": True, "prediction": majority_class(y)}

    # ask best_split for the best question for THIS group of rows
    feature, threshold, reduction = best_split(X, y)

    # safety rule: no split possible (all feature values identical) -> leaf
    if feature is None:
        return {"leaf": True, "prediction": majority_class(y)}

    # the mask for the winning question "feature <= threshold"
    mask = X[:, feature] <= threshold

    # RECURSION: same function again on each half, one level deeper
    # X[mask] keeps the LEFT rows, y[mask] keeps their labels (same mask!)
    left_node = build_tree(X[mask], y[mask], depth + 1, max_depth)

    # ~mask flips True/False, so X[~mask] keeps the RIGHT rows
    right_node = build_tree(X[~mask], y[~mask], depth + 1, max_depth)

    # store this question with its two sub-trees
    return {"leaf": False, "feature": feature, "threshold": threshold,
            "left": left_node, "right": right_node}


# ---------------------------------------------------------------------
# predict_one: PREDICTION for ONE row. Follows stored questions to a leaf.
# node = the tree (start at the root)
# row = 1D array: the feature values of one row, e.g. [14.8]
# returns the label stored in the leaf it reaches
# ---------------------------------------------------------------------
def predict_one(node, row):

    # keep walking down while we are standing on a QUESTION node
    while not node["leaf"]:

        # ask the stored question about this row: row[feature] <= threshold ?
        if row[node["feature"]] <= node["threshold"]:
            # yes (equal also goes LEFT): move to the left child
            node = node["left"]
        else:
            # no: move to the right child
            node = node["right"]

    # we are on a LEAF: its stored answer is the prediction
    return node["prediction"]


# ---------------------------------------------------------------------
# predict: PREDICTION for MANY rows. Calls predict_one for every row.
# tree = the root node returned by build_tree
# X = 2D array, one row per sample
# returns a numpy array of labels, one per row
# ---------------------------------------------------------------------
def predict(tree, X):

    # loop over every row of X, predict it, collect into a list, make array
    return np.array([predict_one(tree, row) for row in X])


# ---------------------------------------------------------------------
# print_tree: helper that prints a tree as indented text (for checking)
# node = a node of the tree, indent = how many spaces to put in front
# ---------------------------------------------------------------------
def print_tree(node, indent=""):

    # leaf: print its answer and stop
    if node["leaf"]:
        print(indent + "LEAF", node["prediction"])
        return

    # question node: print the question, then both branches indented
    print(indent + "feature " + str(node["feature"]) + " <= " + str(node["threshold"]) + " ?")
    print(indent + " yes:")
    print_tree(node["left"], indent + "    ")
    print(indent + " no:")
    print_tree(node["right"], indent + "    ")


# ---------------------------------------------------------------------
# TEST ON THE 8-ROW DATASET (radius only, to match the hand tree)
# ---------------------------------------------------------------------

# X8 must be 2D: 8 rows, 1 column. reshape(-1, 1) turns [..] into a column
X8 = np.array([10, 11, 12, 14, 15, 17, 18, 20]).reshape(-1, 1)

# the 8 labels
y8 = np.array(["B", "B", "B", "M", "B", "M", "M", "M"])

# print the shape to confirm it is (8, 1)
print("X8.shape: ", X8.shape)

# build and print the tree for several max_depth values
for md in [1, 2, 3, None]:
    # build the tree with this depth limit
    tree8 = build_tree(X8, y8, 0, md)
    # label, then the tree as indented text
    print("\n--- max_depth =", md, "---")
    print_tree(tree8)
    # training accuracy: fraction of rows predicted correctly
    print("train accuracy: ", (predict(tree8, X8) == y8).mean())

# predictions from the last chat, using the max_depth=3 tree
tree3 = build_tree(X8, y8, 0, 3)

# four new radius values as a 2D array (4 rows, 1 column)
new_rows = np.array([[14.8], [16.5], [14.2], [12]])

# expected from the hand tree: B, M, M, B
print("\npredictions for 14.8, 16.5, 14.2, 12: ", predict(tree3, new_rows))