"""
=====================================================================
PCA FROM SCRATCH WITH NUMPY  (item 3 of the PCA maths course)
=====================================================================

WHAT THIS FILE DOES (read this first, a year from now)
    It turns the hand calculations from the course into a few lines of
    code, on a tiny dataset (5 students, 4 features).

    The recipe, in the same order as the course:
        1. Standardize the data (z-scores)         -> every feature has mean 0, spread 1
        2. Build the covariance matrix C by hand   -> C = (Zᵀ · Z) ÷ n
        3. Eigen-decompose C with np.linalg.eig    -> C · u = λ · u
        4. Sort eigenvalues from biggest to smallest
        5. Project the data onto the top 2 eigenvectors -> the "scores" (t = Z · u)
        6. Sanity checks that prove the maths is right

KEY IDEAS TO REMEMBER (everything else is just bookkeeping)
    * Variance is information. PCA looks for the direction with the most variance.
    * That direction u (length 1) is the eigenvector of C with the biggest eigenvalue λ.
    * The variance of the data along u is exactly λ.
    * np.linalg.eig does the heavy algebra (the quadratic formula etc.) for us.
      The hand calculations in the course exist only so this is not a black box.
    * Signs: u and −u are the same direction. Scores just mirror. Nothing breaks.
    * This file divides by n (same as our hand calculation).
      np.cov and scikit-learn's PCA divide by n − 1, so their eigenvalues are
      larger by the factor n ÷ (n − 1). For n = 5 that factor is 1.25. (Item 5.)
      
"""

import numpy as np  # numpy gives us arrays, matrix multiplication and eigen-solvers


# ---------------------------------------------------------------------
# METHOD 1: load_data
# ---------------------------------------------------------------------
# GOAL
#   Provide a tiny, fixed dataset so every run gives identical numbers.
#   Rows are students (n = 5), columns are features (d = 4).
#   Height and arm span are the same data as our hand example (they move
#   together, so they should merge into one big component). Weight also moves
#   with them. Exam score is deliberately unrelated, so it should show up as a
#   separate direction.
#
# RETURNS
#   feature_names : list of 4 column names
#   X             : numpy array of shape (5, 4), the raw numbers
# ---------------------------------------------------------------------
def load_data():
    feature_names = ["height", "arm_span", "weight", "exam_score"]  # names of the 4 columns
    X = np.array([                      # build the raw data table, one row per student
        [150.0, 151.0, 50.0, 70.0],     # student A: height, arm span, weight, exam score
        [160.0, 162.0, 58.0, 55.0],     # student B
        [170.0, 169.0, 66.0, 80.0],     # student C
        [180.0, 181.0, 77.0, 60.0],     # student D
        [190.0, 192.0, 85.0, 65.0],     # student E
    ])
    return feature_names, X             # hand both back to the caller


# ---------------------------------------------------------------------
# METHOD 2: standardize
# ---------------------------------------------------------------------
# GOAL
#   Turn every column into z-scores: z = (value − average) ÷ spread.
#   WHY: height is measured in cm and weight in kg. Without this, the feature
#   with the biggest numbers would dominate the variance just because of its
#   units. After standardizing, every feature has average 0 and variance 1,
#   so the comparison is fair.
#   Note: the spread uses ÷ n (ddof=0) to match our hand calculation.
#
# INPUT   X : raw data, shape (n, d)
# RETURNS
#   Z     : standardized data, shape (n, d)
#   means : the d column averages (kept so we can undo or reuse the scaling)
#   stds  : the d column spreads (square root of variance)
# ---------------------------------------------------------------------
def standardize(X):
    means = X.mean(axis=0)              # average of each column (axis=0 means "down the rows")
    stds = X.std(axis=0)                # spread of each column, dividing by n (ddof=0 is the default)
    Z = (X - means) / stds              # subtract the average, then divide by the spread, column by column
    return Z, means, stds               # return the z-scores plus the numbers used to make them


# ---------------------------------------------------------------------
# METHOD 3: covariance_matrix
# ---------------------------------------------------------------------
# GOAL
#   Build the covariance matrix C by hand, not with np.cov.
#   Entry C[i, j] = average of (z_i × z_j) over all students.
#   The diagonal holds the variances, the off-diagonal holds the covariances.
#   In matrix form that is simply  C = (Zᵀ · Z) ÷ n.
#   Because Z is already standardized, C here is also the correlation matrix,
#   and its diagonal is all 1s, so the total variance equals d (here 4).
#
# INPUT   Z : standardized data, shape (n, d)
# RETURNS C : covariance matrix, shape (d, d), symmetric
# ---------------------------------------------------------------------
def covariance_matrix(Z):
    n = Z.shape[0]                      # number of students (rows)
    C = (Z.T @ Z) / n                   # Zᵀ times Z adds up z_i × z_j over students, then ÷ n averages it
    return C                            # d × d table of variances and covariances


# ---------------------------------------------------------------------
# METHOD 4: eigen_sorted
# ---------------------------------------------------------------------
# GOAL
#   Solve C · u = λ · u for all eigenvalues and eigenvectors, then sort them
#   from the biggest eigenvalue to the smallest.
#   np.linalg.eig does what we did by hand for 2 × 2 (the quadratic formula),
#   but for any size.
#   numpy returns them in no particular order, so sorting is essential:
#   "top component" must mean "most variance".
#
# INPUT   C : covariance matrix, shape (d, d)
# RETURNS
#   eigenvalues  : 1-D array of d numbers, biggest first
#   eigenvectors : d × d array. Each COLUMN is one eigenvector (length 1),
#                  in the same order as the eigenvalues.
# ---------------------------------------------------------------------
def eigen_sorted(C):
    eigenvalues, eigenvectors = np.linalg.eig(C)    # the heavy lifting: all λ and all u at once
    eigenvalues = eigenvalues.real                  # C is symmetric so values are real; drop any tiny 0j parts
    eigenvectors = eigenvectors.real                # same clean-up for the eigenvectors
    order = np.argsort(eigenvalues)[::-1]           # positions that sort λ from biggest to smallest
    eigenvalues = eigenvalues[order]                # reorder the eigenvalues
    eigenvectors = eigenvectors[:, order]           # reorder the columns to match (columns, so ':, order')
    return eigenvalues, eigenvectors                # sorted pair, ready to use


# ---------------------------------------------------------------------
# METHOD 5: project
# ---------------------------------------------------------------------
# GOAL
#   Compute the scores: the "shadow" of every student on the top k directions.
#   This is the dot product t = Z · u from the course, done for all students
#   and all k directions at once with one matrix multiplication.
#   The result is the dataset described by k numbers per student instead of d.
#
# INPUT
#   Z            : standardized data, shape (n, d)
#   eigenvectors : sorted eigenvectors as columns, shape (d, d)
#   k            : how many components to keep (we use 2)
# RETURNS scores : shape (n, k). Column 0 is the score on u1, column 1 on u2.
# ---------------------------------------------------------------------
def project(Z, eigenvectors, k):
    W = eigenvectors[:, :k]             # keep only the first k columns (the top k directions)
    scores = Z @ W                      # each student's dot product with each kept direction
    return scores                       # n × k table of scores


# ---------------------------------------------------------------------
# METHOD 6: variance_explained
# ---------------------------------------------------------------------
# GOAL
#   Turn eigenvalues into "how much of the total information does each
#   direction carry". proportion = eigenvalue ÷ total, cumulative = running total.
#   Rule from the course: keep the smallest number of directions whose
#   cumulative proportion reaches the target (for example 90% or 95%).
#
# INPUT   eigenvalues : sorted eigenvalues
# RETURNS
#   proportions : each λ ÷ sum of all λ
#   cumulative  : running total of the proportions
# ---------------------------------------------------------------------
def variance_explained(eigenvalues):
    total = eigenvalues.sum()           # total variance = sum of all eigenvalues
    proportions = eigenvalues / total   # each direction's share of the total
    cumulative = np.cumsum(proportions) # running total: after 1, after 2, ... components
    return proportions, cumulative      # both arrays, same length as eigenvalues


# ---------------------------------------------------------------------
# METHOD 7: check_top_variance   (SANITY CHECK 1)
# ---------------------------------------------------------------------
# GOAL
#   Prove the key claim from the Lagrange result: the variance of the scores
#   along an eigenvector equals its eigenvalue. If this prints True, our
#   standardize → covariance → eig → project pipeline is consistent.
#   (Variance here divides by n, matching how C was built.)
#
# INPUT
#   scores      : output of project()
#   eigenvalues : sorted eigenvalues
# RETURNS (variance_of_scores, eigenvalue, matches) for the top direction
# ---------------------------------------------------------------------
def check_top_variance(scores, eigenvalues):
    var_scores = scores[:, 0].var()                         # variance of the scores on u1 (÷ n by default)
    top_lambda = eigenvalues[0]                             # the biggest eigenvalue
    matches = bool(np.isclose(var_scores, top_lambda))      # True if equal up to rounding error
    return var_scores, top_lambda, matches                  # report all three


# ---------------------------------------------------------------------
# METHOD 8: check_random_directions   (SANITY CHECK 2)
# ---------------------------------------------------------------------
# GOAL
#   Show that no other direction beats the top eigenvector.
#   We try many random directions of length 1, measure the variance of the
#   data's shadow on each, and confirm the best random one is still below
#   (or equal to) the top eigenvalue. This is the "maximizes the shadow
#   variance" claim, tested by brute force.
#
# INPUT
#   Z          : standardized data, shape (n, d)
#   top_lambda : the biggest eigenvalue
#   trials     : how many random directions to try
#   seed       : fixed seed so the result is repeatable
# RETURNS (best_random_variance, never_beats) where never_beats is True/False
# ---------------------------------------------------------------------
def check_random_directions(Z, top_lambda, trials=10000, seed=0):
    d = Z.shape[1]                                              # number of features
    rng = np.random.default_rng(seed)                           # random number generator with a fixed seed
    dirs = rng.normal(size=(trials, d))                         # random vectors, one per row
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)   # divide each by its length so every length = 1
    shadows = Z @ dirs.T                                        # shadow of every student on every random direction
    variances = shadows.var(axis=0)                             # variance of the shadows, one per direction
    best = variances.max()                                      # the best any random direction managed
    never_beats = bool(best <= top_lambda + 1e-9)               # True if nobody beat the eigenvalue
    return best, never_beats                                    # report both


# ---------------------------------------------------------------------
# METHOD 9: hand_vs_numpy_2d
# ---------------------------------------------------------------------
# GOAL
#   Show the hand calculation from the course becoming a few lines of code.
#   Our 2 × 2 matrix C = [200 202 ; 202 205.2] (height and arm span, deviations
#   in cm, ÷ n). By hand we got:
#       λ² − 405.2 λ + 236 = 0   (a = 1, b = −405.2, c = 236)
#       λ1 = 404.6167, λ2 = 0.5833
#   Here we do the quadratic formula in code and compare with np.linalg.eig.
#
# RETURNS (hand_roots, numpy_roots), both sorted biggest first
# ---------------------------------------------------------------------
def hand_vs_numpy_2d():
    C2 = np.array([[200.0, 202.0],
                   [202.0, 205.2]])                 # the covariance matrix from the hand example
    a = 1.0                                         # coefficient of λ²
    b = -(C2[0, 0] + C2[1, 1])                      # −(sum of the diagonal) = −405.2
    c = C2[0, 0] * C2[1, 1] - C2[0, 1] * C2[1, 0]   # 200 × 205.2 − 202 × 202 = 41040 − 40804 = 236
    disc = b * b - 4 * a * c                        # discriminant b² − 4ac = 163243.04
    root = np.sqrt(disc)                            # square root of the discriminant = 404.0335
    hand_roots = np.array([(-b + root) / (2 * a),   # bigger root:  (−b + √disc) ÷ 2a
                           (-b - root) / (2 * a)])  # smaller root: (−b − √disc) ÷ 2a
    numpy_roots = np.sort(np.linalg.eig(C2)[0].real)[::-1]  # let numpy do it, keep real parts, biggest first
    return hand_roots, numpy_roots                  # they should agree


# ---------------------------------------------------------------------
# METHOD 10: main
# ---------------------------------------------------------------------
# GOAL
#   Run the whole pipeline in order and print every important number so
#   the output can be compared with the course notes.
# ---------------------------------------------------------------------
def main():
    np.set_printoptions(precision=4, suppress=True)         # print 4 decimals, no scientific notation

    names, X = load_data()                                  # step 0: get the raw data
    print("Features:", names)                               # remind us which column is which
    print("Raw data X (rows = students):\n", X, "\n")       # show the raw table

    Z, means, stds = standardize(X)                         # step 1: z-scores
    print("Column averages:", means)                        # the averages that were subtracted
    print("Column spreads :", stds)                         # the spreads that were divided by
    print("Z (standardized):\n", Z, "\n")                   # the standardized table

    C = covariance_matrix(Z)                                # step 2: covariance (= correlation) matrix
    print("Covariance matrix C:\n", C)                      # diagonal should be 1s
    print("Total variance (trace of C):", np.trace(C), "\n")  # should equal the number of features, 4

    eigenvalues, eigenvectors = eigen_sorted(C)             # steps 3 and 4: eig, then sort
    print("Eigenvalues (biggest first):", eigenvalues)      # the variance along each direction
    print("Eigenvectors (columns, same order):\n", eigenvectors, "\n")  # u1, u2, u3, u4 as columns

    proportions, cumulative = variance_explained(eigenvalues)   # share of information per direction
    print("Proportion of variance:", proportions)           # each λ ÷ total
    print("Cumulative proportion :", cumulative, "\n")      # running total

    scores = project(Z, eigenvectors, k=2)                  # step 5: keep the top 2 directions
    print("Scores on top 2 components (rows = students):\n", scores, "\n")  # the new 2-number description

    var_scores, top_lambda, ok = check_top_variance(scores, eigenvalues)    # sanity check 1
    print(f"Check 1: variance of scores on u1 = {var_scores:.4f}, "
          f"top eigenvalue = {top_lambda:.4f}, equal? {ok}")

    best, never_beats = check_random_directions(Z, top_lambda)              # sanity check 2
    print(f"Check 2: best of 10000 random directions = {best:.4f}, "
          f"top eigenvalue = {top_lambda:.4f}, never beaten? {never_beats}\n")

    hand, numpy_vals = hand_vs_numpy_2d()                   # hand calculation vs numpy on the 2 × 2 example
    print("Hand quadratic formula :", hand)                 # should be 404.6167, 0.5833
    print("np.linalg.eig          :", numpy_vals)           # should be the same two numbers


if __name__ == "__main__":      # run main() only when this file is executed directly
    main()                      # start the pipeline