"""
svm_hard_margin.py
Project 7: a linear, hard-margin SVM solved through its DUAL with cvxopt,
then compared with scikit-learn's SVC(kernel="linear", C=1e6).

Install once:
    pip install cvxopt scikit-learn matplotlib numpy

Run:
    python svm_hard_margin.py

Story map (the widening road):
    data -> dual problem -> solver -> pushes (alpha) -> keep touching dots
    -> w and b -> draw the road -> compare with scikit-learn
"""

import numpy as np                      # numpy: arrays and maths
import matplotlib.pyplot as plt         # matplotlib: drawing
from cvxopt import matrix, solvers      # cvxopt: the off-the-shelf QP solver
from sklearn.svm import SVC             # scikit-learn: the reference answer


# ---------------------------------------------------------------
# make_data
# Purpose: Build a tiny fake dataset: 2 features per dot, labels -1 or +1.
# Why (road story): We need red houses (y = -1) and blue houses (y = +1)
#   that do NOT mix. Only then does an empty road between them exist,
#   and the "widest road" question makes sense.
# Input:
#   n_per_class (int) : how many dots in each colour. Default 20.
#   seed        (int) : fixed number so the "random" dots repeat every run.
# Output:
#   X (numpy array, shape (2*n_per_class, 2)) : each row is one dot (x1, x2).
#   y (numpy array, shape (2*n_per_class,))   : labels, -1.0 red, +1.0 blue.
# ---------------------------------------------------------------
def make_data(n_per_class=20, seed=42):
    # Make a random number generator; the seed makes results repeatable
    rng = np.random.default_rng(seed)
    # Red dots: random points scattered around the centre (-2, -2)
    red = rng.normal(loc=[-2.0, -2.0], scale=0.6, size=(n_per_class, 2))
    # Blue dots: random points scattered around the centre (+2, +2)
    blue = rng.normal(loc=[2.0, 2.0], scale=0.6, size=(n_per_class, 2))
    # Stack red on top of blue into one table of dots
    X = np.vstack([red, blue])
    # Labels: first n_per_class dots are red (-1), the rest are blue (+1)
    y = np.hstack([-np.ones(n_per_class), np.ones(n_per_class)])
    # Safety check: the line x1 + x2 = 0 must put every dot on its own side
    assert np.all(y * (X[:, 0] + X[:, 1]) > 0), "Classes overlap!"
    # Hand the dots and labels back
    return X, y


# ---------------------------------------------------------------
# build_qp_matrices
# Purpose: Rewrite the SVM dual in the shape cvxopt expects:
#     minimize   (1/2) a^T P a + q^T a
#     subject to G a <= h     and     A a = b
#   where a is the vector of pushes (alpha).
# Why (road story): The dual says "choose the pushes that give the best
#   score, with pushes >= 0 and pushes balancing out". cvxopt only
#   understands that sentence in matrix form, so we translate it:
#     P_ij = y_i y_j (x_i . x_j) : how much dots i and j "interact"
#     q    = -1 for every dot    : flips "maximize sum(alpha)" into "minimize"
#     G, h = -identity, 0        : -alpha <= 0, meaning alpha >= 0
#     A, b = row of labels, 0    : sum(alpha_i * y_i) = 0 (the balance rule)
# Input:
#   X (numpy array, shape (n, 2)) : dots.
#   y (numpy array, shape (n,))   : labels, -1.0 or +1.0.
# Output:
#   P (cvxopt matrix, n x n), q (n x 1), G (n x n), h (n x 1),
#   A (1 x n), b (1 x 1). All are float ('d') cvxopt matrices.
# ---------------------------------------------------------------
def build_qp_matrices(X, y):
    # n = number of dots
    n = X.shape[0]
    # Gram table: entry (i, j) is the dot product x_i . x_j
    K = X @ X.T
    # Multiply by y_i * y_j for every pair (outer product of labels)
    P = np.outer(y, y) * K
    # q: a column of -1 (because we minimize -sum(alpha))
    q = -np.ones(n)
    # G: minus identity, so G a <= h reads -alpha_i <= 0
    G = -np.eye(n)
    # h: a column of zeros
    h = np.zeros(n)
    # A: one row holding the labels, so A a = sum(y_i * alpha_i)
    A = y.reshape(1, -1)
    # b: the balance target, 0
    b = np.zeros(1)
    # cvxopt needs its own matrix type, and floats ('d')
    return (matrix(P, tc='d'), matrix(q, tc='d'), matrix(G, tc='d'),
            matrix(h, tc='d'), matrix(A, tc='d'), matrix(b, tc='d'))


# ---------------------------------------------------------------
# solve_dual
# Purpose: Hand P, q, G, h, A, b to cvxopt and get the best pushes alpha.
# Why (road story): This is the "let the computer find the widest road"
#   step. We never solve the QP ourselves; the solver does it.
# Input:
#   P, q, G, h, A, b : cvxopt matrices from build_qp_matrices.
# Output:
#   alpha (numpy array, shape (n,)) : the push of every dot, each >= 0.
# ---------------------------------------------------------------
def solve_dual(P, q, G, h, A, b):
    # Keep the solver quiet (no iteration table)
    solvers.options['show_progress'] = False
    # Tight tolerances so far-away dots get pushes extremely close to 0
    solvers.options['abstol'] = 1e-10
    solvers.options['reltol'] = 1e-10
    solvers.options['feastol'] = 1e-10
    # Ask cvxopt to solve the quadratic program
    solution = solvers.qp(P, q, G, h, A, b)
    # Check that the solver really found an optimum
    assert solution['status'] == 'optimal', "Solver status: " + solution['status']
    # Turn the cvxopt column into a flat numpy array
    return np.array(solution['x']).flatten()


# ---------------------------------------------------------------
# recover_w_b
# Purpose: Turn the pushes alpha back into the road: w, b, support vectors.
# Why (road story): The solver gave us pushes, not a road. Houses with a
#   push above ~0 are the ones touching the road (support vectors).
#   w = sum(alpha_i y_i x_i) rebuilds the road's direction, and any
#   support vector gives b through b = y_s - w . x_s.
# Input:
#   alpha (numpy array, shape (n,))   : pushes from the solver.
#   X     (numpy array, shape (n, 2)) : dots.
#   y     (numpy array, shape (n,))   : labels.
#   tol   (float)                     : pushes above this count as "> 0".
# Output:
#   w      (numpy array, shape (2,))  : road direction / weights.
#   b      (float)                    : road shift.
#   sv_idx (numpy array of ints)      : row numbers of the support vectors.
# ---------------------------------------------------------------
def recover_w_b(alpha, X, y, tol=1e-5):
    # Support vectors: dots whose push is clearly above zero
    sv_idx = np.where(alpha > tol)[0]
    # w = sum over dots of alpha_i * y_i * x_i (far dots add 0)
    w = (alpha * y) @ X
    # For each support vector s: b_s = y_s - w . x_s
    b_values = y[sv_idx] - X[sv_idx] @ w
    # Average them to smooth tiny numerical noise
    b = float(np.mean(b_values))
    # Return the road
    return w, b, sv_idx


# ---------------------------------------------------------------
# fit_sklearn
# Purpose: Fit scikit-learn's linear SVC with a huge C (almost hard margin).
# Why (road story): This is our answer key. If our road and
#   support vectors roughly match, our dual code is right.
# Input:
#   X (numpy array, shape (n, 2)), y (numpy array, shape (n,)).
# Output:
#   w      (numpy array, shape (2,)) : road direction from sklearn.
#   b      (float)                   : road shift from sklearn.
#   sv_idx (numpy array of ints)     : support vector row numbers (sorted).
# ---------------------------------------------------------------
def fit_sklearn(X, y):
    # C = 1e6 means "breaking the road rules costs a fortune" = hard margin
    model = SVC(kernel="linear", C=1e6)
    # Learn from the data
    model.fit(X, y)
    # coef_ is a 1 x 2 table; take its only row as w
    w = model.coef_[0]
    # intercept_ is a length-1 array; take its only value as b
    b = float(model.intercept_[0])
    # support_ holds the row numbers of the support vectors
    sv_idx = np.sort(model.support_)
    # Return the road
    return w, b, sv_idx


# ---------------------------------------------------------------
# draw_road
# Purpose: Draw one road (centre line f = 0, edges f = +1 and f = -1)
#   on a given set of axes.
# Why (road story): A picture shows whether the road really is the widest
#   one and whether the touching dots sit on the edges.
# Input:
#   ax     (matplotlib Axes)         : where to draw.
#   w      (numpy array, shape (2,)) : road direction.
#   b      (float)                   : road shift.
#   color  (str)                     : colour of the centre line.
#   label  (str)                     : legend text for the centre line.
#   edges  (bool)                    : also draw the two dashed edges?
# Output: None (draws on ax).
# ---------------------------------------------------------------
def draw_road(ax, w, b, color, label, edges=True):
    # x1 positions along the bottom of the picture
    xs = np.linspace(-5, 5, 100)
    # For each level c (0 = centre, +1 and -1 = edges) solve w1*x1 + w2*x2 + b = c for x2
    levels = [(0, '-', label)]
    if edges:
        levels += [(1, '--', None), (-1, '--', None)]
    for c, style, lab in levels:
        # x2 = (c - b - w1*x1) / w2
        x2 = (c - b - w[0] * xs) / w[1]
        # Draw the line
        ax.plot(xs, x2, style, color=color, linewidth=2 if c == 0 else 1,
                alpha=1.0 if c == 0 else 0.6, label=lab)


# ---------------------------------------------------------------
# plot_results
# Purpose: Show (1) our SVM and (2) our SVM next to scikit-learn's.
# Why (road story): Step 1 shows the road and the amber-ringed houses
#   touching it. Step 2 checks our road against the answer key.
# Input:
#   X, y                 : dots and labels.
#   w, b, sv_idx         : our road and support vectors.
#   w_sk, b_sk, sv_sk    : scikit-learn's road and support vectors.
# Output: None (shows a window and saves svm_comparison.png).
# ---------------------------------------------------------------
def plot_results(X, y, w, b, sv_idx, w_sk, b_sk, sv_sk):
    # Two pictures side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    for ax in axes:
        # Red dots (y = -1) and blue dots (y = +1)
        ax.scatter(X[y == -1, 0], X[y == -1, 1], c='red', s=40, label='red (-1)')
        ax.scatter(X[y == +1, 0], X[y == +1, 1], c='blue', s=40, label='blue (+1)')
        # Same visible window in both pictures
        ax.set_xlim(-4.5, 4.5)
        ax.set_ylim(-4.5, 4.5)
        ax.set_xlabel('x1')
        ax.set_ylabel('x2')
        ax.set_aspect('equal')

    # Left picture: our own SVM
    ax = axes[0]
    draw_road(ax, w, b, 'teal', 'our boundary (f = 0)')
    # Amber rings around our support vectors
    ax.scatter(X[sv_idx, 0], X[sv_idx, 1], s=220, facecolors='none',
               edgecolors='orange', linewidths=2.5, label='our support vectors')
    ax.set_title('Our dual SVM (cvxopt)\nroad width = %.3f' % (2 / np.linalg.norm(w)))
    ax.legend(loc='upper left')

    # Right picture: both boundaries together
    ax = axes[1]
    draw_road(ax, w, b, 'teal', 'ours', edges=False)
    draw_road(ax, w_sk, b_sk, 'purple', 'scikit-learn', edges=False)
    # Ring ours (orange) and sklearn's (green, a bit bigger) support vectors
    ax.scatter(X[sv_idx, 0], X[sv_idx, 1], s=220, facecolors='none',
               edgecolors='orange', linewidths=2.5, label='our SVs')
    ax.scatter(X[sv_sk, 0], X[sv_sk, 1], s=380, facecolors='none',
               edgecolors='green', linewidths=1.5, label='sklearn SVs')
    ax.set_title('Ours vs scikit-learn')
    ax.legend(loc='upper left')

    # Tidy, save, show
    plt.tight_layout()
    plt.savefig('svm_comparison.png', dpi=130)
    plt.show()


# ---------------------------------------------------------------
# main
# Purpose: Run the whole pipeline from data to comparison.
# Why (road story): Walks the full story: houses -> dual -> pushes ->
#   road -> picture -> answer-key check.
# Input: none.
# Output: None (prints numbers, draws pictures).
# ---------------------------------------------------------------
def main():
    # 1. Make the red and blue houses
    X, y = make_data()
    print("--- Our data ---")
    print("X =", X, " \ny =", y)

    # 2. Write the dual in cvxopt's shape
    P, q, G, h, A, b_qp = build_qp_matrices(X, y)

    # 3. Let the solver find the pushes alpha
    alpha = solve_dual(P, q, G, h, A, b_qp)

    # 4. Rebuild the road from the pushes
    w, b, sv_idx = recover_w_b(alpha, X, y)

    # 5. Fit the answer key
    w_sk, b_sk, sv_sk = fit_sklearn(X, y)

    # 6. Print the comparison
    print("--- Our dual SVM (cvxopt) ---")
    print("w =", np.round(w, 4), " b =", round(b, 4))
    print("road width 2/||w|| =", round(2 / np.linalg.norm(w), 4))
    print("support vector rows:", sv_idx.tolist())
    print("check: sum(alpha*y) =", round(float(alpha @ y), 8), "(should be ~0)")
    print("check: min y*f(x)   =", round(float(np.min(y * (X @ w + b))), 4),
          "(should be ~1)")
    print("--- scikit-learn SVC(kernel='linear', C=1e6) ---")
    print("w =", np.round(w_sk, 4), " b =", round(b_sk, 4))
    print("road width 2/||w|| =", round(2 / np.linalg.norm(w_sk), 4))
    print("support vector rows:", sv_sk.tolist())
    print("--- Differences ---")
    print("max |w - w_sk| =", round(float(np.max(np.abs(w - w_sk))), 6))
    print("|b - b_sk|     =", round(abs(b - b_sk), 6))
    print("same support vectors?", set(sv_idx.tolist()) == set(sv_sk.tolist()))

    # 7. Draw everything
    plot_results(X, y, w, b, sv_idx, w_sk, b_sk, sv_sk)


# Run main only when this file is run directly
if __name__ == "__main__":
    main()