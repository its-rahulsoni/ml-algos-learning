"""
micrograd_from_scratch.py
=========================

Manual backpropagation walkthrough (micrograd, built from scratch).

STUDY MATERIAL
--------------
Andrej Karpathy's lecture on building micrograd (neural networks and backpropagation):
    https://www.youtube.com/watch?v=VMj-3S1tku0
Timestamps referenced inside this file: ~28:00 (example 1) and ~01:03:00 (example 2).

WHAT THIS SCRIPT DOES
---------------------
Part 1  : Slope (derivative) of an ordinary Python function, estimated numerically.
Part 2  : Slope of a function with several inputs (d = a*b + c) with respect to each input.
Part 3  : Introduces the Value class, a number that remembers how it was computed.
Part 4  : Example 1 - hand-computed backpropagation for  L = (a*b + c) * f   (+ graph picture).
Part 5  : Numeric cross-check of one hand-computed gradient, plus one "nudge" (optimization) step.
Part 6  : The tanh activation function, plotted.
Part 7  : Example 2 - hand-computed backpropagation for one neuron:
                      o = tanh(x1*w1 + x2*w2 + b)                (+ graph picture).

FILES THAT MUST SIT IN THE SAME FOLDER
--------------------------------------
Value.py
    Defines class Value with: data, grad, label, _prev, _op, __add__, __mul__ and tanh().
graphviz_visualize.py
    Defines draw_dot(root) which walks the computation graph backwards from `root`
    and returns a graphviz Digraph (each node shows: label | data | grad).

REQUIREMENTS
------------
Python packages : numpy, matplotlib, graphviz
System program  : the Graphviz binary ("dot"). On macOS:  brew install graphviz

HOW TO RUN
----------
    python micrograd_from_scratch.py

Things to expect while it runs:
  * plt.show() BLOCKS the script. Close each matplotlib window to let the script continue.
  * dot.render(..., view=True) writes files into the current working directory and opens the SVG:
        graph_output.svg           (+ an extension-less file "graph_output" = the DOT source text)
        formula_graph_output.svg   (+ an extension-less file "formula_graph_output")

VOCABULARY USED THROUGHOUT (read this first if you come back after a long time)
-------------------------------------------------------------------------------
Forward pass       : computing the final output (L or o) from the inputs, step by step.
Backward pass      : walking the same steps in reverse to compute every node's gradient.
Gradient (.grad)   : the derivative of the FINAL output with respect to this node.
                     Meaning: "if I nudge this node up by a tiny amount, the final output changes
                     by (gradient x that amount)". Positive grad = output goes up, negative = down,
                     zero = no influence at all.
Local derivative   : the derivative of one operation's output with respect to one of its own inputs
                     (looking at just that single operation, ignoring the rest of the graph).
Chain rule         : node.grad = (local derivative) x (grad of the node that consumes it).
                     This one rule is the whole of backpropagation.
Leaf node          : an input or parameter that was not computed from anything else (a, b, c, f,
                     x1, x2, w1, w2, b-bias). Leaves are what we later adjust to improve the output.

THREE LOCAL-DERIVATIVE RULES USED BY HAND IN THIS FILE
------------------------------------------------------
  Addition       out = x + y     ->  x.grad = out.grad          y.grad = out.grad
                                     (a plus sign just "copies" the gradient to both inputs)
  Multiplication out = x * y     ->  x.grad = y.data * out.grad     y.grad = x.data * out.grad
                                     (each input's gradient is the OTHER input's value)
  tanh           out = tanh(n)   ->  n.grad = (1 - out.data**2) * out.grad

NOTE: gradients here are assigned with "=" because every node is used exactly once. If a node feeds
into more than one operation, its gradient contributions must be ACCUMULATED with "+=".
"""

import math                      # standard maths library (not used directly in this script, but
                                 # Value.tanh() in Value.py relies on math.exp, so it is kept here)
import numpy as np               # numerical arrays; used for building ranges of x values
import matplotlib.pyplot as plt  # plotting library, used for the f(x) and tanh(x) graphs

from Value import Value                  # our own scalar class that tracks how each number was made
from graphviz_visualize import draw_dot  # helper that draws a computation graph (needs Graphviz)


# =============================================================================
# PART 1: A plain function and its slope (derivative)
# =============================================================================

def f(x):
    """
    Example function used to demonstrate derivatives:   f(x) = 3x^2 - 4x + 5   (a parabola).

    Pen-and-paper derivative:  f'(x) = 6x - 4,  so at x = 3 the true slope is 6*3 - 4 = 14.
    Works for a single float and, thanks to numpy, for a whole array of floats at once.
    """
    return 3*x**2 -4*x + 5

# Sanity check of the function: 3*9 - 4*3 + 5 = 27 - 12 + 5 = 20.
print("f(3.0): ", f(3.0))

# Build 40 evenly spaced x values: -5.0, -4.75, -4.5, ..., 4.75 (np.arange excludes the end value 5).
xs = np.arange(-5, 5, 0.25)
print("xs: \n", xs);

# Apply f to every x at once (numpy "vectorised" maths), giving the matching y values.
ys = f(xs)
print("ys: \n", ys)

# Draw the curve of f(x). The lowest point (the bottom of the bowl) is where the slope is zero.
plt.plot(xs, ys)
plt.show()   # Opens a window. The script PAUSES here until you close it.


# --- Numerical derivative: "rise over run" using a tiny step --------------------------------------
# Idea: the slope at x is how much f changes when x is nudged slightly, divided by the nudge size.
#       slope = (f(x + h) - f(x)) / h        as h gets very small.
h = 0.0001   # the tiny nudge ("run"). Small enough to approximate the true slope, large enough to
             # avoid floating-point rounding trouble.
x = 3.0      # the point at which we want the slope

derivative = ((f(x + h) - f(x))/ h)
# Prints roughly 14.0003 (true answer 14). Positive slope: increasing x slightly increases f.
print("derivative: ", derivative)


###########################
# =============================================================================
# PART 2: Slope of a function with several inputs: d = a*b + c
# =============================================================================
# With several inputs we ask the same question once per input:
#   "If I nudge ONLY this input by h, how much does d change?"
# Pen-and-paper answers (what the numbers below should approximate):
#   dd/da = b = -3.0       dd/db = a = 2.0       dd/dc = 1.0

a = 2.0
b = -3.0
c = 10.0
d = a*b + c                # (2 * -3) + 10 = 4.0
print("d: ", d)

# Finding derivative of d wrt each one of a, b and c ....

# ---- Slope with respect to a ------------------------------------------------
print("\nFinding derivative wrt - a")
d1 = a*b + c               # d BEFORE the nudge (baseline) = 4.0
a += h                     # nudge only 'a' upward: a becomes 2.0001
d2 = a*b + c               # d AFTER the nudge = 2.0001 * -3 + 10 = 3.9997
print("d1: ", d1)
print("d2: ", d2)
print("Slope (wrt 'a'): ", (d2 - d1) / h)   # ~ -3.0 (equals b, as the pen-and-paper rule predicts)

# ---- Slope with respect to b ------------------------------------------------
# NOTE: 'a' is NOT reset after the block above, so it is still 2.0001 here. The slope for 'b'
#       therefore prints ~2.0001 instead of exactly 2.0. Harmless, but good to know.
print("\nFinding derivative wrt - b")
d1 = a*b + c               # new baseline (uses the already-nudged a)
b += h                     # nudge only 'b' upward: b becomes -2.9999
d2 = a*b + c               # value after nudging b
print("d1: ", d1)
print("d2: ", d2)
print("Slope (wrt 'b'): ", (d2 - d1) / h)   # ~ 2.0001 (equals a, the other factor in a*b)

# ---- Slope with respect to c ------------------------------------------------
# (Same caveat: a and b are still carrying their earlier nudges; it does not affect this slope.)
print("\nFinding derivative wrt - c")
d1 = a*b + c               # new baseline
c += h                     # nudge only 'c' upward
d2 = a*b + c               # value after nudging c
print("d1: ", d1)
print("d2: ", d2)
print("Slope (wrt 'c'): ", (d2 - d1) / h)   # ~ 1.0 (c is simply added, so d moves 1-for-1 with c)


#############
# =============================================================================
# PART 3: The Value class - a number that remembers how it was created
# =============================================================================
# Plain floats forget their history. A Value stores:
#   .data   the number itself
#   .grad   its gradient (starts at 0.0, filled in during backpropagation)
#   .label  a human-readable name (only used for the picture)
#   ._prev  the set of Values that were combined to produce it (its "children" in the graph)
#   ._op    the operation that produced it ('+', '*', 'tanh', or '' for a leaf)
# That recorded history is the computation graph we later walk backwards.
print("\n\n**** Using Value class ****")

# Re-use the names a, b, c, but now as Value objects (this replaces the plain floats above).
a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
print("a with Value: ", a,"\nb with Value: ", b,"\nc with Value: ", c)

# Python turns "a + b" into a.__add__(b), which our Value class defines. Prints Value(data=-1.0).
print("a+b: ", a+b)

# Build d = a*b + c in two explicit steps so the middle result (e) can be named and drawn.
e = a*b;                   # calls a.__mul__(b)  -> Value(-6.0), remembers children (a, b), op '*'
e.label = 'e'              # label is only for the graph picture
d = e + c                  # calls e.__add__(c)  -> Value(4.0),  remembers children (e, c), op '+'
d.label='d'
print("eval (a*b + c): ", d)

# Same calculation written with the special methods called explicitly. This shows that the
# operators * and + are just shortcuts for __mul__ and __add__. Result is identical (4.0).
eval_cust_methods = (a.__mul__(b)).__add__(c)
print("eval_cust_methods (a*b + c): ", eval_cust_methods)

# Inspect the recorded history of d.
print("Children of eval1(a*b + c): ", d._prev)   # the two Values that produced d: {e, c}
print("Operation of eval1(a*b + c): ", d._op)    # '+'

# Extend the expression by one more step:  L = d * f   =>   L = (a*b + c) * f = 4 * -2 = -8.
# NOTE: this variable name 'f' replaces the function f(x) from Part 1. That is fine because
#       the function is never called again after this point.
f = Value(-2.0, label = 'f')
L =d * f; L.label='L'      # L is the final output of the whole expression (the "loss" in ML terms)


#########################
# =============================================================================
# PART 4: Example 1 - manual backpropagation for  L = (a*b + c) * f
# =============================================================================
# Graph (left to right):    a --\
#                                (*)--> e --\
#                           b --/            (+)--> d --\
#                                      c ---/            (*)--> L
#                                                  f ---/
#
# We fill in every node's .grad BY HAND, starting at L and moving backwards.
# Each value below is "how much L changes per unit change of that node".
# Refer to video after 28:00 for details and also tab named "Derivatives - in Backpropogation"
# in Google doc for detailed explanation.

L.grad = 1.0     # dL/dL = 1: nudging L by some amount changes L by exactly that amount.

# L = d * f   (multiplication rule: each input's gradient is the OTHER input's value)
d.grad = -2.0    # dL/dd = f.data = -2.0
f.grad = 4.0     # dL/df = d.data =  4.0

# d = e + c   (addition rule: the gradient is copied through, scaled by what is downstream)
# chain rule: dL/dc = (dL/dd) * (dd/dc) = -2.0 * 1.0
c.grad = -2.0
e.grad = -2.0    # dL/de = (dL/dd) * (dd/de) = -2.0 * 1.0

# e = a * b   (multiplication rule again, then multiply by the gradient arriving from above)
a.grad = 6.0     # dL/da = (dL/de) * (de/da) = -2.0 * b.data = -2.0 * -3.0 =  6.0
b.grad = -4.0    # dL/db = (dL/de) * (de/db) = -2.0 * a.data = -2.0 *  2.0 = -4.0

# Reading the result: a.grad = 6.0 means "raise a a tiny bit and L rises 6 times as much";
# b.grad = -4.0 means "raise b a tiny bit and L FALLS 4 times as much".

print("**** Visualizing the nodes involved in the operation ****")
dot = draw_dot(L)                        # build the graph picture starting from the final node L
dot.render('graph_output', view=True)   # writes graph_output.svg and opens it


# =============================================================================
# PART 5: Cross-check one gradient numerically, then take one optimization step
# =============================================================================

def lol():
  """
  Test function: numerically verify ONE hand-computed gradient (dL/dd) by nudging d by 'h'.

  How it works:
    1. Run the whole forward pass once and remember L (the baseline).
    2. Run the same forward pass again, but add a tiny 'h' to d just before it is used.
    3. (new L - old L) / h  is the numerical derivative of L with respect to d.
  It should print about -2.0, matching the d.grad = -2.0 that was set by hand above.
  To test a different node, nudge that node instead (e.g. a.data += h should give about 6.0).

  The name 'lol' is just a throw-away placeholder name.
  """

  # Local nudge size. It shadows the global h (0.0001) and is only used inside this function.
  h = 0.001

  # ---- Run 1: baseline forward pass (no nudge) ----
  a = Value(2.0, label='a')
  b = Value(-3.0, label='b')
  c = Value(10.0, label='c')
  e = a*b; e.label = 'e'
  d = e + c; d.label = 'd'
  f = Value(-2.0, label='f')
  L = d * f; L.label = 'L'
  L1 = L.data                    # baseline: (2*-3 + 10) * -2 = -8.0

  # ---- Run 2: identical forward pass, but d is nudged by h ----
  a = Value(2.0, label='a')
  b = Value(-3.0, label='b')
  c = Value(10.0, label='c')
  e = a*b; e.label = 'e'
  d = e + c; d.label = 'd'
  d.data += h                    # the nudge: d goes from 4.0 to 4.001 BEFORE L is built from it
  f = Value(-2.0, label='f')
  L = d * f; L.label = 'L'
  L2 = L.data                    # nudged result: 4.001 * -2 = -8.002

  # (L2 - L1) / h = (-8.002 - -8.0) / 0.001 = -2.0, i.e. dL/dd = -2.0. The manual gradient is right.
  print("Inside lol() and calculating (L2 - L1)/h: ", (L2 - L1)/h)

lol()


# --- One optimization ("nudge") step --------------------------------------------------------------
# Move each LEAF value a small step (0.01) in the direction of its gradient.
# Only leaves (a, b, c, f) are adjusted: they are the inputs/parameters we control. The in-between
# nodes (e, d) and the output L are recomputed from them by running the forward pass again.
#
# IMPORTANT: a gradient points in the direction that INCREASES L, so "+=" pushes L UP:
#   L goes from -8.0 to about -7.29 below.
# To make L SMALLER (the usual goal when training: minimise a loss), subtract instead:
#   x.data -= 0.01 * x.grad
a.data += 0.01 * a.grad
b.data += 0.01 * b.grad
c.data += 0.01 * c.grad
f.data += 0.01 * f.grad

# Re-run the forward pass with the adjusted leaf values to see the new output.
e = a * b          # new e = 2.06 * -3.04
d = e + c          # new d = e + 9.98
L = d * f          # new L = d * -1.96

# NOTE: the label says "gradient" but L.data is the new VALUE of L, not a gradient.
print("Optimized gradient for L: ", L.data)


# =============================================================================
# PART 6: Activation function - tanh
# =============================================================================
# tanh squashes any number into the range (-1, 1): large negative inputs -> close to -1,
# zero -> 0, large positive inputs -> close to +1. The result is a smooth S-shaped curve.
# Neurons use it so the network can learn curved, non-linear patterns.
plt.plot(np.arange(-5,5,0.2), np.tanh(np.arange(-5,5,0.2)));  # x values from -5 to 4.8 vs tanh(x)
plt.grid();    # light grid lines to make the plot easier to read
plt.show();    # Opens a window. The script PAUSES until you close it.


# =============================================================================
# PART 7: Example 2 - a single neuron:  o = tanh(x1*w1 + x2*w2 + b)
# =============================================================================
# Neuron Output - We're now calculating the formula: x1w1 + x2w2 + .... + xnwn + b
#
# A neuron: multiply each input by its weight, add everything up together with a bias, then pass
# the sum through an activation function (tanh here).
#
# Graph (left to right):
#   x1 --\
#        (*)--> x1*w1 --\
#   w1 --/               (+)--> x1*w1 + x2*w2 --\
#   x2 --\               /                       (+)--> n --(tanh)--> o
#        (*)--> x2*w2 --/                       /
#   w2 --/                              b -----/

# inputs x1,x2   (the data fed into the neuron)
x1 = Value(2.0, label='x1')
x2 = Value(0.0, label='x2')
# weights w1,w2  (the neuron's learnable "importance" for each input)
w1 = Value(-3.0, label='w1')
w2 = Value(1.0, label='w2')
# bias of the neuron (learnable offset added to the weighted sum).
# NOTE: this re-uses the name 'b', replacing the 'b' Value from Example 1.
# The odd-looking number is chosen on purpose so that the output o comes out as 0.7071 and the
# gradients below become clean numbers (0.5).
b = Value(6.8813735870195432, label='b')

# x1*w1 + x2*w2 + b, built one operation at a time so every intermediate result becomes its own
# named node in the graph.
x1w1 = x1*w1; x1w1.label = 'x1*w1'                              # 2.0 * -3.0 = -6.0
x2w2 = x2*w2; x2w2.label = 'x2*w2'                              # 0.0 *  1.0 =  0.0
x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'        # -6.0 + 0.0 = -6.0
n = x1w1x2w2 + b; n.label = 'n'                                 # -6.0 + 6.8814 = 0.8814 (the neuron's raw sum)
o = n.tanh(); o.label = 'o'                                     # tanh(0.8814) = 0.7071 (the neuron's output)

# Setting the values of Gradients for each respective Node after manually calculating it.
# Refer to video after 01:03:00 for details in the video.
# We walk BACKWARDS: o -> n -> (x1w1x2w2, b) -> (x1w1, x2w2) -> (x1, w1, x2, w2).

o.grad = 1.0   # do/do = 1: the starting point of every backward pass.

# We now back propogate through tanh. For this we must know the local derivative of tanh.
# o = tanh(n) (We know this).
# Then, do/dn = 1 - tanh(n) ** 2 (Since d/dx tanh(x) = 1 - tanh^2(x))
# do/dn = 1 - o**2
# Since o.data = 0.7071, so do/dn = 0.5 (0.499999999)
# (1 - 0.7071**2 = 1 - 0.5 = 0.5.  Multiply by o.grad = 1.0 and the result is still 0.5.)
n.grad = 0.5

# n = x1w1x2w2 + b   -> a plus node simply passes the gradient through to BOTH inputs unchanged.
x1w1x2w2.grad = 0.5
b.grad = 0.5

# x1w1x2w2 = x1w1 + x2w2   -> again a plus node: pass the gradient through to both inputs.
x1w1.grad = 0.5
x2w2.grad = 0.5

# x2w2 = x2 * w2   -> multiplication rule: each input's gradient = (the OTHER input's value) x (gradient above)
x2.grad = w2.data * x2w2.grad   #  1.0 * 0.5 = 0.5
w2.grad = x2.data * x2w2.grad   #  0.0 * 0.5 = 0.0  (x2 is 0, so w2 has NO influence on the output)

# x1w1 = x1 * w1   -> multiplication rule again
x1.grad = w1.data * x1w1.grad   # -3.0 * 0.5 = -1.5
w1.grad = x1.data * x1w1.grad   #  2.0 * 0.5 =  1.0  (raising w1 slightly raises o)

print("**** Visualizing the nodes (formula) involved in the operation ****")

dot = draw_dot(o)                              # build the graph picture starting from the output node o
dot.render('formula_graph_output', view=True)  # writes formula_graph_output.svg and opens it