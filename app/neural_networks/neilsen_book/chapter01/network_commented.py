# =====================================================================
# FILE: network_commented.py
# =====================================================================
# WHAT IS GOING ON IN THIS FILE?
# It builds a neural network and teaches it to read digits.
#
#   guess → measure the error → nudge w and b → repeat
#
#   SGD                        for each epoch
#    └─ update_mini_batch      for each mini-batch: one update of w and b
#        └─ backprop           for each pair (x, y): one piece of advice
#   evaluate                   once per epoch: count correct answers
#
# CORE FORMULAS
#   forward:        z = w·a + b          a = σ(z)
#   sigmoid:        σ(z) = 1 / (1 + e^(−z))
#   slope:          σ′(z) = σ(z) × (1 − σ(z))
#   cost (1 pair):  C = ½ × sum of (a − y)²
#   output error:   delta = (a − y) × σ′(z)
#   hidden error:   delta = (w_next.T · delta_next) × σ′(z)
#   advice:         for b → delta        for w → delta · a_incoming.T
#   update:         new = old − (η / m) × total advice
#
# THE TINY EXAMPLE USED IN THE COMMENTS: network [3, 2, 1]
#   x = [1, 0, 1] as a column        y = 1
#   weights[0] = [[1, 2, −1],        biases[0] = [0, −1] as a column
#                 [2, 1, −1]]
#   weights[1] = [[2, −4]]           biases[1] = [1]
#   The real network is [784, 30, 10].
# =====================================================================

# Python's random module, used to shuffle the training pairs
import random

# NumPy for arrays and matrix maths
import numpy as np


# =====================================================================
# CLASS: Network
# =====================================================================
# One object of this class is one neural network. It remembers:
#   sizes    how many neurons are in each row, e.g. [784, 30, 10]
#   weights  one array per set of connections, shape (to, from)
#   biases   one column per non-input row, shape (to, 1)
#
# THOUGHT PROCESS
# Everything the network "knows" is stored in weights and biases.
# Training means changing those numbers. x and y are never changed.
#
# For [784, 30, 10]: weights (30,784) and (10,30), biases (30,1) and
# (10,1). That is 23,860 adjustable numbers.
# =====================================================================
# Define the class, the blueprint for a network
class Network:
    # -----------------------------------------------------------------
    # METHOD: __init__
    # Runs automatically when you write Network([...]).
    # It creates random starting weights and biases. The network has
    # learned nothing yet, so its first guesses are poor.
    #
    # Example: sizes = [3, 2, 1]
    #   biases shapes:  (2,1), (1,1)     (the input row has no bias)
    #   weights shapes: (2,3), (1,2)     (rows = to, columns = from)
    # -----------------------------------------------------------------
    # sizes is a list such as [784, 30, 10]
    def __init__(self, sizes):
        # Count the rows of neurons: [3, 2, 1] gives 3
        self.num_layers = len(sizes)
        # Keep the list of sizes
        self.sizes = sizes
        # One random column per non-input row. sizes[1:] skips the input
        self.biases = [np.random.randn(n_out, 1) for n_out in sizes[1:]]
        # One random (n_out, n_in) array for each set of connections
        self.weights = [np.random.randn(n_out, n_in)
                        # zip([3, 2], [2, 1]) gives the pairs (3, 2) and (2, 1)
                        for n_in, n_out in zip(sizes[:-1], sizes[1:])]

    # -----------------------------------------------------------------
    # METHOD: feedforward
    # Takes an input column and returns the network's output.
    # Idea: each row of neurons computes a = σ(w·a + b) from the row
    # before. It only reads w and b; nothing is learned here.
    #
    # Example:
    #   x = [1, 0, 1]
    #   hidden: z = [0, 0]  →  a = [0.5, 0.5]
    #   output: z = 1 − 2 + 1 = 0  →  a = 0.5
    # -----------------------------------------------------------------
    # a starts as the input x
    def feedforward(self, a):
        # Go through the layers in order, taking that layer's b and w
        for b, w in zip(self.biases, self.weights):
            # Weighted sum plus bias, then sigmoid. a is replaced each time
            a = sigmoid(np.dot(w, a) + b)
        # After the last layer, a is the output
        return a

    # -----------------------------------------------------------------
    # METHOD: SGD (stochastic gradient descent)
    # Runs the whole training. For each epoch it shuffles the data,
    # cuts it into mini-batches and updates w and b once per batch.
    #
    # THOUGHT PROCESS
    # Using all 50,000 pairs for one update would be slow. A small
    # random mini-batch gives a rough estimate of the gradient, so we
    # can take many quick steps.
    #
    # Example: 6 pairs, mini_batch_size = 2
    #   shuffled: [p4, p1, p6, p2, p5, p3]
    #   batches:  [p4, p1]  [p6, p2]  [p5, p3]   → 3 updates per epoch
    # Real run: 50,000 / 10 = 5,000 updates, × 30 epochs = 150,000
    # -----------------------------------------------------------------
    # eta (η) is the learning rate. test_data is optional
    def SGD(self, training_data, epochs, mini_batch_size, eta, test_data=None):
        # Make our own list copy, so it can be shuffled
        training_data = list(training_data)
        # n is the number of training pairs
        n = len(training_data)
        # Only if test data was given
        if test_data:
            # Turn it into a list
            test_data = list(test_data)
            # Number of test pairs
            n_test = len(test_data)
        # One loop per epoch. j counts 0, 1, 2, ...
        for j in range(epochs):
            # Mix the pairs into a new random order (x stays with its y)
            random.shuffle(training_data)
            # Take slices of the shuffled list, one slice per mini-batch
            mini_batches = [training_data[k:k + mini_batch_size]
                            # k is each slice's start: 0, 10, 20, ...
                            for k in range(0, n, mini_batch_size)]
            # Visit the mini-batches one by one
            for mini_batch in mini_batches:
                # Learn from this batch: one update of w and b
                self.update_mini_batch(mini_batch, eta)
            # After all batches, if we have test data
            if test_data:
                # Print the number of correct answers, e.g. "Epoch 0: 9000 / 10000"
                print(f"Epoch {j}: {self.evaluate(test_data)} / {n_test}")
            # Otherwise
            else:
                # Just report that the epoch finished
                print(f"Epoch {j} complete")

    # -----------------------------------------------------------------
    # METHOD: update_mini_batch
    # Collects advice from every pair in the batch, adds it up, and
    # takes ONE step of gradient descent.
    #
    #   totals = 0 → add pair 1 → add pair 2 → ... → update w and b
    #
    # Core idea: average advice (total / m) estimates the gradient, and
    # we move against it:  new = old − η × (total / m)
    #
    # Example for one weight: old = 2, η = 3, m = 2,
    # advice from the pairs = 0.4 and −0.2
    #   total = 0.2,  new = 2 − (3 / 2) × 0.2 = 1.7
    # -----------------------------------------------------------------
    # mini_batch is a list of (x, y) pairs
    def update_mini_batch(self, mini_batch, eta):
        # Zero totals for the biases, shaped like the biases
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        # Zero totals for the weights, shaped like the weights
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        # Take one pair at a time
        for x, y in mini_batch:
            # Ask backprop for this pair's advice
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            # Add the bias advice to the totals, layer by layer
            nabla_b = [nb + dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            # Add the weight advice to the totals, layer by layer
            nabla_w = [nw + dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        # m is the number of pairs in this batch
        m = len(mini_batch)
        # New weights = old weights − (η / m) × total advice
        self.weights = [w - (eta / m) * nw for w, nw in zip(self.weights, nabla_w)]
        # New biases = old biases − (η / m) × total advice
        self.biases = [b - (eta / m) * nb for b, nb in zip(self.biases, nabla_b)]

    # -----------------------------------------------------------------
    # METHOD: backprop (backpropagation)
    # For ONE pair, finds how the cost changes with every weight and
    # bias. The chapter after this one derives the formulas.
    #
    # THOUGHT PROCESS
    #   1. Forward: make a guess and save every z and a
    #   2. Output: how wrong (a − y) × how responsive σ′(z)
    #   3. Backward: give each hidden neuron its share of the error,
    #      through the weight that connects it onwards
    #
    # Example (tiny network)
    #   output delta = (0.5 − 1) × 0.25 = −0.125
    #   hidden delta = [2, −4] × (−0.125) × 0.25 = [−0.0625, 0.125]
    #   advice for weights[1] = [−0.0625, −0.0625]
    #   advice for weights[0] = [[−0.0625, 0, −0.0625],
    #                            [ 0.125,  0,  0.125 ]]
    # -----------------------------------------------------------------
    # x is one input column, y is its target
    def backprop(self, x, y):
        # Empty slots for this pair's bias advice
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        # Empty slots for this pair's weight advice
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        # The current values travelling forward. At the start, the input
        activation = x
        # List of every a, beginning with x
        activations = [x]
        # List of every z (value before sigmoid)
        zs = []
        # Forward pass, one layer at a time
        for b, w in zip(self.biases, self.weights):
            # Weighted sum plus bias. Tiny hidden layer: [0, 0]
            z = np.dot(w, activation) + b
            # Save z for the backward pass
            zs.append(z)
            # Squash with sigmoid. Tiny hidden layer: [0.5, 0.5]
            activation = sigmoid(z)
            # Save the result as well
            activations.append(activation)
        # Output error: (a − y) × σ′(z). [-1] means the last item
        delta = self.cost_derivative(activations[-1], y) * sigmoid_prime(zs[-1])
        # The advice for the output biases is delta itself
        nabla_b[-1] = delta
        # Weight advice: delta times the incoming values laid out as a row
        nabla_w[-1] = np.dot(delta, activations[-2].T)
        # Walk backwards. l = 2 means the second layer from the end
        for l in range(2, self.num_layers):
            # Fetch that layer's saved z
            z = zs[-l]
            # Send the error back through the weights, then apply the slope
            delta = np.dot(self.weights[-l + 1].T, delta) * sigmoid_prime(z)
            # Bias advice for this layer
            nabla_b[-l] = delta
            # Weight advice: delta times the values that came into this layer
            nabla_w[-l] = np.dot(delta, activations[-l - 1].T)
        # Two lists, shaped like self.biases and self.weights
        return nabla_b, nabla_w

    # -----------------------------------------------------------------
    # METHOD: evaluate
    # Counts how many test images the network gets right.
    # The guess is the position of the largest output.
    #
    # Example with 3 outputs: [0.1, 0.9, 0.2] → largest is 0.9, at
    # position 1, so the guess is 1. If the label is 1, it counts.
    # -----------------------------------------------------------------
    # test_data is a list of (x, label) pairs
    def evaluate(self, test_data):
        # For every test pair, store (guess, correct label)
        results = [(np.argmax(self.feedforward(x)), y) for x, y in test_data]
        # A match counts as 1, a miss as 0. Add them all
        return sum(int(pred == y) for pred, y in results)

    # -----------------------------------------------------------------
    # METHOD: cost_derivative
    # The slope of the cost with respect to the output:
    #   C = ½ (a − y)²   →   ∂C/∂a = a − y
    # Example: a = 0.5, y = 1 gives −0.5, so the output should go up.
    # -----------------------------------------------------------------
    # output_activations is the network's answer, y the target
    def cost_derivative(self, output_activations, y):
        # Subtract position by position
        return output_activations - y


# =====================================================================
# HELPER FUNCTIONS (outside the class, they need no network data)
# =====================================================================

# ---------------------------------------------------------------------
# FUNCTION: sigmoid
# Squashes any number into the range 0 to 1, smoothly. Smoothness means
# a small change in w or b gives a small change in the output.
# Examples: σ(−2) ≈ 0.119, σ(0) = 0.5, σ(2) ≈ 0.881
# ---------------------------------------------------------------------
# z can be one number or an array
def sigmoid(z):
    # 1 / (1 + e^(−z)), applied to every cell
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------
# FUNCTION: sigmoid_prime
# How steep the sigmoid curve is at z, meaning how strongly the output
# responds to a nudge in z.
# Examples: z = 0 gives 0.25 (steepest), z = 5 gives about 0.007
# ---------------------------------------------------------------------
# z can be one number or an array
def sigmoid_prime(z):
    # σ(z) × (1 − σ(z))
    return sigmoid(z) * (1 - sigmoid(z))