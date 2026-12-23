# =====================================================================
# FILE: mnist_loader_commented.py
# =====================================================================
# WHAT IS GOING ON IN THIS FILE?
# It gets the digit images ready for the network. It does no learning.
#
#   mnist.pkl.gz  →  load_data()  →  load_data_wrapper()  →  list of (x, y)
#   (zipped file)    raw arrays      reshaped to columns
#
# THOUGHT PROCESS
# The network wants every input as a column, shape (784, 1), because it
# computes np.dot(w, x) with w of shape (30, 784).
# 784 = 28 × 28 pixels, laid out as one long column.
#
# THERE IS NO CLASS IN THIS FILE, only three functions.
# =====================================================================

# gzip lets Python open compressed files ending in .gz
import gzip

# pickle turns saved bytes back into Python objects (tuples, arrays)
import pickle

# NumPy gives us arrays and fast maths. "np" is its short name
import numpy as np

# Path lets us build file locations
from pathlib import Path

# Full path to the data file, in the same folder as this script
DATA_FILE = Path(__file__).parent / "mnist.pkl.gz"


# ---------------------------------------------------------------------
# METHOD: load_data
# Opens the zipped file and returns three sets exactly as stored:
# training (50,000), validation (10,000) and test (10,000).
# Each set is a pair: (all images, all labels).
#
# Example for the training set:
#   images: shape (50000, 784), one image per ROW, pixels from 0 to 1
#   labels: shape (50000,), plain integers such as [5, 0, 4, ...]
# ---------------------------------------------------------------------
# Define the function. It needs no inputs
def load_data():
    # Open the file for reading bytes ("rb"). "with" closes it afterwards
    with gzip.open(DATA_FILE, "rb") as f:
        # Unpack the three sets. "latin1" lets Python 3 read this older file
        training_data, validation_data, test_data = pickle.load(f, encoding="latin1")
    # Hand the three raw sets back to the caller
    return training_data, validation_data, test_data


# ---------------------------------------------------------------------
# METHOD: vectorized_result
# Turns a digit into a column of ten numbers with a single 1 (one-hot).
# The network has 10 output neurons, so the target needs 10 values.
#
# Example: j = 3 gives (written sideways to save space)
#   position: 0  1  2  3  4  5  6  7  8  9
#   value:    0  0  0  1  0  0  0  0  0  0      real shape (10, 1)
# ---------------------------------------------------------------------
# j is the correct digit, a whole number from 0 to 9
def vectorized_result(j):
    # Make a column of ten zeros, shape (10, 1)
    e = np.zeros((10, 1))
    # Put 1.0 at position j (counting starts at 0)
    e[j] = 1.0
    # Return the one-hot column
    return e


# ---------------------------------------------------------------------
# METHOD: load_data_wrapper
# Reshapes the raw data into a list of (x, y) pairs.
#
#   images (50000, 784)  →  50,000 separate x, each (784, 1)
#   labels (50000,)      →  50,000 separate y, each (10, 1)  [training]
#
# Validation and test labels stay as plain integers, because we only
# compare them with the predicted digit:  prediction == label
# ---------------------------------------------------------------------
# Define the function
def load_data_wrapper():
    # tr_d, va_d, te_d are the raw training, validation and test sets
    tr_d, va_d, te_d = load_data()
    # tr_d[0] holds the images. Turn each row of 784 into a column (784, 1)
    training_inputs = [np.reshape(x, (784, 1)) for x in tr_d[0]]
    # tr_d[1] holds the labels. Turn each digit into a one-hot column
    training_results = [vectorized_result(y) for y in tr_d[1]]
    # zip pairs item 0 with item 0, item 1 with item 1, and so on
    training_data = list(zip(training_inputs, training_results))
    # Same reshaping for the validation images
    validation_inputs = [np.reshape(x, (784, 1)) for x in va_d[0]]
    # Pair them with their integer labels
    validation_data = list(zip(validation_inputs, va_d[1]))
    # Same reshaping for the test images
    test_inputs = [np.reshape(x, (784, 1)) for x in te_d[0]]
    # Pair them with their integer labels
    test_data = list(zip(test_inputs, te_d[1]))
    # Return three lists of (x, y) pairs
    return training_data, validation_data, test_data