"""
Train a small neural network on ONE MNIST image, to see how learning works.

WHAT we are doing
  We show the network one handwritten digit and train it until it gives the
  correct answer for that image. This is a debugging exercise. It does NOT
  teach the network to recognise digits in general.

THE NETWORK
  Input layer : 784 numbers (28 x 28 pixels, 0 = blank, near 1 = dark ink)
  Hidden layer: 30 neurons
  Output layer: 10 neurons (one for each digit, 0 to 9)

HOW we do it
  1. Load the image and its correct label from mnist.pkl.gz.
  2. Start with random weights and biases.
  3. Repeat for many epochs:
       a. Forward pass : calculate the network's outputs.
       b. Loss         : measure how wrong the outputs are.
       c. Backpropagate: find how each weight and bias affects the loss.
       d. Update       : change them slightly so that the loss gets smaller.
  4. Compare the prediction with the correct label.

SHAPES (m = number of images in a batch, here 1)
  X  (m, 784)   W1 (784, 30)   b1 (30,)   Z1, A1 (m, 30)
  Y  (m, 10)    W2 (30, 10)    b2 (10,)   Z2, A2 (m, 10)
"""

# gzip lets us open compressed .gz files
import gzip
# pickle turns stored bytes back into Python objects
import pickle
# Path helps us build file locations
from pathlib import Path

# NumPy does the maths on arrays and matrices (we call it np)
import numpy as np

# Full path to the data file, in the same folder as this script
DATA_FILE = Path(__file__).parent / "mnist.pkl.gz"

# Position of the image we train on (counting from 0)
IMAGE_INDEX = 4
# Number of neurons in the hidden layer
HIDDEN = 30
# Number of times we go through the training data
EPOCHS = 100
# Number of images used for each weight update (we only have 1)
BATCH_SIZE = 1
# Size of each correction step
LEARNING_RATE = 0.5


def load_data():
    """Read the MNIST file and return its three data sets."""
    # Open the file for reading bytes ("rb"); "with" closes it afterwards
    with gzip.open(DATA_FILE, "rb") as f:
        # Unpack the three sets; "latin1" lets Python 3 read this older file
        training_data, validation_data, test_data = pickle.load(f, encoding="latin1")
    # Hand the three sets back to the caller
    return training_data, validation_data, test_data


def sigmoid(z):
    """Squash any number into the range 0 to 1. Works on whole arrays."""
    # The formula 1 / (1 + e^(-z)), applied to every element of z
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(z):
    """Slope of the sigmoid: how much its output changes when z changes."""
    # The slope works out to sigmoid(z) times (1 - sigmoid(z))
    return sigmoid(z) * (1.0 - sigmoid(z))


def forward(X, W1, b1, W2, b2):
    """Pass the input through both layers and return every step."""
    # Hidden layer: weighted sum of the pixels, plus bias
    Z1 = X @ W1 + b1
    # Hidden layer: apply the activation function
    A1 = sigmoid(Z1)
    # Output layer: weighted sum of the hidden outputs, plus bias
    Z2 = A1 @ W2 + b2
    # Output layer: apply the activation function
    A2 = sigmoid(Z2)
    # Return all four, because backpropagation needs them
    return Z1, A1, Z2, A2


def show_image(x):
    """Draw a 784-number image in the terminal using text characters."""
    # Turn the flat list into 28 rows of 28, then take one row at a time
    for row in x.reshape(28, 28):
        # "#" for dark, "+" for grey, "." for blank; join into one line
        print("".join("#" if p > 0.5 else "+" if p > 0.1 else "." for p in row))


def main():
    """Load one image, train the network on it and show the results."""
    # ---------- Load the data ----------
    # Keep the training set; "_" means we ignore the other two sets
    training_data, _, _ = load_data()
    # Split the pair into the images and their correct digits
    images, labels = training_data

    # Take one image; slicing keeps it as a table with one row, (1, 784)
    X = images[IMAGE_INDEX:IMAGE_INDEX + 1]
    # The correct digit for that image, as a plain integer
    label = int(labels[IMAGE_INDEX])
    # Make the target: one row of ten zeros
    Y = np.zeros((1, 10))
    # Put a 1 in the position of the correct digit
    Y[0, label] = 1.0

    # Draw the picture
    show_image(X[0])
    # Print the correct answer
    print("Actual digit:", label)

    # ---------- Create random weights and biases ----------
    # Random number generator; the fixed seed 0 gives the same numbers each run
    rng = np.random.default_rng(0)
    # Input-to-hidden weights, scaled down to keep the sums small
    W1 = rng.standard_normal((784, HIDDEN)) / np.sqrt(784)
    # One bias for each hidden neuron
    b1 = rng.standard_normal(HIDDEN)
    # Hidden-to-output weights, also scaled down
    W2 = rng.standard_normal((HIDDEN, 10)) / np.sqrt(HIDDEN)
    # One bias for each output neuron
    b2 = rng.standard_normal(10)

    # ---------- Test before training ----------
    # Run the network; [3] picks the fourth returned value, A2
    out = forward(X, W1, b1, W2, b2)[3]
    # Print a heading
    print("\nBEFORE training")
    # Show the ten outputs, rounded to 3 decimal places
    print("outputs:", np.round(out[0], 3))
    # argmax gives the position of the largest output: the predicted digit
    print("predicted:", out.argmax(), " actual:", label, "\n")

    # ---------- Train ----------
    # Number of training images (here 1)
    n = len(X)
    # One pass of this loop is one epoch: 1, 2, ... up to EPOCHS
    for epoch in range(1, EPOCHS + 1):
        # Shuffle the image positions 0 to n-1
        order = rng.permutation(n)
        # Step through the shuffled positions, one batch at a time
        for start in range(0, n, BATCH_SIZE):
            # The positions of the images in this batch
            idx = order[start:start + BATCH_SIZE]
            # The batch's images and their targets
            Xb, Yb = X[idx], Y[idx]
            # Number of images actually in this batch
            m = len(Xb)

            # --- Step 1: forward pass, using the latest weights ---
            Z1, A1, Z2, A2 = forward(Xb, W1, b1, W2, b2)

            # --- Step 2: loss ---
            # Half the sum of squared errors, averaged over the batch
            loss = 0.5 * np.sum((A2 - Yb) ** 2) / m

            # --- Step 3: backpropagation ---
            # Output error: (how wrong) times (slope of the sigmoid)
            dZ2 = (A2 - Yb) * sigmoid_derivative(Z2)
            # Gradient for W2: incoming activation times receiving error
            dW2 = A1.T @ dZ2 / m
            # Gradient for b2: the output error, averaged over the batch
            db2 = dZ2.mean(axis=0)
            # Hidden error: output error sent back through W2, times slope
            dZ1 = (dZ2 @ W2.T) * sigmoid_derivative(Z1)
            # Gradient for W1: pixel value times hidden error
            dW1 = Xb.T @ dZ1 / m
            # Gradient for b1: the hidden error, averaged over the batch
            db1 = dZ1.mean(axis=0)

            # Print some details during the first epoch only
            if epoch == 1:
                # Sizes of the input and both layers' outputs
                print("Shapes: X", Xb.shape, "A1", A1.shape, "A2", A2.shape)
                # Sizes of the weight gradients (same as the weights)
                print("        dW1", dW1.shape, "dW2", dW2.shape)
                # Count the pixels that have any non-zero gradient
                changed = np.count_nonzero(np.abs(dW1).sum(axis=1))
                # Blank pixels get no change, so this is less than 784
                print("Pixels whose weights will change:", changed, "of 784\n")

            # --- Step 4: update, moving against the gradient ---
            # Adjust hidden-to-output weights
            W2 -= LEARNING_RATE * dW2
            # Adjust output biases
            b2 -= LEARNING_RATE * db2
            # Adjust input-to-hidden weights
            W1 -= LEARNING_RATE * dW1
            # Adjust hidden biases
            b1 -= LEARNING_RATE * db1

        # Report progress for the first 5 epochs, then every 10th
        if epoch <= 5 or epoch % 10 == 0:
            # loss and A2 are from the last batch, calculated before its update
            print(f"epoch {epoch:3d}  loss {loss:.4f}  "
                  f"output[{label}] {A2[0, label]:.3f}  predicted {A2.argmax()}")

    # ---------- Test after training ----------
    # Run the network again with the trained weights
    out = forward(X, W1, b1, W2, b2)[3]
    # Print a heading
    print("\nAFTER training")
    # Show the ten outputs
    print("outputs:", np.round(out[0], 3))
    # Compare the prediction with the correct digit
    print("predicted:", out.argmax(), " actual:", label)


# True only when this file is run directly, not imported by another file
if __name__ == "__main__":
    # Start the program
    main()