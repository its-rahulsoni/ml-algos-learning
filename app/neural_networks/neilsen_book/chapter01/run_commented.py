# =====================================================================
# FILE: run_commented.py   (run this one)
# =====================================================================
# WHAT IS GOING ON IN THIS FILE?
# It is the starting switch. It uses the other two files:
#   1. load the digit data    (mnist_loader_commented.py)
#   2. build the network      (network_commented.py)
#   3. train it and print one score per epoch
#
# Put these three files and mnist.pkl.gz in the same folder, then type:
#   python3 run_commented.py
#
# Output looks like this (the numbers here are only an illustration):
#   Epoch 0: 9000 / 10000     → 9,000 of 10,000 test images correct
#
# THERE IS NO CLASS OR METHOD IN THIS FILE, only steps run in order.
# =====================================================================

# Bring in the data loading file
import mnist_loader_commented

# Bring in the Network class from the network file
from network_commented import Network

# Load three lists of (x, y) pairs: 50,000, 10,000 and 10,000
training_data, validation_data, test_data = mnist_loader_commented.load_data_wrapper()

# 784 input pixels, 30 hidden neurons, 10 outputs (digits 0 to 9)
net = Network([784, 30, 10])

# Train: 30 epochs, mini-batch size 10, learning rate 3.0, score on test data
net.SGD(training_data, 30, 10, 3.0, test_data=test_data)