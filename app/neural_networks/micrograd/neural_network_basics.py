import random

# Value is the scalar wrapper from the lecture. It supports +, * and tanh(), and it
# records how each result was computed so that .backward() can find gradients later.
# It must also accept plain floats (e.g. Value * 2.0), because the raw inputs x are floats.
from Value import Value


class Neuron:
  """
  One neuron: computes tanh(w1*x1 + w2*x2 + ... + b) and returns a single Value.
  """

  def __init__(self, nin):
    """nin = number of inputs this neuron receives (one weight per input)."""
    # Random starting weights and bias. Random (not identical) values matter because
    # identical neurons would receive identical gradients and never become different.
    self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]

    # The bias shifts the weighted sum up or down, independent of the inputs.
    self.b = Value(random.uniform(-1, 1))

  def __call__(self, x):
    """Forward pass for one neuron. Lets you write n(x) like a function."""
    # Weighted sum w · x, plus the bias. The second argument of sum() is the start
    # value, so the running total begins at self.b instead of 0.
    act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)

    # Squash into the range (-1, 1). Without a non-linearity, stacking layers would
    # collapse into one big linear formula.
    return act.tanh()

  def parameters(self):
    """All learnable numbers of this neuron: its weights plus its bias."""
    return self.w + [self.b]


class Layer:
  """
  A group of neurons that all receive the same inputs and work independently.
  Each neuron has its own weights, so each can learn to detect something different.
  """

  def __init__(self, nin, nout):
    """nin = inputs per neuron, nout = number of neurons in this layer."""
    self.neurons = [Neuron(nin) for _ in range(nout)]

  def __call__(self, x):
    """Feeds the same input list x to every neuron and collects their outputs."""
    outs = [n(x) for n in self.neurons]

    # Convenience for the final layer: return a single Value instead of a
    # one-item list when the layer has only one neuron.
    return outs[0] if len(outs) == 1 else outs

  def parameters(self):
    """Flat list of every weight and bias across all neurons in this layer."""
    return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
  """
  Multi-Layer Perceptron: layers chained so that each layer's outputs become
  the next layer's inputs. Every neuron connects to every neuron in the next layer.
  """

  def __init__(self, nin, nouts):
    """
    nin   = number of input features
    nouts = list of layer sizes, e.g. [4, 4, 1]
    """
    # For MLP(3, [4, 4, 1]) this gives sz = [3, 4, 4, 1]. Each layer is built from
    # consecutive pairs (in, out): (3, 4), (4, 4), (4, 1). A layer's input size
    # must equal the previous layer's output size.
    sz = [nin] + nouts
    self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

  def __call__(self, x):
    """Full forward pass: output of each layer is fed into the next one."""
    for layer in self.layers:
      x = layer(x)
    return x

  def parameters(self):
    """
    Every weight and bias in the network as one flat list. Training loops over
    this list to update each parameter. For MLP(3, [4, 4, 1]) it has 41 entries:
    16 (layer 1) + 20 (layer 2) + 5 (layer 3), i.e. 32 weights + 9 biases.
    """
    return [p for layer in self.layers for p in layer.parameters()]


# --- Example forward pass ---
x = [2.0, 3.0, -1.0]      # one data point with 3 input features
n = MLP(3, [4, 4, 1])     # 3 inputs -> 4 neurons -> 4 neurons -> 1 output
print("n(x): ", n(x))     # a single Value; its history lets backprop reach all 41 parameters
print("parameters:", len(n.parameters()))  # 41