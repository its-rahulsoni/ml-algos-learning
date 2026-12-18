import random

# Value is the scalar wrapper from the lecture. It supports +, * and tanh(), and it
# records how each result was computed so that .backward() can find gradients later.
# It must also accept plain floats (e.g. Value * 2.0), because the raw inputs x are floats.
from Value import Value
from graphviz_visualize import draw_dot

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

"""
• *n.parameters(): Unpacks the list of 41 Value objects into separate arguments for print().
• sep="\n": Tells print() to put a newline character (\n) between every item instead of the default space.
"""
#print("parameters:", *n.parameters(), sep="\n")
print("parameters_length:", len(n.parameters()))  # 41

dot = draw_dot(n(x))
dot.render('neural_network_basics_graph', view=True)

xs = [
  [2.0, 3.0, -1.0],
  [3.0, -1.0, 0.5],
  [0.5, 1.0, 1.0],
  [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0] # desired targets

ypred = [n(x) for x in xs]
print("ypred: ", ypred)

"""
Mean Squared Error (MSE) loss is a single number that measures how wrong your neural network's predictions are by taking the difference between each 
prediction (yout) and its true target (ygt), squaring that difference, and adding them up (or averaging them).
"""
errors = [(yout - ygt)**2 for ygt, yout in zip(ys, ypred)]
print("errors: ", errors)

loss = sum(errors)
print("loss: ", loss)


loss.backward()
print("n.layers[0].neurons[0].w[0].grad: ", n.layers[0].neurons[0].w[0].grad)
print("n.layers[0].neurons[0].w[0].data: ", n.layers[0].neurons[0].w[0].data)

"""
Here is what happens step by step:
1. Why we modify p.data (and not p directly): p is the Value wrapper object; p.data is the raw Python float inside it that we want to nudge in place without building a new computation graph node.
2. Why there is a minus sign (-0.01):
	• p.grad points in the direction that increases loss.
	• Because our goal is to minimize (lower) loss, we step in the opposite direction (-p.grad):
		• If p.grad is positive (+2.0), increasing p.data would make loss worse—so -0.01 * (+2.0) = -0.02 decreases p.data.
		• If p.grad is negative (-2.0), increasing p.data actually lowers loss—so -0.01 * (-2.0) = +0.02 increases p.data.
3. What 0.01 is (Learning Rate): It is a tiny step size so we only nudge each weight slightly instead of overshooting the minimum.

Concrete Example

Suppose before the update:
• p.data = 0.854
• p.grad = -1.5 (meaning increasing p.data decreases loss)
After p.data += -0.01 * p.grad:
• Change = -0.01 × (-1.5) = +0.015
• New p.data = 0.854 + 0.015 = 0.869
"""
for p in n.parameters():
  p.data += -0.01 * p.grad

print("---- After adjusting p.data ----")  
# .data is same bcoz changing p.data only updates the weight value—it does not automatically re-run a new forward pass or a new loss.backward() pass.
print("n.layers[0].neurons[0].w[0].grad: ", n.layers[0].neurons[0].w[0].grad)
print("n.layers[0].neurons[0].w[0].data: ", n.layers[0].neurons[0].w[0].data)

print("------- Forward Pass and Backward Pass in 20 iterations --------")
for k in range(20):
  
  # forward pass
  ypred = [n(x) for x in xs]
  loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))
  
  # backward pass
  for p in n.parameters():
    p.grad = 0.0
  loss.backward()
  
  # update
  for p in n.parameters():
    p.data += -0.1 * p.grad
  
  print("k: ", k, " loss.data: ", loss.data)

print("ypred: ", ypred)