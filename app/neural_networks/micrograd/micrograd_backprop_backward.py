import math
import numpy as np
import matplotlib.pyplot as plt

from Value import Value
from graphviz_visualize import draw_dot


def f(x):
    return 3*x**2 -4*x + 5

print("f(3.0): ", f(3.0))

xs = np.arange(-5, 5, 0.25)
print("xs: \n", xs);

ys = f(xs)
print("ys: \n", ys)

plt.plot(xs, ys)
plt.show()


h = 0.0001
x = 3.0
derivative = ((f(x + h) - f(x))/ h)
print("derivative: ", derivative)

###########################

a = 2.0
b = -3.0
c = 10.0
d = a*b + c
print("d: ", d)

# Finding derivative of d wrt each one of a, b and c ....
print("\nFinding derivative wrt - a")
d1 = a*b + c
a += h
d2 = a*b + c
print("d1: ", d1)
print("d2: ", d2)
print("Slope (wrt 'a'): ", (d2 - d1) / h)

print("\nFinding derivative wrt - b")
d1 = a*b + c
b += h
d2 = a*b + c
print("d1: ", d1)
print("d2: ", d2)
print("Slope (wrt 'b'): ", (d2 - d1) / h)

print("\nFinding derivative wrt - c")
d1 = a*b + c
c += h
d2 = a*b + c
print("d1: ", d1)
print("d2: ", d2)
print("Slope (wrt 'c'): ", (d2 - d1) / h)

#############
print("\n\n**** Using Value class ****")
a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
print("a with Value: ", a,"\nb with Value: ", b,"\nc with Value: ", c)
print("a+b: ", a+b)

e = a*b;
e.label = 'e'
d = e + c
d.label='d'
print("eval (a*b + c): ", d)
eval_cust_methods = (a.__mul__(b)).__add__(c)
print("eval_cust_methods (a*b + c): ", eval_cust_methods)

print("Children of eval1(a*b + c): ", d._prev)
print("Operation of eval1(a*b + c): ", d._op)

f = Value(-2.0, label = 'f')
L =d * f; L.label='L'
#########################

# Setting the values of Gradients for each respective Node after manually calculating it.
# Refer to video after 28:00 for details and also tab named "Derivatives - in Backpropogation" in Google doc for detailed explanation.
L.grad = 1.0
d.grad = -2.0
f.grad = 4.0
c.grad = -2.0
e.grad = -2.0
a.grad = 6.0
b.grad = -4.0

print("**** Visualizing the nodes involved in the operation ****")
dot = draw_dot(L)
dot.render('graph_output', view=True)   # writes graph_output.svg and opens it


"""
Test function to find derivative (of each varaiable that we choose) value after changing 'h'
"""
def lol():
  
  h = 0.001
  
  a = Value(2.0, label='a')
  b = Value(-3.0, label='b')
  c = Value(10.0, label='c')
  e = a*b; e.label = 'e'
  d = e + c; d.label = 'd'
  f = Value(-2.0, label='f')
  L = d * f; L.label = 'L'
  L1 = L.data
  
  a = Value(2.0, label='a')
  b = Value(-3.0, label='b')
  c = Value(10.0, label='c')
  e = a*b; e.label = 'e'
  d = e + c; d.label = 'd'
  d.data += h
  f = Value(-2.0, label='f')
  L = d * f; L.label = 'L'
  L2 = L.data
  
  print("Inside lol() and calculating (L2 - L1)/h: ", (L2 - L1)/h)
  
lol()

"""
Optimizing the weight of each nore (data here) based upon the graident received.
This is supposed to lower the final Gradient value of 'L'.
"""
a.data += 0.01 * a.grad
b.data += 0.01 * b.grad
c.data += 0.01 * c.grad
f.data += 0.01 * f.grad

e = a * b
d = e + c
L = d * f

print("Optimized gradient for L: ", L.data)


# Activation Function - tanh ....
plt.plot(np.arange(-5,5,0.2), np.tanh(np.arange(-5,5,0.2))); 
plt.grid();
plt.show();

"""
Neuron Output - We're now calculating the formula: x1w1 + x2w2 + .... + xnwn + b
"""
# inputs x1,x2
x1 = Value(2.0, label='x1')
x2 = Value(0.0, label='x2')
# weights w1,w2
w1 = Value(-3.0, label='w1')
w2 = Value(1.0, label='w2')
# bias of the neuron
b = Value(6.8813735870195432, label='b')
# x1*w1 + x2*w2 + b
x1w1 = x1*w1; x1w1.label = 'x1*w1'
x2w2 = x2*w2; x2w2.label = 'x2*w2'
x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
n = x1w1x2w2 + b; n.label = 'n'
o = n.tanh(); o.label = 'o'

# Setting the values of Gradients for each respective Node after manually calculating it.
# Refer to video aroud 01:13:00 for details in the video.
o.grad = 1.0 # Default initialization as last node's gradient will be equal to '1' ....
o._backward() # Sets Gradient for n ....
n._backward() # Sets Gradient for x1w1x2w2 = x1w1 + x2w2 and b ....
b._backward() # Nothing happens as its leaf node and its backward is initialized to empty ....
x1w1x2w2._backward() # Sets Gradient for x1w1 and x2w2 ....
x1w1._backward() # Sets Gradient for x1 and w1 ....
x2w2._backward() # Sets Gradient for x2 and w2 ....

print("**** Visualizing the nodes (formula) involved in the operation ****")

dot = draw_dot(o)
dot.render('formula_backward_graph', view=True)

print("**** Visualizing the topological graph of the nodes created in the graph while solving formula ****")
topo = []
visited = set()
def build_topo(v):
  if v not in visited:
    visited.add(v)
    for child in v._prev:
      build_topo(child)
    topo.append(v)
build_topo(o)
print("Printing topology: ", topo)
