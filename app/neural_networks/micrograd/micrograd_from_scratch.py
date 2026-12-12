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
#plt.show()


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
eval1 = e + c
eval1.label='d'
print("eval (a*b + c): ", eval1)
eval_cust_methods = (a.__mul__(b)).__add__(c)
print("eval_cust_methods (a*b + c): ", eval_cust_methods)

print("Children of eval1(a*b + c): ", eval1._prev)
print("Operation of eval1(a*b + c): ", eval1._op)

#########################

print("**** Visualizing the nodes involved in the operation ****")
dot = draw_dot(eval1)
dot.render('graph_output', view=True)   # writes graph_output.svg and opens it