import torch

x1 = torch.Tensor([2.0]).double()                ; x1.requires_grad = True
x2 = torch.Tensor([0.0]).double()                ; x2.requires_grad = True
w1 = torch.Tensor([-3.0]).double()               ; w1.requires_grad = True
w2 = torch.Tensor([1.0]).double()                ; w2.requires_grad = True
b = torch.Tensor([6.8813735870195432]).double()  ; b.requires_grad = True
n = x1*w1 + x2*w2 + b
o = torch.tanh(n)

print(o.data.item())
o.backward()

print('---')
print('x2', x2.grad.item())
print('w2', w2.grad.item())
print('x1', x1.grad.item())
print('w1', w1.grad.item())

print('---')
print("x1.is_leaf: ", x1.is_leaf, " x1.grad_fn: ", x1.grad_fn)   # True None  (you created it)
print("n.is_leaf: ", n.is_leaf, " n.grad_fn: ", n.grad_fn)     # False <AddBackward0>
print("o.grad_fn: ", o.grad_fn)                # <TanhBackward0>
print("o.grad_fn.next_functions: ", o.grad_fn.next_functions) # links to the previous nodes