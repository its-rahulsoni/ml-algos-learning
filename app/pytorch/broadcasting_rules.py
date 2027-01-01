import torch

# ==============================================================
# PYTORCH BROADCASTING
# Source: https://docs.pytorch.org/docs/2.16/notes/broadcasting.html
# ==============================================================
# Broadcasting lets tensors of different shapes work together.
# Smaller sizes are expanded to match, without copying the data.
#
# THE RULE: compare shapes from RIGHT to LEFT.
# Each pair of sizes must satisfy at least one of:
#   1. they are equal
#   2. one of them is 1
#   3. one of them does not exist
#
# OUTPUT SHAPE:
#   1. Pad the shorter shape with 1s on the LEFT.
#   2. In each position, take the size that is not 1
#      (if both are equal, take that size).


# --------------------------------------------------------------
# 1. Same shape: always works
# --------------------------------------------------------------
x = torch.empty(5, 7, 3)
y = torch.empty(5, 7, 3)
print((x + y).shape)  # torch.Size([5, 7, 3])


# --------------------------------------------------------------
# 2. Matrix + row vector, step by step
# --------------------------------------------------------------
A = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])       # shape (2, 3)
b = torch.tensor([10, 20, 30])      # shape    (3,)

# Step 1: pad b      (3,) -> (1, 3)
# Step 2: last dim   3 and 3 -> equal
# Step 3: first dim  2 and 1 -> b's row is reused twice
#   [[10, 20, 30],
#    [10, 20, 30]]
print(A + b)
# tensor([[11, 22, 33],
#         [14, 25, 36]])


# --------------------------------------------------------------
# 3. Matrix + column vector
# --------------------------------------------------------------
c = torch.tensor([[100],
                  [200]])           # shape (2, 1)

# last dim:  3 and 1 -> c's column is reused 3 times
# first dim: 2 and 2 -> equal
print(A + c)
# tensor([[101, 102, 103],
#         [204, 205, 206]])


# --------------------------------------------------------------
# 4. BOTH tensors get expanded
# --------------------------------------------------------------
col = torch.tensor([[0], [10], [20]])  # shape (3, 1)
row = torch.tensor([1, 2, 3, 4])       # shape    (4,)

# (3, 1) and (1, 4) -> (3, 4)
print(col + row)
# tensor([[ 1,  2,  3,  4],
#         [11, 12, 13, 14],
#         [21, 22, 23, 24]])


# --------------------------------------------------------------
# 5. More dimensions
# --------------------------------------------------------------
x = torch.empty(5, 3, 4, 1)
y = torch.empty(   3, 1, 1)
#   position from right:   1st: 1 and 1  -> 1
#                          2nd: 4 and 1  -> 4
#                          3rd: 3 and 3  -> 3
#                          4th: 5 and -  -> 5
print((x + y).shape)  # torch.Size([5, 3, 4, 1])

x = torch.empty(5, 1, 4, 1)
y = torch.empty(   3, 1, 1)
print((x + y).shape)  # torch.Size([5, 3, 4, 1])

x = torch.empty(1)
y = torch.empty(3, 1, 7)
print((x + y).shape)  # torch.Size([3, 1, 7])


# --------------------------------------------------------------
# 6. Shapes that FAIL
# --------------------------------------------------------------
x = torch.empty(5, 2, 4, 1)
y = torch.empty(   3, 1, 1)
# 3rd from the right: 2 and 3 -> not equal, neither is 1
try:
    x + y
except RuntimeError as e:
    print("Error:", e)

# A size-0 dimension does not match a size-2 dimension
x = torch.empty((0,))
y = torch.empty(2, 2)
try:
    x + y
except RuntimeError as e:
    print("Error:", e)


# --------------------------------------------------------------
# 7. In-place operations (names ending in _)
# --------------------------------------------------------------
# The tensor being modified is NOT allowed to change shape.
x = torch.empty(5, 3, 4, 1)
y = torch.empty(   3, 1, 1)
print(x.add_(y).shape)  # OK: x already has the output shape

x = torch.empty(1, 3, 1)
y = torch.empty(3, 1, 7)
print((x + y).shape)    # OK out of place: torch.Size([3, 3, 7])
try:
    x.add_(y)           # FAILS: x would have to grow
except RuntimeError as e:
    print("Error:", e)


# --------------------------------------------------------------
# 8. Common trap: (N, 1) with (N,) gives (N, N)
# --------------------------------------------------------------
pred = torch.tensor([[1.0], [2.0], [3.0]])   # shape (3, 1)
target = torch.tensor([1.0, 2.0, 3.0])       # shape (3,)

print((pred - target).shape)                 # torch.Size([3, 3])
print(((pred - target) ** 2).mean())         # tensor(1.3333)  WRONG

# Fix: make the shapes match first
print(((pred.squeeze(1) - target) ** 2).mean())  # tensor(0.)  CORRECT


# --------------------------------------------------------------
# 9. Backwards compatibility (old PyTorch behaviour)
# --------------------------------------------------------------
# Old versions treated some tensors with the same NUMBER of
# elements as flat 1-D tensors. That behaviour is deprecated.
#   torch.ones(4, 1) + torch.ones(4)
#   old result shape: (4, 1)
#   new result shape: (4, 4)
# To get a warning for cases like this, set:
#   torch.utils.backcompat.broadcast_warning.enabled = True


# --------------------------------------------------------------
# 10. Check shapes without doing any math
# --------------------------------------------------------------
print(torch.broadcast_shapes((5, 1, 4, 1), (3, 1, 1)))
# torch.Size([5, 3, 4, 1])