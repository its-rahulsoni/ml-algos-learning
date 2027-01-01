import torch

# ==============================================================
# torch.sum(input, dim, keepdim=False, *, dtype=None)
# ==============================================================
# input   : the tensor to add up
# dim     : the dimension to collapse (an int or a tuple of ints)
# keepdim : if True, the collapsed dimension stays with size 1
# *       : not a parameter; arguments after it must be named
# dtype   : input is converted to this type before adding
#
# REMEMBER:
#   dim=0 -> move DOWN the rows      -> one sum per COLUMN
#   dim=1 -> move ACROSS the columns -> one sum per ROW
#   For shape (5, 10), the dim you name disappears from the shape.


# --------------------------------------------------------------
# STEP 1: Build a 5 x 10 matrix (5 rows, 10 columns)
# --------------------------------------------------------------
x = torch.arange(1, 51).reshape(5, 10)

#        c0  c1  c2  c3  c4  c5  c6  c7  c8  c9
# r0  [   1,  2,  3,  4,  5,  6,  7,  8,  9, 10 ]
# r1  [  11, 12, 13, 14, 15, 16, 17, 18, 19, 20 ]
# r2  [  21, 22, 23, 24, 25, 26, 27, 28, 29, 30 ]
# r3  [  31, 32, 33, 34, 35, 36, 37, 38, 39, 40 ]
# r4  [  41, 42, 43, 44, 45, 46, 47, 48, 49, 50 ]
#
# x[row, column]
# shape = (5, 10) -> dim 0 has size 5, dim 1 has size 10


# --------------------------------------------------------------
# CASE 1: dim=0 (COLUMN-WISE addition)
# --------------------------------------------------------------
# STEP 2: The row index changes, the column index stays fixed.
#         result[c] = x[0,c] + x[1,c] + x[2,c] + x[3,c] + x[4,c]
#
# STEP 3: Do this for each of the 10 columns.
#   c0:  1 + 11 + 21 + 31 + 41 = 105
#   c1:  2 + 12 + 22 + 32 + 42 = 110
#   c2:  3 + 13 + 23 + 33 + 43 = 115
#   c3:  4 + 14 + 24 + 34 + 44 = 120
#   c4:  5 + 15 + 25 + 35 + 45 = 125
#   c5:  6 + 16 + 26 + 36 + 46 = 130
#   c6:  7 + 17 + 27 + 37 + 47 = 135
#   c7:  8 + 18 + 28 + 38 + 48 = 140
#   c8:  9 + 19 + 29 + 39 + 49 = 145
#   c9: 10 + 20 + 30 + 40 + 50 = 150
#
# STEP 4: The 5 rows collapse: (5, 10) -> (10,)
col_sums = torch.sum(x, dim=0)
print(col_sums)
# tensor([105, 110, 115, 120, 125, 130, 135, 140, 145, 150])

# With keepdim=True: (5, 10) -> (1, 10)
print(torch.sum(x, dim=0, keepdim=True).shape)  # torch.Size([1, 10])


# --------------------------------------------------------------
# CASE 2: dim=1 (ROW-WISE addition)
# --------------------------------------------------------------
# STEP 5: The column index changes, the row index stays fixed.
#         result[r] = x[r,0] + x[r,1] + ... + x[r,9]
#
# STEP 6: Do this for each of the 5 rows.
#   r0:  1 +  2 +  3 +  4 +  5 +  6 +  7 +  8 +  9 + 10 =  55
#   r1: 11 + 12 + 13 + 14 + 15 + 16 + 17 + 18 + 19 + 20 = 155
#   r2: 21 + 22 + 23 + 24 + 25 + 26 + 27 + 28 + 29 + 30 = 255
#   r3: 31 + 32 + 33 + 34 + 35 + 36 + 37 + 38 + 39 + 40 = 355
#   r4: 41 + 42 + 43 + 44 + 45 + 46 + 47 + 48 + 49 + 50 = 455
#
# STEP 7: The 10 columns collapse: (5, 10) -> (5,)
row_sums = torch.sum(x, dim=1)
print(row_sums)
# tensor([ 55, 155, 255, 355, 455])

# With keepdim=True: (5, 10) -> (5, 1)
print(torch.sum(x, dim=1, keepdim=True).shape)  # torch.Size([5, 1])


# --------------------------------------------------------------
# STEP 8: Sanity check
# --------------------------------------------------------------
# Both directions add the same 50 numbers, so the totals match.
print(col_sums.sum())  # tensor(1275)
print(row_sums.sum())  # tensor(1275)