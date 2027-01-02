from pathlib import Path

import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

file_path = Path(__file__).parent / "names.txt"
words = file_path.read_text(encoding="utf-8").splitlines()

print("words[:10]: ", words[:10])
print("len(words): ", len(words))

print("Min word length: ", min(len(w) for w in words))
print("Max word length: ", max(len(w) for w in words))

print("\n------------------------------------")
print("**** Printing Bigram for first 3 words ****\n")

for w in words[:3]:
  print("Word: ", list(w))
  """
    w[1:] is the word without its first letter, and zip matches the two strings position by position. For w = "emma":

    w     :  e     m     m     a
    w[1:] :  m     m     a
             ↓     ↓     ↓
    pairs : (e,m) (m,m) (m,a)

    zip stops when the shorter string runs out, so the last a in w gets no partner. A word with n letters therefore gives n − 1 pairs.

    Your output splits up like this:

    Word	Bigrams	            Count
    emma	em, mm, ma	        3
    olivia	ol, li, iv, vi, ia	5
    ava	    av, va	            2
  """
  for ch1, ch2 in zip(w, w[1:]):
    print("ch1: ", ch1, " ch2: ", ch2)


print("\n------------------------------------")
print("**** Printing Bigram with start and end ****\n")
b = {}
for w in words[:3]:
  chs = ['<S>'] + list(w) + ['<E>']
  for ch1, ch2 in zip(chs, chs[1:]):
    print("ch1: ", ch1, " ch2: ", ch2)

print("\n------------------------------------")
print("**** Printing Bigram using biagram obejcts ****\n")

"""
Python	        Java
b = {}	        Map<List<String>, Integer> b = new LinkedHashMap<>();
b[key] = 1	    b.put(key, 1);
b[key]	        b.get(key) (Python raises KeyError if missing, Java returns null)
b.get(key, 0)	b.getOrDefault(key, 0)
"""
b = {}                                   # empty dictionary (like HashMap in Java), created once
for w in words[:3]:                      # emma, olivia, ava
  chs = ['<S>'] + list(w) + ['<E>']      # ['<S>', 'e', 'm', 'm', 'a', '<E>']
  for ch1, ch2 in zip(chs, chs[1:]):     # each neighbouring pair
    bigram = (ch1, ch2)                  # e.g. ('e', 'm')
    b[bigram] = b.get(bigram, 0) + 1     # add 1 to this pair's count
    print("Dictionary b: ", b)           # show the whole dictionary so far

print("\n--------------------------------\n")
print("Entire Dictionary Items: ", b.items())           # show the whole dictionary so far

"""
print b vs print b.item():

b is the dictionary itself, while b.items() is a view of its key-value pairs, 
like map.entrySet() in Java. They hold the same data in a different shape.

With a small example:

python
b = {('<S>', 'e'): 1, ('e', 'm'): 1}

print(b)
# {('<S>', 'e'): 1, ('e', 'm'): 1}

print(b.items())
# dict_items([(('<S>', 'e'), 1), (('e', 'm'), 1)])

In the second output, each entry is a tuple of (key, value).
"""
print("\n---- Sorted Dictionary - Ascending ------------")
print("\nSorted dictionay b: ", sorted(b.items(), key=lambda kv: kv[1]))

print("\n---- Sorted Dictionary - Descending ------------")
print("\nSorted dictionay b: ", sorted(b.items(), key=lambda kv: -kv[1]))


print("\n---- Using PyTorch ------------")
a = torch.zeros((3, 5), dtype=torch.int32)
print("pytorch a: \n", a)
print("pytorch a.dtype: ", a.dtype)

a[1,3] = 22
print("pytorch a after updating value at index [1,3]: \n", a)

print("\n---- Creating tensor-array for our 28 characters ------------")
N = torch.zeros((28, 28), dtype=torch.int32)

for w in words:
  chs = ['<S>'] + list(w) + ['<E>']
  for ch1, ch2 in zip(chs, chs[1:]):
    bigram = (ch1, ch2)
    b[bigram] = b.get(bigram, 0) + 1  

print("\n---- Join words ------------")
chars = sorted(list(set(''.join(words))))
print("join(words) sorted list: \n", chars)
print("join(words) length: ", len(chars))

print("\n---- Lookup Table ------------")
"""
enumerate() is a built-in Python function that adds a counter to each item as you loop, so you get the position and the value together. 
It's a function you pass chars to, not a method on the list.
"""
stoi = {s:i for i,s in enumerate(chars)}
stoi['<S>'] = 26
stoi['<E>'] = 27
print("stoi: ", stoi)


# =====================================================================
# BIGRAM COUNTING (Karpathy, makemore part 1)
# ---------------------------------------------------------------------
# Assumes `words`, `stoi` and `N` are already created above this code:
#   words : list of names, e.g. ['emma', 'olivia', 'ava', ...]
#   stoi  : character -> number ("string to integer")
#           a=1, b=2, ... z=26, <S>=26, <E>=27
#   N     : torch.zeros((28, 28), dtype=torch.int32)
#
# WHAT IS A BIGRAM?
#   Two NEIGHBOURING characters. It need not be a real word.
#   "Name starts with e" (<S>, e) is also a bigram.
#
# MY DOUBT: does N store the 2-letter combinations like "em", "mm"?
#   ANSWER: No. N stores only HOW MANY TIMES each combination occurred.
#   The combination is the POSITION of the box:
#       row    = first character
#       column = next character
#       value  = count
#   e.g. N[stoi['e'], stoi['m']] = number of times 'm' came after 'e'.
#   There is a box for every possible pair. Unseen pairs hold 0.
#
# EXAMPLE: counts for only ONE word, "emma"
#   Pairs: <S>e, em, mm, ma, a<E>
#
#                      next character
#                      a    e    m   <E>
#   first      a       0    0    0    1
#   character  e       0    0    1    0
#              m       1    0    1    0
#              <S>     0    1    0    0
#
#   (Only the rows and columns used by "emma" are shown, in index order.)
#
# WARNING (bug): 'z' and <S> are BOTH 26, so their counts get mixed.
#   FIX: use one marker '.' for start and end:
#       stoi = {s: i+1 for i, s in enumerate(chars)}
#       stoi['.'] = 0
#       N = torch.zeros((27, 27), dtype=torch.int32)
#       chs = ['.'] + list(w) + ['.']
# =====================================================================

# Take one name at a time, e.g. w = "emma"
for w in words:
  # Split the name into characters and add start/end markers:
  # ['<S>', 'e', 'm', 'm', 'a', '<E>']
  chs = ['<S>'] + list(w) + ['<E>']

  # chs[1:] is the same list without its first item.
  # zip pairs the two lists position by position:
  # (<S>,e) (e,m) (m,m) (m,a) (a,<E>)
  # ch1 = current character, ch2 = next character
  for ch1, ch2 in zip(chs, chs[1:]):
    # The grid needs numbers, not characters.
    ix1 = stoi[ch1]   # row number,    e.g. stoi['e'] = 5
    ix2 = stoi[ch2]   # column number, e.g. stoi['m'] = 13

    # Add 1 to the count for this pair.
    # Java equivalent: N[ix1][ix2]++;
    # For "emma": N[26,5], N[5,13], N[13,13], N[13,1], N[1,27]
    N[ix1, ix2] += 1

# Runs ONCE, after all names are counted (it is not indented).
# Prints the whole grid; each [...] block is one row.
print("N: ", N)

print("\n--------- Using Matplotlib to plot this 28 * 28 array in a graph ----------------\n")



# =====================================================================
# DRAW THE BIGRAM COUNT GRID 'N' AS A COLOURED PICTURE
# ---------------------------------------------------------------------
# Paste this BELOW the code that fills N.
# It needs the 27 x 27 version of the grid:
#     stoi = {s: i+1 for i, s in enumerate(chars)}   # a=1 ... z=26
#     stoi['.'] = 0                                  # start/end marker
#     N = torch.zeros((27, 27), dtype=torch.int32)
#     chs = ['.'] + list(w) + ['.']                  # inside the loop
#
# In the picture:
#     row    = first character
#     column = next character
#     number = how many times that pair occurred
#     colour = darker blue means a higher count
# =====================================================================


# itos = "integer to string": the reverse of stoi.
# stoi.items() gives (character, number) pairs; we swap them.
# Example: stoi['e'] = 5  ->  itos[5] = 'e'
itos = {i: s for s, i in stoi.items()}
print("itos: ", itos)

# Create a blank canvas, 16 inches wide and 16 inches tall.
# It must be large so that the text in 729 boxes stays readable.
plt.figure(figsize=(16, 16))

# Draw N as a grid of coloured squares, one square per count.
# cmap='Blues' chooses the colour scale: small = light, large = dark.
plt.imshow(N, cmap='Blues')

# Outer loop: i is the ROW number, 0 to 26 (the first character).
for i in range(28):

    # Inner loop: j is the COLUMN number, 0 to 26 (the next character).
    # Together the two loops visit all 27 x 27 = 729 boxes.
    for j in range(28):

        # Build the label for this box from the two characters.
        # Example: i=5, j=13  ->  'e' + 'm'  ->  "em"
        chstr = itos[i] + itos[j]

        # Write the pair in the UPPER half of the box.
        # Position is (x, y), so column j comes BEFORE row i.
        # ha = horizontal alignment: centred.
        # va = vertical alignment: 'bottom' of the text sits on the
        #      middle of the box, so the text appears above the middle.
        plt.text(j, i, chstr, ha="center", va="bottom", color='gray')

        # Write the count in the LOWER half of the box.
        # N[i, j] is a tensor holding one number;
        # .item() converts it to a normal Python int.
        # va='top' hangs the text below the middle of the box.
        plt.text(j, i, N[i, j].item(), ha="center", va="top", color='gray')

# Hide the axis lines and numbers around the picture.
plt.axis('off')

# Open the window and display the finished picture.
# (In a normal script, execution pauses here until you close the window.)
plt.show()

# ---------------------------------------------------------------------------------------

print("------ Creating a new array with just a '.' instead of start line and end line")

# Fresh 27x27 zero tensor (fixes the leftover 552 in N[0, 0])
N = torch.zeros((27, 27), dtype=torch.int32)

stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
print("stoi #02: ", stoi)
itos = {i: s for s, i in stoi.items()}
print("itos #02: ", itos)

# Take one name at a time, e.g. w = "emma"
for w in words:
  # Split the name into characters and add start/end markers:
  # ['<S>', 'e', 'm', 'm', 'a', '<E>']
  chs = ['.'] + list(w) + ['.']

  # chs[1:] is the same list without its first item.
  # zip pairs the two lists position by position:
  # (<S>,e) (e,m) (m,m) (m,a) (a,<E>)
  # ch1 = current character, ch2 = next character
  for ch1, ch2 in zip(chs, chs[1:]):
    # The grid needs numbers, not characters.
    ix1 = stoi[ch1]   # row number,    e.g. stoi['e'] = 5
    ix2 = stoi[ch2]   # column number, e.g. stoi['m'] = 13

    # Add 1 to the count for this pair.
    # Java equivalent: N[ix1][ix2]++;
    # For "emma": N[26,5], N[5,13], N[13,13], N[13,1], N[1,27]
    N[ix1, ix2] += 1

# Runs ONCE, after all names are counted (it is not indented).
# Prints the whole grid; each [...] block is one row.
print("N: ", N)

print("\n---- Join words ------------")
chars = sorted(list(set(''.join(words))))

# Create a blank canvas, 16 inches wide and 16 inches tall.
# It must be large so that the text in 729 boxes stays readable.
plt.figure(figsize=(16, 16))

# Draw N as a grid of coloured squares, one square per count.
# cmap='Blues' chooses the colour scale: small = light, large = dark.
plt.imshow(N, cmap='Blues')

# Outer loop: i is the ROW number, 0 to 26 (the first character).
for i in range(27):

    # Inner loop: j is the COLUMN number, 0 to 26 (the next character).
    # Together the two loops visit all 27 x 27 = 729 boxes.
    for j in range(27):

        # Build the label for this box from the two characters.
        # Example: i=5, j=13  ->  'e' + 'm'  ->  "em"
        chstr = itos[i] + itos[j]

        # Write the pair in the UPPER half of the box.
        # Position is (x, y), so column j comes BEFORE row i.
        # ha = horizontal alignment: centred.
        # va = vertical alignment: 'bottom' of the text sits on the
        #      middle of the box, so the text appears above the middle.
        plt.text(j, i, chstr, ha="center", va="bottom", color='gray')

        # Write the count in the LOWER half of the box.
        # N[i, j] is a tensor holding one number;
        # .item() converts it to a normal Python int.
        # va='top' hangs the text below the middle of the box.
        plt.text(j, i, N[i, j].item(), ha="center", va="top", color='gray')

# Hide the axis lines and numbers around the picture.
plt.axis('off')

# Open the window and display the finished picture.
# (In a normal script, execution pauses here until you close the window.)
plt.show()


print("\n------ Printing 1D array row ---------")
print("Row 0: ", N[0, :])

print("\n----- Preparaing Probability Distribution--------")
p = N[0].float()
p = p / p.sum()
print("Probability Distribution for Row #00: ", p)

##########################################################################################

print("# -------------- Random Numbers Probability Distribution -----------------------")
g = torch.Generator().manual_seed(2147483647)
ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
print("p is the first row of N converted into probabilities, not the raw counts. Len: ", len(p), " Values: ", p)    # expect 27 values if p comes from N[0]
print("ix: ", ix , " itos[ix]: ", itos[ix])

g = torch.Generator().manual_seed(2147483647)
p = torch.rand(3, generator=g)
p = p / p.sum()
# p holds the probability of drawing each INDEX: 0, 1 and 2.
# Example: p = [0.6064, 0.3033, 0.0903]
#   index 0 -> about 60%, index 1 -> about 30%, index 2 -> about 9%
# These are long-run averages, not exact counts. In only 10 draws
# we got: 0 -> 4 times, 1 -> 4 times, 2 -> 2 times.
print("3 - Random Numbers Probability Distribution: ", p)


print("Sample Space as per random probability distribution")
sample_space = torch.multinomial(p, num_samples=10, replacement=True, generator=g)
print("sample_space: ", sample_space)

# Explanation on replacement = true setting ....
# torch.multinomial: what does `replacement` do?
# It decides whether an index can be picked AGAIN.
#
# p = [0.6064, 0.3033, 0.0903]   -> probabilities of index 0, 1, 2
#
# replacement=True  (put the ball back)
#   - Indexes can repeat; probabilities stay the same for every draw
#   - Any num_samples is allowed
#   - e.g. [1, 1, 2, 0, 0, 2, 1, 1, 0, 0]
#
# replacement=False (keep the ball out)   <- DEFAULT
#   - Each index appears at most once
#   - num_samples can't exceed the number of items (3 here), else error
#   - e.g. [0, 1, 2]
#
# Example: if index 0 is drawn first with replacement=False
#   | index | before | next draw             |
#   |-------|--------|-----------------------|
#   |   0   | 0.6064 | removed               |
#   |   1   | 0.3033 | 0.3033/0.3936 ≈ 0.77  |
#   |   2   | 0.0903 | 0.0903/0.3936 ≈ 0.23  |
#
# makemore uses True: letters can repeat in a name (e.g. "emma").

##########################################################################################

print("# -------------- Biagram Names Generation -----------------------")

# =====================================================================
# MAKEMORE PART 1: GENERATING NAMES WITH A BIGRAM MODEL
# =====================================================================
#
# SUMMARY OF WHAT HAPPENED BEFORE THIS CODE
#   1. Read the names from names.txt.
#   2. A bigram = two neighbouring characters, e.g. ".e", "em", "a."
#   3. stoi: character -> number ('.'=0, a=1, ... z=26)
#      itos: number -> character
#   4. N is a 27 x 27 grid of counts.
#      row = current character, column = next character
#   5. This code uses those counts to invent 20 new names.
#
# ---------------------------------------------------------------------
# MY QUESTIONS AND THE ANSWERS
#
# Q: Does N store letter pairs like "em", "mm"?
# A: No. It stores HOW MANY TIMES each pair occurred.
#    The pair is the position of the box. e.g. "ma" occurred 2590 times.
#
# Q: What is in row 0?
# A: Counts for "..", ".a", ".b" ... ".z" (how names START).
#    ".." is 0, so a name can never be empty.
#
# Q: What does p = N[ix].float() do?
# A: Takes the whole ROW of the current character and makes the counts
#    decimals. Example, row 'm': 2590 of 6642 are 'a' -> 0.39
#
# Q: What does replacement=True / False mean?
# A: True: an index can be picked again. False (default): it can't.
#    With num_samples=1 it makes no difference.
#
# Q: Karpathy got 'm' but I got 'c'. Is my code wrong?
# A: No. PyTorch doesn't promise the same random numbers across
#    versions or platforms, even with the same seed.
#
# Q: Where is i updated in the for loop?
# A: Automatically. range(20) supplies 0, 1, ... 19.
#
# ---------------------------------------------------------------------
# THE IDEA IN PLAIN ENGLISH
#   There are 27 bags, one per character. Each bag holds slips showing
#   what came after that character in real names.
#   Start at the '.' bag, pull a slip, write it down, go to THAT
#   letter's bag, and repeat until the slip says '.'.
#
# MY FIRST OUTPUT: cexze.
#   row used (current)  ->  picked     out so far
#   '.' (0)             ->  'c' (3)    c
#   'c' (3)             ->  'e' (5)    ce
#   'e' (5)             ->  'x' (24)   cex
#   'x' (24)            ->  'z' (26)   cexz
#   'z' (26)            ->  'e' (5)    cexze
#   'e' (5)             ->  '.' (0)    cexze.  -> STOP
#
# WHY NAMES LOOK ODD: the model remembers only the PREVIOUS character.
#
# ---------------------------------------------------------------------
# Q: What if p = torch.ones(27) / 27.0 instead of using N?
#
#                        UNIFORM p             LEARNED p (from N)
#   Chance per char      all 1/27 (3.7%)       based on real counts
#   Uses previous char?  No                    Yes
#   Uses N?              No                    Yes
#   Result               random letters        roughly name-like
#
#   UNIFORM is like an UNTRAINED model.
#
#   My outputs:
#     uniform:  cexzm.  zoglkurkicqzktyhwmvmzimjttainrlkfukzkktda.
#     learned:  cexze.  momasurailezitynn.
#
#   Why are uniform names longer?
#     A name ends only when '.' is drawn.
#     Uniform: always 1/27, so about 27 draws per name on average.
#     Learned: after 'a' about 20% chance of '.', after 'n' about 37%.
#
#   Why do both start with "cexz"?
#     Same seed -> same underlying random numbers, mapped through
#     different probabilities.
# =====================================================================

# Needs torch, N (27 x 27) and itos to be created above this code.

# Random number generator with a fixed seed, so runs are repeatable.
# Created ONCE, outside the loops. Inside, every name would be the same.
g = torch.Generator().manual_seed(2147483647)

# Make 20 names. i goes 0..19 automatically.
# e.g. when i = 0, we get "cexze."
for i in range(20):

  # Empty list for this name's characters.
  # e.g. it grows: ['c'] -> ['c','e'] -> ... -> ['c','e','x','z','e','.']
  out = []

  # Start at index 0, which is '.', meaning "start of a name".
  ix = 0

  # Keep picking characters until we pick '.'
  # e.g. "cexze." takes 6 rounds.
  while True:

    # Counts row of the CURRENT character.
    # e.g. round 1: row '.', round 2: row 'c', round 3: row 'e'
    p = N[ix].float()

    # Divide by the row total, so the 27 values add up to 1.
    # e.g. in row '.', 'c' gets 0.0481 (a 4.8% chance)
    p = p / p.sum()

    # Its impact on output is shared in above detailed description ....
    # p = torch.ones(27) / 27.0

    # Weighted random pick of the NEXT character's index.
    # Likelier characters are picked more often.
    # .item() turns tensor([3]) into the number 3.
    # This new ix chooses the row in the next round.
    # e.g. round 1: ix = 3 ('c'), round 2: ix = 5 ('e')
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()

    # Convert the number to a character and add it to the list.
    # e.g. itos[3] = 'c'
    out.append(itos[ix])

    # Picked '.'? Then the name has ended.
    # e.g. round 6: row 'e' gave '.', so we stop.
    if ix == 0:
      break   # leaves the while loop only

  # Join the list into one string and print it, once per name.
  # e.g. ['c','e','x','z','e','.'] -> cexze.
  print(''.join(out))


#######################################################################################################################

# This '1' is added to avoid getting 0 probability bcoz log(0) will be INFINITY.
# There are some conbinations that have 0 combinations like 'jq'. Video 01:02:00 discusses
P = (N+1).float()
print("P.sum(): ", P.sum()) # Sum of all the elements in N (27 * 27 matrix)
#print("N.float(): ", N.float())

#P = P / P.sum()
#print("P / P.sum(): ", P)
"""
We dont want to do this P / P.sum(). Bcoz P.sum() is the sum of all the cells in our 27 * 27 matrix.
So what this acheives is that it divides each cell of the matrix by this total.

Our objective is to sum all columns of each row and then divide each cell of that row by that total (row specific).
"""

print("P.shape(): ", P.shape)

p_sum0 = P.sum(0, keepdim=True)
print("p_sum0.shape: ", p_sum0.shape, "\nP.sum(0): ", p_sum0)
p_sum1 = P.sum(1, keepdim=True)
print("p_sum1.shape: ", p_sum1.shape, "\nP.sum(1): ", p_sum1)

# Explanation of this below step (what is 'P'?) is below the print statements ....
P = P / P.sum(1, keepdim=True)
print("P / P.sum(1, keepdim=True): ", P)
print("P[0].sum(): ", P[0].sum())
# ------------------------------------------------------------
# TURNING BIGRAM COUNTS INTO PROBABILITIES
# ------------------------------------------------------------
# N is a 27 x 27 array holding the count of each 2-character pair.
# Each count is divided by the TOTAL COUNT of its row
# (not by the probability of the row).
#
#     P[i, j] = N[i, j] / (sum of all counts in row i)
#
# SIZES
#     P before dividing           : 27 x 27
#     P.sum(1, keepdim=True)      : 27 x 1   (one total per row)
#     P after dividing            : 27 x 27
#
# The 1 in sum(1, ...) means "add across the columns",
# which gives one total for each row.
#
# HOW 27 x 27 IS DIVIDED BY 27 x 1
# PyTorch uses BROADCASTING: it behaves as if the single column
# of totals were copied 27 times side by side. So every number
# in a row is divided by that row's total.
#
# SMALL EXAMPLE (only 3 characters, made-up counts)
#
#     N (counts)    .     a     b     Row total
#         .         0     3     1         4
#         a         2     1     2         5
#         b         6     4     0        10
#
# After dividing:
#
#         P         .     a     b     Row sum
#         .        0.00  0.75  0.25      1
#         a        0.40  0.20  0.40      1
#         b        0.60  0.40  0.00      1
#
# WHAT P CONTAINS
# P[i, j] is the probability that the NEXT character is j,
# given that the CURRENT character is i.
# In the example, the row for "a" says that after "a" there is
# a 40% chance the name ends, 20% that another "a" follows,
# and 40% that "b" follows.
#
# Each row is its own probability distribution and adds to 1.
# The columns don't have to.
#
# WHY keepdim=True MATTERS
# Without it, the totals have size [27] instead of [27, 1].
# PyTorch would then treat them as a row and divide each COLUMN
# by a total. You'd get no error, just wrong probabilities.
#
# CHECK: P.sum(1) should give 27 ones.
# ------------------------------------------------------------

print("\n\n*********** Using the array of Probability Distribution for each Row to generate biagrams *************\n\n")
g = torch.Generator().manual_seed(2147483647)

for i in range(5):
  out = []
  ix = 0
  while True:
    p = P[ix]
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print(''.join(out))

#####################################################################################################

print("\n\n########## Printing biagrams along with their Log Probabilities ###########\n")
log_likelihood = 0.0
n = 0

for w in words[:3]:
  #for w in ["andrejq"]:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    # prob = P[ix1, ix2] is the probability that ch2 comes next, given that the current character is ch1.
    prob = P[ix1, ix2]
    # Explanation of all these logarithmic concepts is just after this code block ....
    logprob = torch.log(prob)
    log_likelihood += logprob
    n += 1
    print(f'{ch1}{ch2}: {prob:.4f}: {logprob:.4f}')

print(f'{log_likelihood:.4f}')

# nll -> Negative Log Likelihood ....
nll = -log_likelihood
print(f'{nll=}')
print("nll/n: ", f'{nll/n}')

"""
=====================================================================
NOTES: LIKELIHOOD, LOG LIKELIHOOD AND NEGATIVE LOG LIKELIHOOD (NLL)
Karpathy's lecture (bigram character model), around 57:00
https://www.youtube.com/watch?v=PaCmpygFfXo&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&index=2
=====================================================================


0. THE CODE THESE NOTES EXPLAIN
---------------------------------------------------------------------
    log_likelihood = 0.0
    n = 0

    for w in words[:3]:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            # probability that ch2 comes next, given current char is ch1
            prob = P[ix1, ix2]
            logprob = torch.log(prob)
            log_likelihood += logprob
            n += 1
            print(f'{ch1}{ch2}: {prob:.4f}: {logprob:.4f}')

    print(f'{log_likelihood:.4f}')

    nll = -log_likelihood          # Negative Log Likelihood
    print(f'{nll=}')
    print("nll/n: ", f'{nll/n}')   # average NLL = our loss


1. THE BIG QUESTION: HOW GOOD IS THE MODEL?
---------------------------------------------------------------------
We built a table P of bigram probabilities.
P[ix1, ix2] = probability that character ix2 comes after ix1.

Now we need ONE number that says how good this table is.

Idea: look at the real data. For every bigram that actually occurs,
ask "what probability did my model give to this?"
A good model gives high probability to what really happened.

'.' marks the start and the end of a word.
So "emma" becomes . e m m a .  which has 5 bigrams.

    bigram    prob      log(prob)
    ------    ------    ---------
    .e        0.0478    -3.04
    em        0.0377    -3.28
    mm        0.0253    -3.68
    ma        0.3899    -0.94
    a.        0.1960    -1.63


2. LIKELIHOOD
---------------------------------------------------------------------
Likelihood = probability the model gives to the whole data.
We get it by MULTIPLYING the bigram probabilities:

    0.0478 × 0.0377 × 0.0253 × 0.3899 × 0.1960 ≈ 0.0000035

Higher likelihood = the model finds the real data less surprising
                  = better model of that data.

PROBLEM: multiplying thousands of small numbers gives a number so
tiny that the computer rounds it to 0.


3. LOG LIKELIHOOD
---------------------------------------------------------------------
Log turns multiplication into addition:

    log(a × b × c) = log(a) + log(b) + log(c)

So for "emma":

    (-3.04) + (-3.28) + (-3.68) + (-0.94) + (-1.63) = -12.57

This is why the loop does:  log_likelihood += logprob

Log is MONOTONIC (it only goes up as x goes up), so the model with
the higher likelihood also has the higher log likelihood.
The ranking of models does not change.


4. UNDERSTANDING LOG FOR VALUES BETWEEN 0 AND 1
---------------------------------------------------------------------
torch.log is the NATURAL log (base e, e ≈ 2.718).
log(x) asks: "to what power must I raise e to get x?"

    e⁰  = 1        so  log(1)      =  0
    e⁻¹ ≈ 0.368    so  log(0.368)  = -1
    e⁻² ≈ 0.135    so  log(0.135)  = -2
    e⁻⁵ ≈ 0.0067   so  log(0.0067) = -5

A number smaller than 1 needs a NEGATIVE power (e⁻³ = 1/e³).

GRAPH OF log(x):

  log(x)
    0.0 |                                                 *
   -0.5 |                             *
   -1.0 |                 *
   -1.5 |          *
   -2.0 |      *
   -2.5 |   *
   -3.0 | *
   -3.5 | *
   -4.0 |*
   -4.5 |*
   -5.0 |*
    ... |*   keeps falling towards negative infinity
        +--------------------------------------------------
        0           0.25         0.5          0.75       1   x

    x          log(x)
    --------   ------
    1             0
    0.5         -0.69
    0.1         -2.30
    0.01        -4.61
    0.001       -6.91
    0.000001   -13.82
    0          -infinity (PyTorch returns -inf)

WHY NEGATIVE INFINITY?
Every time x becomes 10 times smaller, log(x) drops by about 2.30.
We can keep dividing by 10 forever without reaching 0, so the log
keeps falling with no bottom. No finite power of e equals 0.

THE SHAPE MATTERS:
    near 1: almost flat.  0.9 -> 1.0     changes log by 0.11
    near 0: very steep.   0.001 -> 0.101 changes log by 4.62

Try it:
    x = torch.tensor([1.0, 0.5, 0.1, 0.01, 0.001, 0.0])
    print(torch.log(x))


5. NEGATIVE LOG LIKELIHOOD (NLL)
---------------------------------------------------------------------
Probabilities are between 0 and 1, so their logs are zero or negative.
In machine learning we like a LOSS: lower is better, 0 is perfect.
So we flip the sign:  nll = -log_likelihood

Flip the graph in section 4 upside down and you get -log(x).

    prob given to      -log(prob)    meaning
    correct char
    --------------     ----------    --------------------------
    1.0                0             perfectly sure and right
    0.5                0.69          fairly good
    0.037 (1/27)       3.30          random guessing (27 chars)
    0.001              6.91          badly wrong
    0                  infinity      said "impossible" but it happened

The model is punished heavily for calling something that really
happened "nearly impossible".


6. AVERAGE NLL (THE FINAL LOSS)
---------------------------------------------------------------------
Divide by the number of bigrams, n:

    "emma":  12.57 / 5 ≈ 2.51

This lets us compare datasets of different sizes.
For the first three words the lecture gets about 2.42, which is
better than random guessing (3.30).


7. SMOOTHING
---------------------------------------------------------------------
If any bigram in the data has probability 0, then log(0) = -inf and
the loss becomes infinite.

Fix: add fake counts before normalizing, e.g.  P = (N+1).float()
(then divide each row by its sum). No bigram has zero probability.


8. KARPATHY'S SUMMARY, EXPLAINED
---------------------------------------------------------------------
"Equivalent" means the SAME parameter values win at every step,
even though the number itself changes.

PARAMETERS = the adjustable numbers in the model
    counting model: the probabilities in P
    neural network: the weights
"w.r.t." = "with respect to" = the things we are allowed to change.

Line 1: MAXIMIZE the likelihood of the data w.r.t. model parameters
        -> make the real names as probable as possible.

Line 2: same as MAXIMIZING the log likelihood
        -> log is monotonic, and now we add instead of multiply.

Line 3: same as MINIMIZING the negative log likelihood
        -> flip the sign so it behaves like a loss.

Line 4: same as MINIMIZING the average negative log likelihood
        -> divide by n; for a fixed dataset this does not change
           which model is best.

    step                       value for "emma"    better is
    -----------------------    ----------------    ---------
    likelihood                 0.0000035           higher
    log likelihood             -12.57              higher
    negative log likelihood    12.57               lower
    average NLL                2.51                lower


9. CONNECTION TO NEURAL NETWORKS
---------------------------------------------------------------------
Counting + normalizing already gives the P that maximizes the
likelihood of a bigram model on the training data (before smoothing).

A neural network instead LEARNS the probabilities:

    random weights
          |
          v
    predict probabilities
          |
          v
    compute average NLL (the loss)
          |
          v
    backpropagation: how does each weight affect the loss?
          |
          v
    nudge weights to lower the loss
          |
          +----> repeat from "predict probabilities"

With only one previous character as input, the network should end up
with roughly the same probabilities and loss as the counting table.

Why bother then? The network approach can be extended to use MANY
previous characters, where a table of counts becomes impractically
large.

This NLL loss is also called CROSS-ENTROPY LOSS.
In PyTorch: F.cross_entropy (it takes the raw network outputs,
called logits, not probabilities).
It is used in image classifiers and large language models.


10. WHY LOG IS SO IMPORTANT
---------------------------------------------------------------------
- Numerical stability: adding logs avoids products collapsing to 0.
- Easier gradients: the derivative of a sum is the sum of the
  derivatives, much simpler than differentiating a long product.
- Strong penalty for confident mistakes: -log(p) shoots up as p
  approaches 0, giving a strong learning signal.
- Pairs well with softmax: softmax uses exp to turn network outputs
  into probabilities, and log undoes exp, so the math is clean.


ONE LINE TO REMEMBER
---------------------------------------------------------------------
Training = make the real data more probable
         = make the average negative log likelihood smaller.
=====================================================================
"""
############################
############################
"""
=====================================================================
NOTES: "ANDREJ", THE N MATRIX AND RANDOM GUESSING
Karpathy's lecture, around 1:00:00
=====================================================================

For Code: for w in words["andrej"]:

1. WHY DOES "Andrej" (lowercase "andrej") GET A HIGH LOSS?
---------------------------------------------------------------------
Average NLL (nll/n) for "andrej" is about 3.039.
Karpathy says this is because the bigram 'ej' is very uncommon:
in the training names, 'e' is hardly ever followed by 'j'.
So the model gives 'ej' a very low probability, which pushes the
loss up.

    bigram    prob      -log(prob)    (approximate values)
    ------    ------    ----------
    .a        0.138     1.98
    an        0.160     1.83
    nd        0.038     3.26
    dr        0.077     2.56
    re        0.134     2.01
    ej        0.0027    5.91   <-- the culprit
    j.        0.024     3.72

'ej' gets about 0.27%, well below random guessing (about 3.7%).
Without it, the average of the other six would be about 2.56.

This reflects only this dataset, not how good the name "Andrej" is.


2. WHERE DO THE BIGRAM COUNTS COME FROM? THE N MATRIX
---------------------------------------------------------------------
N is built by going through all the names in names.txt (about 32,000)
and counting every adjacent pair of characters.
That counting IS the "training" of this model.
The matplotlib grid is a picture of N.

- N is 27 x 27: 26 letters plus '.'
- row    = current character
- column = next character
- N holds COUNTS
- P holds PROBABILITIES: N (plus 1 if smoothing) with each row
  divided by its row total

For 'ej': row 'e', column 'j' has a count of just 55.
Row 'e' has about 20,400 counts in total, so:

    55 / 20,400 ≈ 0.0027 = 0.27%

"Uncommon" is relative to the ROW: 55 times is tiny compared with
all the times something followed 'e'.

Code to check:
    i, j = stoi['e'], stoi['j']
    print(N[i, j].item())      # times j followed e
    print(N[i].sum().item())   # times anything followed e
    print(P[i, j].item())      # roughly the first / the second


3. WHAT IS RANDOM GUESSING AND HOW IS IT CALCULATED?
---------------------------------------------------------------------
A model that has learned NOTHING. It treats all 27 characters as
equally likely, whatever the current character is.

    probability of each = 1/27 ≈ 0.037
    loss = -log(1/27) = log(27) ≈ 3.30

Every bigram gets the same loss, so the average is also 3.30,
on any dataset.

Code to check:
    p = torch.tensor(1/27)
    print(-torch.log(p))   # tensor(3.2958)

It works as a BASELINE:

    average NLL    what it means
    -----------    --------------------------------------
    0              perfect, always certain and right
    about 2.45     our bigram model on all the names
    3.30           knows nothing
    above 3.30     worse than knowing nothing on this data

"andrej" scores 3.04, only a little better than guessing, mostly
because of 'ej'.

Without smoothing, a bigram with a count of 0 would make the loss
infinite, which is far worse than guessing.
=====================================================================
"""

########################################################################################################
########################################################################################################
print("***** Switching from counting to a neural network, and the first step is to build the training data for it. *****")
"""
=====================================================================
WHAT ARE WE TRYING TO ACHIEVE? (around 1:07:00 of the lecture)
=====================================================================

So far we built the bigram model by COUNTING (the N matrix).
Now we want a NEURAL NETWORK to learn the same thing.

Step one is to create the training data: pairs of (input, target).

    xs = current character  (input to the network)
    ys = next character     (the correct answer / label)

Both are stored as numbers using stoi:  '.' = 0, 'a' = 1 ... 'z' = 26

EXAMPLE with the first word "emma"  ->  . e m m a .

    example    input -> target    xs    ys
    -------    ---------------    --    --
    1          .  ->  e            0     5
    2          e  ->  m            5    13
    3          m  ->  m           13    13
    4          m  ->  a           13     1
    5          a  ->  .            1     0

    xs = [ 0,  5, 13, 13,  1]
    ys = [ 5, 13, 13,  1,  0]

When the input is xs[i], we want the network to give a HIGH
probability to ys[i].

Before:  N[ix1, ix2] += 1   (count the pair)
Now:     store the pair, and let the network learn from it.

WHAT COMES NEXT:
    1. one-hot encode xs (index -> vector of 27 zeros with a single 1)
    2. multiply by a 27 x 27 matrix of random weights W
    3. softmax -> 27 probabilities for each input
    4. pick the probability given to each ys[i], take average NLL
    5. use gradient descent to adjust W and lower that loss
=====================================================================
"""

# requires: words, stoi and torch from the earlier cells

# two empty lists: xs for the inputs, ys for the targets
xs, ys = [], []

# loop over only the first word ("emma"), to keep the example small
for w in words[:1]:
  # split the word into characters and add '.' at the start and end
  chs = ['.'] + list(w) + ['.']
  # pair each character with the one after it: (.,e) (e,m) (m,m) ...
  for ch1, ch2 in zip(chs, chs[1:]):
    # index of the current character (the input)
    ix1 = stoi[ch1]
    # index of the next character (the target)
    ix2 = stoi[ch2]
    # show the pair, so we can see each training example
    print(ch1, ch2)
    # save the input index
    xs.append(ix1)
    # save the target index, at the same position as its input
    ys.append(ix2)

# convert the list of inputs to a tensor, which PyTorch can compute with
xs = torch.tensor(xs)
# do the same for the targets
ys = torch.tensor(ys)
# print the inputs: tensor([ 0,  5, 13, 13,  1])
print("xs", xs)
# print the targets: tensor([ 5, 13, 13,  1,  0])
print("ys", ys)


"""
=====================================================================
ONE-HOT ENCODING
=====================================================================

WHAT IS IT?
A way to write a LABEL (category) as a list of zeros with a single 1.
The POSITION of the 1 says which category it is ("one" is "hot").

Small example with only 4 characters:

    character    index    one-hot vector
    ---------    -----    --------------
    .            0        [1, 0, 0, 0]
    a            1        [0, 1, 0, 0]
    b            2        [0, 0, 1, 0]
    c            3        [0, 0, 0, 1]


WHY NOT FEED THE INDEX DIRECTLY?
The index is only a name tag. m = 13 and e = 5 does NOT mean that m
is "bigger" than e. A neuron MULTIPLIES its input by a weight, so
feeding 13 would give a signal 2.6 times as strong as feeding 5.
With one-hot, every character has the same strength and its own
separate weight.


OUR DATA: "emma"  ->  . e m m a .

    inputs:   .   e    m    m   a
    xs    = [ 0,  5,  13,  13,  1 ]

             xs                    xenc  (5 rows x 27 columns)
                            col:   0 1 2 3 4 5 ... 13 ... 26
            [ 0]  .   ---->        1 0 0 0 0 0 ...  0 ...  0
            [ 5]  e   ---->        0 0 0 0 0 1 ...  0 ...  0
            [13]  m   ---->        0 0 0 0 0 0 ...  1 ...  0
            [13]  m   ---->        0 0 0 0 0 0 ...  1 ...  0
            [ 1]  a   ---->        0 1 0 0 0 0 ...  0 ...  0

    shape: (5,)  ---->  (5, 27)
           5 examples, 27 possible characters


WHAT THE plt.imshow PLOT SHOWS (# = yellow = 1,  . = purple = 0)

             0    5       13                      26
             |    |       |                       |
    row 0    # . . . . . . . . . . . . . . . . . . . . . . . . . .
    row 1    . . . . . # . . . . . . . . . . . . . . . . . . . . .
    row 2    . . . . . . . . . . . . . # . . . . . . . . . . . . .
    row 3    . . . . . . . . . . . . . # . . . . . . . . . . . . .
    row 4    . # . . . . . . . . . . . . . . . . . . . . . . . . .

    rows    = input examples
    columns = possible characters
    Rows 2 and 3 are identical because both inputs are 'm'.


WHY IS THIS USEFUL? (next step in the lecture)

    W = torch.randn((27, 27))   # random weights
    out = xenc @ W              # shape (5, 27)

The zeros cancel all other rows of W, and the single 1 keeps one row.
So out[1] (input 'e', index 5) is the same as W[5].
This is like looking up N[5] in the counting model, except that the
numbers in W are LEARNED.


HOW TO THINK ABOUT IT NEXT TIME
    1. Is the number a quantity (age, price) or a label (character,
       colour, class)?  Labels are candidates for one-hot.
    2. How many possible labels? That is num_classes.
    3. Shape gains one dimension: (5,) -> (5, 27)
=====================================================================
"""

# requires: xs and torch from the earlier cells

# turn each index in xs into a vector of length 27 with a single 1;
# num_classes=27 fixes the length (26 letters + '.'),
# .float() converts integers to decimals, so we can multiply by weights
xenc = F.one_hot(xs, num_classes=27).float()
# print the matrix: one row per input character
print("xenc: ", xenc)
# (5, 27): 5 examples, 27 values each
print("xenc.shape: ", xenc.shape)
# torch.float32, thanks to .float()
print("xenc.dtype: ", xenc.dtype)
# draw the matrix as a grid of coloured cells
plt.imshow(xenc)
# display the picture on screen
plt.show()

print("***** Calculating activation (w.x + b) of each neuron by feeding inputs to it along with randomly generated weights. *****")
# Performing w.x part of calculations that happen at each neuron out of w.x + b
W = torch.randn((27, 27)) # Normal Distribution to generate random numbers. Centered around 0 but few numbers spread across to -3 and +3 ....
wx = xenc @ W
print("xenc @ W: ", wx)
print("xenc @ W[3, 13]: ", wx[3, 13])

####################################################################################################
print("***** Calculating Exponents bcoz xenc @ W can give ANY number (negative or positive) & Probabilities must be (1) positive and (2) add up to 1. *****")
"""
=====================================================================
FROM NETWORK OUTPUT TO PROBABILITIES (SOFTMAX)
around 1:23:00 of the lecture
=====================================================================

THE PROBLEM
xenc @ W can give ANY number (negative or positive).
Probabilities must be (1) positive and (2) add up to 1.


THE PIPELINE

    xs          one_hot        @ W          exp          / row sum
    (5,)  ---->  (5, 27) ----> (5, 27) ----> (5, 27) ----> (5, 27)
    indices      xenc          logits        counts        probs
                               any number    positive      sums to 1


WHAT exp(x) = e^x DOES   (e ≈ 2.718)

  exp(x)
    7 |                                                  *
    6 |                                                *
    5 |                                              *
    4 |                                            *
    3 |                                         *
    2 |                                     *
    1 |                              *
    0 |*         *         *
      +---------+---------+---------+---------+---------+--  x
     -3        -2        -1         0         1         2

    x        -3     -2     -1     0     1      2      3
    exp(x)   0.05   0.14   0.37   1     2.72   7.39   20.09

    - negative x gives a number between 0 and 1
    - x = 0 gives 1
    - positive x gives a number bigger than 1, growing fast
    - never negative
    - bigger x always gives bigger exp(x), so ranking is preserved


EXAMPLE WITH 3 CHARACTERS

    char    logit    exp = "count"    count / total = prob
    ----    -----    -------------    --------------------
    a        2.0     7.39             0.84
    b        0.0     1.00             0.11
    c       -1.0     0.37             0.04
                     total 8.76       total 1 (apart from rounding)

    as bars:
    a  ##########################################  0.84
    b  ######                                      0.11
    c  ##                                          0.04


WHY ARE THEY CALLED "LOG-COUNTS"?
exp and log undo each other. In the N matrix, 'ej' has count 55:
    log(55) ≈ 4.01       exp(4.01) ≈ 55
So we interpret the network output as the log of a count.


WHY DO THIS AT ALL?
We get valid probabilities, and every step is smooth, so
backpropagation can work out how to change W. Training then pushes
up the probability of the correct next character.
W is still random here, so these probabilities are only guesses.
=====================================================================
"""

# requires: torch, xenc and W from the earlier cells

# multiply inputs by weights: (5, 27) @ (27, 27) -> (5, 27)
# each row of logits is the row of W for that input character
# these are "log-counts" and can be any number
logits = xenc @ W

# apply e^x to every element: all values become positive
# these play the role of the counts in N (but need not be whole numbers)
counts = logits.exp()

# counts.sum(1, keepdims=True) adds across the columns: shape (5, 1)
# dividing makes each row add up to 1
# (keepdims=True makes sure each row is divided by its OWN total)
probs = counts / counts.sum(1, keepdims=True)

# show the probabilities: one row per input, one column per next character
print(probs)

# check: every row should add up to 1
print(probs.sum(1))

# check: shape is (5, 27)
print(probs.shape)

"""
=====================================================================
NOTES: THE SOFTMAX ACTIVATION FUNCTION
=====================================================================

WHAT IS IT?
A function that turns a list of ANY numbers (logits) into
probabilities, in two steps:  (1) exponentiate  (2) divide by total

    softmax(zᵢ) = exp(zᵢ) / (exp(z₁) + exp(z₂) + ... + exp(zₙ))


WHY DO WE USE IT IN OUR CODE?
Our network computes xenc @ W. The result can be negative or larger
than 1, so it is not a probability. We need, for each input, 27
numbers that are positive and add up to 1:
"how likely is each character to come next?"
We need those probabilities to compute the NLL loss.


EXAMPLE

    logits            exp                    divide by 8.76
    [ 2,  0, -1] ---> [7.39, 1.00, 0.37] ---> [0.84, 0.11, 0.04]

    logits (before)                probabilities (after)
    a   2  |########               a  0.84  |#################
    b   0  |                       b  0.11  |##
    c  -1  ####|                   c  0.04  |#


WHAT TO NOTICE
    - every output is between 0 and 1, and they sum to 1
      (apart from rounding)
    - the biggest input stays the biggest, and gaps get magnified
    - "soft": the others still get a share (a hard max gives 1, 0, 0)

    logits          probabilities         effect
    -------------   ------------------    -------------------------
    [ 0,  0,  0]    [0.33, 0.33, 0.33]    no preference
    [ 2,  0, -1]    [0.84, 0.11, 0.04]    prefers a
    [ 4,  0, -2]    [0.98, 0.02, 0.00]    doubled: more confident
    [12, 10,  9]    [0.84, 0.11, 0.04]    added 10: no change


=====================================================================
>>> WHERE AND HOW WE USED IT <<<
=====================================================================

    xs -> one_hot -> @ W -> [ SOFTMAX ] -> probs -> NLL loss
                                 ^
                                 |
                              we are here

    logits = xenc @ W
    counts = logits.exp()                          # softmax step 1
    probs = counts / counts.sum(1, keepdims=True)  # softmax step 2

COUNTING MODEL (earlier): we divided N by its row totals. That is
only step 2, because counts are already non-negative.

NEURAL NETWORK (now): logits can be negative, so exp comes first.

LOSS: for "emma" (. e m m a .) pick the probability of each correct
next character and average -log of them:
    probs[0, 5], probs[1, 13], probs[2, 13], probs[3, 1], probs[4, 0]


PYTORCH BUILT-INS

    import torch.nn.functional as F

    probs2 = F.softmax(logits, dim=1)
    print(torch.allclose(probs, probs2))   # True

    loss = F.cross_entropy(logits, ys)     # softmax + average NLL

F.cross_entropy takes the LOGITS, so do not apply softmax before it.


WHY "ACTIVATION FUNCTION"?
It transforms a layer's output. Unlike tanh in micrograd, which works
on one number at a time, softmax looks at the WHOLE ROW together,
because it needs the total.
=====================================================================
"""
# This below code creates the Bar Graph showcasing the concepts of softmax activation function. Before and After values.
z = torch.tensor([2.0, 0.0, -1.0])
p = torch.softmax(z, dim=0)

x = torch.arange(3)
plt.bar(x - 0.2, z, width=0.4, label='logits')
plt.bar(x + 0.2, p, width=0.4, label='probabilities')
plt.xticks(x, ['a', 'b', 'c'])
plt.legend()
plt.show()
####################################################################################################

