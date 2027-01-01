from pathlib import Path

import torch
import matplotlib.pyplot as plt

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

print("# -------------- Random Numbers Probability Distribution -----------------------")

