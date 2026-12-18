r"""Level Lines Distance Transform (LLDT)
======================================

## Purpose and scope

An ordinary distance transform measures spatial displacement: how many pixel
steps separate two locations. The **level lines distance transform (LLDT)** is
a gray-level-aware distance transform. It measures how much the gray level of
an image changes as a level propagates from a reference location to another
location. Two pixels can be close on the grid yet separated by a strong
contrast edge; LLDT charges a large accumulated change for crossing that edge.
Conversely, a whole flat plateau can be crossed at zero cost because the gray
level stays compatible with every cell along the way.

This makes LLDT useful when the question is not merely "how far apart are
these locations?" but "how much tonal change separates this location from a
reference?" A grayscale image can be viewed through its level sets. For a
threshold $\lambda$, the boundary of the upper level set

$$
\{p \in \Omega : f(p) \geq \lambda\}
$$

is a contour, or **level line**, of the image at that level. Varying $\lambda$
describes the image through a family of such contours. LLDT builds on this
level-based view by propagating admissible gray levels over a finer grid and
accumulating the level changes required along the propagation.

The transform is used to construct the tree of shapes: its distance map orders
cells from the exterior inward, and the max-tree of that order map is the tree
of shapes (see the inclusion trees concept page). The interval immersion and
the reduction to a max-tree of an ordering map follow the route of [2, 3]. This
page explains what LLDT measures, the interval-valued model on which the
implementation works, the projection rule that selects levels, how the two
output maps are computed and interpreted, and gives a small worked example. It
does not describe the full tree-of-shapes construction or the
high-dynamic-range queue optimisations of the literature [1].

## Input model: levels, intervals and an immersed grid

Let $f : \Omega \to \{0,\ldots,255\}$ be a grayscale `uint8` image. Its
**immersion** creates a finer grid $K$ with locations corresponding to original
pixels, positions between adjacent pixels, and positions between four pixels.
Each location $p \in K$ has an allowed interval

$$
I(p) = [m(p), M(p)],
$$

where $m(p)$ and $M(p)$ are the lower and upper endpoints.

At an original pixel, the interval is a singleton:
$m(p) = M(p) = f(p)$. Between two neighboring pixels, the interval spans their
minimum and maximum values. At a location between four pixels, the interval
spans the minimum and maximum of those four values. Thus, $I(p)$ is the set of
gray levels locally compatible with location $p$. An interval is a way of
saying that the exact gray level between two pixel samples is not known: for
example, between a pixel of value 20 and a pixel of value 40, any level in
$[20, 40]$ could pass through the gap.

For an $h \times w$ image, the immersed grid has shape
$(2h-1) \times (2w-1)$. Original pixels occupy the even-row, even-column cells
`[::2, ::2]`; the other cells carry the edge and corner intervals. The interval
model is what makes propagation level-aware. A level can pass through a
location unchanged when it belongs to that location's interval. When it falls
outside the interval, it must move to the closest permitted value. The amount
of this adjustment becomes the local distance cost.

## Core rule: projecting a level onto an interval

Propagation begins at a reference location $p_0$ whose interval is a singleton,
$I(p_0) = \{c_0\}$. This fixes the initial level:
$F(p_0) = c_0$ and $D(p_0) = 0$. In the implementation, `p_oo` must be a
perimeter cell with $m(p_{oo}) = M(p_{oo})$. With a constant border around the
image, every border cell has the border value as a singleton interval, so
starting at one border cell reaches the whole border at zero cost. In the
visualization below, a median-valued border supplies such a fixed boundary;
this is a choice of reference condition, not part of the projection rule.

Suppose a location $p$ has level $F(p)$ and an adjacent location $q$ is reached
next. The level assigned to $q$ is the projection of $F(p)$ onto $I(q)$:

$$
\begin{aligned}
F(q)
  &= \Pi_{I(q)}(F(p)) \\
  &= \min\bigl(\max(F(p), m(q)), M(q)\bigr).
\end{aligned}
$$

Projection simply means choosing the value in $I(q)$ closest to the incoming
level. It has three cases:

- If $m(q) \leq F(p) \leq M(q)$, then $F(q) = F(p)$. The interval accepts the
  incoming level, so it passes through unchanged.
- If $F(p) < m(q)$, then $F(q) = m(q)$. The incoming level is below the
  interval, so the lower endpoint is the closest permitted value; the level is
  raised to $m(q)$.
- If $F(p) > M(q)$, then $F(q) = M(q)$. The incoming level is above the
  interval, so the upper endpoint is the closest permitted value; the level is
  lowered to $M(q)$.

In all cases, $F(q) \in I(q)$. The level map $F$ is therefore a valid gray-level
selection over the immersed grid. It is distinct from the distance map: $F$
records which level is carried at each location, while $D$ records the cost of
the changes. For example, carrying level $90$ into interval $[60,80]$ selects
$80$, while carrying it into $[85,100]$ keeps $90$, and carrying it into
$[95,120]$ selects $95$.

## Distance as accumulated level variation

The local cost of moving from $p$ to $q$ is the absolute change in the assigned
level:

$$
\begin{aligned}
\delta(p,q)
  &= |F(p) - F(q)| \\
  &= \operatorname{dist}(F(p), I(q)).
\end{aligned}
$$

For an interval $I(q) = [m(q), M(q)]$, the distance from a value $x$ to the
interval is

$$
\operatorname{dist}(x, [m(q), M(q)])
  = \max\bigl(m(q)-x,\; 0,\; x-M(q)\bigr).
$$

The accumulated distance starts at $D(p_0) = 0$ and adds the local cost at each
transition:

$$
D(q) = D(p) + \delta(p,q).
$$

Along the propagation path $p_0, p_1, \ldots, p_n$, this is the total variation
of its level sequence:

$$
D(p_n) = \sum_{i=1}^{n} |F(p_i) - F(p_{i-1})|.
$$

For example, carrying level $90$ into interval $[60,80]$ selects $80$ and adds
$10$. Carrying it into $[85,100]$ keeps $90$ and adds $0$. Therefore, $D$ does
not count grid steps: many transitions can add no distance when their intervals
contain the current level, while one transition to a distant interval can add
a large amount. Its units are accumulated gray-level units, not pixels.

## Algorithm flow

`lldt(m, M, p_oo)` runs a propagation similar to Dijkstra's algorithm, driven
by a priority queue (a heap in this implementation):

1. Validate the endpoint arrays and the reference cell, then create the level
   map $F$ and the distance map $D$. Initialize $F(p_0) = m(p_0)$ and
   $D(p_0) = 0$; all other locations are initially unreached with infinite
   distance.
2. Push the reference location into the heap with distance $0$. Repeatedly pop
   the location $p$ with the smallest accumulated distance.
3. For each 4-neighbor $q$ of $p$ that has not yet been assigned, project
   $F(p)$ onto $I(q)$ to obtain $F(q)$, compute the local cost
   $\delta(p,q) = |F(p) - F(q)|$, set $D(q) = D(p) + \delta(p,q)$, mark $q$ as
   assigned, and push $q$ into the heap.
4. Stop when the heap is empty and every location has been assigned. Return
   $F$ and $D$.

The heap processes locations in nondecreasing accumulated distance, so the
wavefront expands cheaply through intervals that accept the current level and
pays when it must jump to a different level. Equal-distance ties are broken
deterministically by row and column.

A location is assigned the first time it is discovered from an assigned
neighbor, and the implementation never relaxes it afterwards. Consequently, $D$
is the accumulated level variation along the path that first assigned each
location. The mathematical distance transform of [1] is defined as a minimum
over all paths and level selections; on the valid immersion inputs used in this
project the first-discovery wavefront agrees with that minimum on the examples,
but the implementation should not be read as a shortest-path solver for
arbitrary interval arrays.

## Output interpretation: $F$ is not $D$

The maps $(F, D)$ separate the level selection from its accumulated cost.

- $F$ is the **level-line map**. It has dtype `uint8` and the shape of the
  immersed grid. At each location it stores the selected gray level, which
  always satisfies $F(p) \in I(p)$. At original-pixel locations `[::2, ::2]`,
  the interval is a singleton, so $F$ reproduces the original gray values; at
  intermediate locations it carries a compatible intermediate level. It is an
  image of selected levels, not a distance map or a label map.
- $D$ is the **distance map**. It has dtype `uint32` and the same shape as $F$.
  It stores the accumulated gray-level variation needed to reach each location
  from the reference. It is $0$ at the reference, stays small across flat or
  compatible regions, and increases when a strong contrast boundary is
  crossed. Its unit is gray levels, not pixels.

In the visualization, $F$ is displayed in grayscale and $D$ uses color to
emphasize locations reached after larger level changes. For the tree-of-shapes
construction, $F$ supplies the gray levels of the shapes while $D$ only orders
the cells so that the max-tree of $D$ recovers their nesting.

## Interpretation and uses

LLDT is useful when image intensity should affect the notion of distance. It
can compare locations by accumulated contrast from a reference, show regions
where a level remains compatible with the intervals, and emphasize transitions
that require substantial gray-level change. Unlike Euclidean distance, it is
not a physical distance in the image plane: a short path across a strong edge
may have a large $D$, while a long path inside a flat region may have $D = 0$.
It is also not a minimum path cost computed by explicit relaxation; as noted
above, the implementation assigns each location on first discovery.

## Implementation notes and limits

- `lldt` requires two-dimensional, non-empty, unmasked NumPy arrays `m` and `M`
  with dtype `uint8` and the same shape, with $m \leq M$ everywhere. `p_oo` must
  be a `(row, column)` integer tuple on the perimeter whose interval is a
  singleton. Invalid inputs raise `TypeError` or `ValueError`; a finite
  distance reaching the reserved `uint32` sentinel raises `OverflowError`.
- The implementation uses Python's `heapq` with absolute accumulated distances
  and 4-connected neighbors. It returns $F$ as `uint8` and $D$ as `uint32`, both
  with the input shape. The present pipeline is restricted to `uint8` images;
  the 2025 article targets high-dynamic-range images with a relative-distance
  circular bucket queue and a hybrid priority queue [1]. This implementation
  is therefore a simplified 8-bit reference version.
- The propagation starts from one reference cell, not from a whole border. With
  a constant border added by `add_median_border`, all border cells carry the
  same singleton interval and are reached at zero cost, so starting at one
  border cell gives the same level on the whole border.
- The heap and adjacency scan use $O(N)$ memory and $O(N \log N)$ time for $N$
  immersed cells (about four cells per original pixel). No dense distance or
  relaxation pass is performed.

## Further reading

1. E. Carlinet and B. Esteban, "The tree of shapes as a distance transform:
   building the ToS on high-dynamic range images", *International Conference on
   Discrete Geometry and Mathematical Morphology (DGMM)*, 2025.
   [hal:hal-05336328](https://hal.science/hal-05336328)
2. T. Géraud, E. Carlinet, S. Crozet and L. Najman, "A quasi-linear algorithm
   to compute the tree of shapes of nD images", *International Symposium on
   Mathematical Morphology (ISMM)*, LNCS 7883, 98-110, 2013.
3. E. Carlinet, S. Crozet and T. Géraud, "The tree of shapes turned into a
   max-tree: a simple and efficient linear algorithm", *IEEE International
   Conference on Image Processing (ICIP)*, 1488-1492, 2018.
"""

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from deeptos.dt import lldt
from deeptos.topo import immersion
from deeptos.utils import add_median_border

# Worked example: a tiny one-row image
tiny = np.array([[5, 1, 3]], dtype=np.uint8)
tiny_m, tiny_M = immersion(tiny)
tiny_F, tiny_D = lldt(tiny_m, tiny_M, (0, 0))
assert tiny_m.tolist() == [[5, 1, 1, 1, 3]]
assert tiny_M.tolist() == [[5, 5, 1, 3, 3]]
assert tiny_F.tolist() == [[5, 5, 1, 1, 3]]
assert tiny_D.tolist() == [[0, 0, 4, 4, 6]]

# Camera example on a bordered, immersed image
image = data.camera()
bordered = add_median_border(image)
m, M = immersion(bordered)
F, D = lldt(m, M, p_oo=(0, 0))

_, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Camera")
axes[1].imshow(F, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Level-line map F")
axes[2].imshow(D, cmap="inferno")
axes[2].set_title("Distance map D")
for axis in axes:
    axis.axis("off")

plt.show()
