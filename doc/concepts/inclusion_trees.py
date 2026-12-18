r"""Inclusion trees: the max-tree and the tree of shapes
=======================================================

## Purpose and scope

A digital grayscale image is a rectangular grid of pixels, and each pixel
carries a number called its intensity, gray level or value. Many image
processing tasks consist in simplifying such an image while keeping the
boundaries of the objects it contains: for example, removing small noise or
flattening fine details without blurring the contours of large structures.
Inclusion trees make this possible by organising connected regions of the image
according to containment.

An **inclusion tree** is a rooted tree whose nodes are connected regions of the
image. The root is the largest region, usually the whole image; each child node
is a region contained in its parent. Two regions of the tree are either disjoint
or one is contained in the other, so the tree describes a hierarchy rather than
an arbitrary overlapping collection. Once the tree is built, an **attribute**
such as an area can be computed once per node, and a rule can keep or remove
whole nodes. Reconstructing the image from the surviving nodes changes the
values of removed regions but leaves the contours of surviving regions where
they were.

This page explains what an inclusion tree represents, introduces the two common
trees used in practice---the **max-tree** and the **tree of shapes**---and
presents the operations they share: attribute computation, filtering and image
reconstruction. It does not survey the many construction algorithms,
connectivities or attributes found in the literature.

## Input model: pixels, connected regions and level sets

An image is a finite array $f : \Omega \to V$, where $\Omega$ is a rectangular
grid of pixels and $V$ is the set of possible gray levels. The values may be
integers (for example $0$ to $255$) or real numbers; the definitions below only
use comparisons between values.

Two pixels are **neighbors** when they share an edge (up, down, left or right):
this is called *4-connectivity*. *8-connectivity* also treats pixels that touch
at a corner as neighbors. A **connected component** of a set of pixels $X$ is a
maximal group of pixels in which any two pixels can be joined by a chain of
neighboring pixels that all belong to $X$. A single isolated pixel is a
connected component of size one.

For a threshold or **level** $\lambda$, the *upper* and *lower level sets* are

$$
[f \geq \lambda] = \{p \in \Omega : f(p) \geq \lambda\}, \qquad
[f \leq \lambda] = \{p \in \Omega : f(p) \leq \lambda\}.
$$

In words, $[f \geq \lambda]$ is the binary mask of pixels at least as bright as
$\lambda$, and $[f \leq \lambda]$ is the mask of pixels at least as dark as
$\lambda$. As $\lambda$ decreases, the upper level set $[f \geq \lambda]$ grows:
bright peaks appear first at high thresholds, then they widen and eventually
merge when the threshold reaches the valley between them. Connected components
of these growing sets can therefore grow or merge, but never split. The lower
level sets behave in the opposite direction: as $\lambda$ increases they grow
and their components merge. This nesting of components is what produces a tree.

## The two trees

The two inclusion trees differ in which connected components they keep as
nodes:

- The **max-tree** [1] orders the connected components of the upper level sets
  by inclusion. Its root is the whole image at the lowest level; going down the
  tree, nodes are brighter and smaller. Bright structures are nodes; a dark
  region is only a hole or the absence of a bright component, not a node of its
  own. For example, a bright disk gives a node, while a dark spot inside that
  disk belongs to the background gap between brighter components rather than
  forming a separate node of the max-tree.
- The **tree of shapes** [2] uses connected components of both upper and lower
  level sets. A connected component may enclose holes where the level set is
  absent; *filling* the component means adding all its enclosed holes so that
  the result is a solid region. This filled region is called a **shape**. For
  example, the shape of a bright ring is the whole disk inside the ring, dark
  hole included. Shapes are ordered by inclusion, so bright and dark objects
  belong to one and the same tree. The parent of a shape is the smallest shape
  that strictly contains it.

Using both bright and dark components makes the tree of shapes treat the two
polarities symmetrically (it is *self-dual*) and depend on the ordering of gray
levels rather than on their absolute values (it is *contrast-invariant*) [2].
On a discrete grid the construction also depends on which part of the image is
declared to be the exterior and on the connectivity conventions used for a set
and its complement; fixing a constant exterior, for instance with a
median-valued border, and using consistent discrete conventions are therefore
part of the definition of a discrete tree of shapes.

## Shared tree representation

Both trees are stored by the same pair of arrays:

- `parent` has the shape of the grid. It gives, for each grid position, the
  C-order flattened index of the position it points to. The root points to
  itself.
- `R` is a permutation of the flattened grid indices in which every parent
  comes before its children. Reading `R` backwards accumulates information from
  leaves to root; reading it forwards propagates information from root to
  leaves.

Positions are numbered in C order: the first row from left to right, then the
second row, and so on. For a grid of width $w$, the position at row $r$ and
column $c$ has flattened index $r w + c$. This explains why only two arrays are
needed to encode a tree whose nodes are regions covering the image grid.

Several grid positions can belong to the same node. A node is represented by
one of them, its **canonical element**: the root, or a position whose gray level
differs from that of its parent. A canonical position points to the canonical
element of its parent node; a noncanonical position points to the canonical
element of its own node. Canonization merges a flat plateau of adjacent pixels
with the same gray level into a single node instead of creating a chain of
zero-contrast nodes. Only values read at canonical positions describe a node.

An attribute such as area is computed bottom-up: initialize every grid
position with its weight (1 by default) and add each position to its parent in
reverse `R` order. The result is an area only at canonical positions; a
noncanonical position has no children in a canonical tree and keeps only its
own weight. Areas are expressed in units of the grid on which the tree was
built, or in units of the supplied weights (see the implementation notes
below).

## Computing an attribute: the area example

An *attribute* assigns a number to each node. The area of a node is the number
of grid positions belonging to its region, including the positions of nested
child regions: the connected component represented by a node contains all of
its descendants. Because a parent contains every child, the area of a parent is
at least the area of each child; area is *monotone* along the tree.

To compute areas, every position starts with its own contribution (weight 1 by
default). Visiting the positions in reverse `R` order processes children before
their parents, so when a position is visited its accumulated value already
contains all contributions below it. Adding that value to `area[parent[p]]`
therefore collects the whole subtree into the parent. The values are meaningful
at canonical positions; in the worked example below the root has area 3 and
each of its two leaf nodes has area 1.

Custom weights replace the default weight 1. This is useful when some grid
positions should not count, for example when the tree of shapes lives on an
immersed grid and only original pixels should contribute to areas.

## Building the max-tree

The function `deeptos.hierarchy.max_tree` builds the max-tree of an image with
a union-find algorithm [3]. The idea is to sweep the image from bright to dark
levels: at a given level, pixels that have just become active are attached to
the components of their already active neighbors, and when separate components
meet, they are merged under a single parent component. A union-find (also called
disjoint-set) structure tracks the current component of each pixel and makes
these merges fast. Sorting the pixels by gray level provides the order in which
the sweep visits them; a final pass makes the parent of every pixel canonical,
so that every node has a single canonical representative [3, 5]. The function
returns `(parent, R)`.

The resulting tree can be read directly: its root is the whole image at the
lowest gray level, and a node's level is the gray level of its canonical
position. Brighter structures are found deeper in the tree.

## Building the tree of shapes

For the tree of shapes, this library uses the level-lines distance transform
route [4, 6] instead of the original Fast Level Lines Transform [2]. Like the
order-map approach of [7], this route reduces the construction to a max-tree of
a suitable ordering map. The construction has four steps.

1. **Fix the exterior (optional border).** `deeptos.utils.add_median_border`
   optionally adds a one-pixel border whose constant value is the median of the
   unique perimeter pixels (the upper central value is used when the count is
   even). It fixes which part of the image is the exterior and makes the root
   level depend on the image border. The `tos` function itself does not add a
   border: it starts propagation at the top-left cell of its input. The example
   below adds the border explicitly before calling `tos`.
2. **Immerse the image.** `deeptos.topo.immersion` embeds an $h \times w$
   `uint8` image in a grid of $(2h-1) \times (2w-1)$ cells. The original pixels
   are at the even-row, even-column positions `[::2, ::2]` and carry singleton
   intervals $[f(p), f(p)]$. The cells between two neighboring pixels carry the
   minimum and maximum of their two values; the cells between four pixels carry
   the minimum and maximum of those four values. Each cell therefore carries an
   interval of gray levels that can pass through it, allowing contours to pass
   between pixels instead of being forced onto pixel centers.
3. **Propagate levels with LLDT.** `deeptos.dt.lldt` propagates a gray level
   from the top-left cell through these intervals. At each cell it projects the
   incoming level onto the cell's interval, keeping it if it is already allowed
   and otherwise moving it to the nearest endpoint. It returns the **level map**
   $F$, the gray level assigned to each cell, and the **distance map** $D$, the
   accumulated level variation (see the LLDT concept page). $F$ is an image;
   $D$ only serves to order the cells.
4. **Build the max-tree of the distance map.** `deeptos.hierarchy.max_tree`
   applied to $D$ with 4-connectivity gives the tree of shapes as
   `(parent, R)`. The distance map encodes the nesting order of the shapes from
   the exterior inward, so its max-tree is the tree of shapes. The gray level
   of each node is read from $F$ at its canonical position. The returned tree
   and the level map live on the immersed grid, not on the original image grid.

## Filtering and reconstruction

Filtering selects nodes according to an attribute and rebuilds an image from
the selected nodes. Given an attribute array and a threshold,
`deeptos.hierarchy.direct_filter` applies the **direct** rule from the root to
the leaves, following `R` forwards [1, 5]:

- The root is kept when its attribute is at least the threshold (equality
  passes); it outputs its own gray level. A failing root is output as 0.
- For every subsequent position in `R`, its parent has already been processed.
  If the position is noncanonical, it copies the output of its node. If it is a
  canonical node, it keeps its own gray level when its attribute passes the
  threshold, and otherwise it is removed and copies the output of its parent.
- A removed node is thus flattened into the closest surviving ancestor; a
  surviving node keeps its original gray level.

The rule is applied independently to every node, so the attribute need not be
monotone along the tree. A passing descendant is retained even when an ancestor
fails. For area, which is monotone under inclusion, removing nodes smaller than
the threshold is the classical *area opening* [1]. The same functions work for
both trees because they share the `(parent, R)` representation.

The two trees behave differently under filtering:

- Filtering the max-tree only removes bright components, so a removed node is
  replaced by the lower (or equal) level of its parent. The output is everywhere
  less than or equal to the input: the operator is **antiextensive**.
- The tree of shapes contains bright and dark objects. Removing a bright shape
  lowers it to its parent's level, while removing a dark shape raises it; the
  tree-of-shapes filter is therefore not antiextensive. Its reconstruction uses
  the level map $F$, not the distance map $D$, because $F$ carries the gray
  levels and $D$ only carries the ordering of the cells.

## Implementation notes and limits

- `max_tree` accepts 4- or 8-connectivity and finite integer or floating-point
  images; this page uses 4-connectivity. It requires a non-empty, unmasked,
  two-dimensional NumPy array and returns `parent` and `R` with `numpy.intp`
  indices. The traversal `R` is sorted by increasing gray level with stable
  C-order ties, so every parent appears before its children. The canonical
  representative of an equal-level component is its smallest C-order index
  [4, 5].
- The tree-of-shapes pipeline (`add_median_border`, `immersion`, `lldt`, `tos`)
  is restricted to `uint8`. The `tos` function does not add a border and starts
  propagation at the top-left cell of its input. It returns `(F, parent, R)` on
  the immersed grid, not on the original image grid. With an $h \times w$ image
  plus a one-pixel border, the bordered image is $(h+2) \times (w+2)$ and the
  immersed grid has shape $(2h+3) \times (2w+3)$. Original pixels are retrieved
  with `[2:-2:2, 2:-2:2]`. The library does not provide an un-immersion step:
  filters are applied on the immersed grid and the original grid is sampled
  manually. The distance map is `uint32` and a finite distance reaching the
  reserved `uint32` sentinel raises `OverflowError`.
- Area units follow the grid used to build the tree unless `weights` are given:
  pixels for the max-tree, immersed cells (about four per pixel) for the tree
  of shapes. In the example below, a Boolean weight mask enables only the
  2-faces (`[::2, ::2]`), so areas are counted in pixels of the bordered grid.
- `direct_filter` returns a new image and never modifies the tree or the input
  image. A failing root is reconstructed as 0, so for negative-valued images 0
  is not necessarily a lower intensity than the original root. The
  tree-of-shapes example uses `F` for reconstruction and a mask for the
  2-face pixels, while the max-tree example counts ordinary pixels.
- Figure 1 filters `skimage.data.camera()`: the max-tree with an area threshold
  of 1000 pixels and the tree of shapes with an area threshold of 1000 counted
  (2-face) pixels, sampled on the original grid. The max-tree removes small
  bright components, whereas the tree of shapes flattens both bright and dark
  small objects.

## Further reading

1. P. Salembier, A. Oliveras and L. Garrido, "Antiextensive connected
   operators for image and sequence processing", *IEEE Transactions on Image
   Processing*, 7(4), 555-570, 1998.
   [doi:10.1109/83.663500](https://doi.org/10.1109/83.663500)
2. P. Monasse and F. Guichard, "Fast computation of a contrast-invariant image
   representation", *IEEE Transactions on Image Processing*, 9(5), 860-872,
   2000. [doi:10.1109/83.841532](https://doi.org/10.1109/83.841532)
3. C. Berger, T. Géraud, R. Levillain, N. Widynski, A. Baillard and E. Bertin,
   "Effective component tree computation with application to pattern
   recognition in astronomical imaging", *IEEE International Conference on
   Image Processing (ICIP)*, 2007.
   [doi:10.1109/ICIP.2007.4379949](https://doi.org/10.1109/ICIP.2007.4379949)
4. T. Géraud, E. Carlinet, S. Crozet and L. Najman, "A quasi-linear algorithm
   to compute the tree of shapes of nD images", *International Symposium on
   Mathematical Morphology (ISMM)*, LNCS 7883, 98-110, 2013.
5. E. Carlinet and T. Géraud, "A comparative review of component tree
   computation algorithms", *IEEE Transactions on Image Processing*, 23(9),
   3885-3895, 2014.
6. E. Carlinet and B. Esteban, "The tree of shapes as a distance transform:
   building the ToS on high-dynamic range images", *International Conference on
   Discrete Geometry and Mathematical Morphology (DGMM)*, 2025.
   [hal:hal-05336328](https://hal.science/hal-05336328)
7. E. Carlinet, S. Crozet and T. Géraud, "The tree of shapes turned into a
   max-tree: a simple and efficient linear algorithm", *IEEE International
   Conference on Image Processing (ICIP)*, 1488-1492, 2018.
"""

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from deeptos.hierarchy import direct_filter, max_tree, tos
from deeptos.hierarchy.attributes import compute_area
from deeptos.utils import add_median_border

# Filtering the camera image with both trees
camera = data.camera()

mt_parent, mt_R = max_tree(camera, 4)
mt_area = compute_area(mt_parent, mt_R)
mt_filtered = direct_filter(camera, mt_parent, mt_R, mt_area, 1000)

bordered = add_median_border(camera)
F, parent, R = tos(bordered)
# Count only the 2-faces: pixels of the bordered grid, not immersed cells
k2 = np.zeros(parent.shape, dtype=bool)
k2[::2, ::2] = True
area = compute_area(parent, R, k2)
tos_filtered = direct_filter(F, parent, R, area, 1000)[2:-2:2, 2:-2:2]

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
for axis, image, title in zip(
    axes,
    (camera, mt_filtered, tos_filtered),
    ("Camera", "Max-tree", "Tree of shapes"),
    strict=True,
):
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title)
    axis.axis("off")
fig.suptitle("Area filtering of the camera image")
plt.show()
