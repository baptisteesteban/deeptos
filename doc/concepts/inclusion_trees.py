r"""Inclusion trees: the max-tree and the tree of shapes
=====================================================

## Part 1: Inclusion trees

### Purpose and scope

An inclusion tree stores the connected regions of an image as a rooted
hierarchy: a child region is contained in its parent. Attributes (such as the
area) can then be computed once per region and used to keep or remove whole
regions without moving the contours of those that remain. This page explains
two such trees, the **max-tree** and the **tree of shapes**, and runs the same
workflow on both: *tree construction*, *attribute computation* (the area),
*filtering* and *reconstruction*. It does not survey the many construction
algorithms, connectivities or attributes found in the literature.

### Input model

An image is a finite array $f : \Omega \to V$ of gray levels on a grid of
pixels $\Omega$. A neighborhood (here 4-connectivity: left, right, up and
down) tells which pixels are adjacent, and a *connected component* of a set
$X \subseteq \Omega$ is a maximal subset of $X$ whose pixels are linked by
chains of neighbors. For a level $\lambda$, the *upper* and *lower level sets*
are

$$
[f \geq \lambda] = \{p \in \Omega : f(p) \geq \lambda\}, \qquad
[f \leq \lambda] = \{p \in \Omega : f(p) \leq \lambda\}.
$$

As $\lambda$ decreases, upper level sets grow, so their components are nested.
The two trees differ in which regions they order by inclusion:

- the **max-tree** [1] uses the connected components of the upper level sets;
  it describes *bright* structures (a dark structure is just the absence of a
  bright one, and is not a node of its own);
- the **tree of shapes** [2] uses the components of both upper and lower level
  sets, each *filled* by its holes (a hole is a part of the complement that is
  enclosed by the component). Bright and dark objects are then treated alike,
  inside a single tree. The result depends on which part of the image is
  taken as the exterior, and on the connectivities used for the sets and for
  their complements, so the discrete tree is a convention-dependent object.

### Tree and array representation

In a tree, the *root* has no parent (it is the whole image domain), a *leaf*
has no child, and the parent of a region is the smallest region of the tree
that strictly contains it. Several pixels can belong to the same region: a
region is a node, whereas a pixel is only a grid position. Following the
representation of Berger et al., this implementation stores a tree with two
arrays:

- `parent`, shaped like the tree's grid, holds for each position the C-order
  flattened index of its parent; the root is its own parent;
- `R`, a permutation of the flattened indices in which every parent comes
  before its children. Browsing `R` backwards moves from the leaves to the
  root (accumulate children into parents); browsing it forwards moves from the
  root to the leaves (propagate from ancestors to descendants).

A node is represented by one of its pixels, its *canonical element*: a
position that is the root, or whose gray level differs from that of its
parent. All the other positions merely point to the canonical element of their
node. Consequently, only values read at canonical elements describe a node.

An *area* attribute counts the grid positions of a node. It is computed by
initializing every position with 1 and adding each position to its parent, in
reverse `R` order. Values stored at noncanonical positions are intermediate
sums, not areas. The unit is the number of positions of the grid on which the
tree was built: pixels for the max-tree below, but cells of a grid about
twice as large in each direction for the tree of shapes.

## Part 2: The max-tree

### Definition and construction

Let $\Psi = \{\mathrm{CC}([f \geq \lambda]) : \lambda \in V\}$ be the set of
the upper components. Ordered by inclusion, it is the max-tree. The root is
the whole (connected) image; going down, nodes are brighter and smaller. Building it consists in finding, for every level, how the
components of $[f \geq \lambda]$ appear (at a local maximum), grow, and merge
when $\lambda$ decreases. The function `deeptos.hierarchy.max_tree` does it
with a union-find structure: pixels are sorted by gray level and
processed from the brightest to the darkest, each one is attached to the
components of its already processed neighbors, and a final pass makes every
parent canonical. Other constructions exist and produce the same tree.

The max-tree and the filters it supports have been introduced for
*antiextensive connected operators* [1]: such an operator removes components,
and it never creates any new contour. The three processing steps are the
construction of the tree, its filtering, and the restitution of an image.

### Attribute and filtering

Filtering keeps the nodes whose area $a(N)$ satisfies a criterion; here
$a(N) \geq \lambda_a$. In the *direct* rule [1], each node is handled once,
from the root to the leaves:

- a noncanonical position copies the output of its canonical element (it has
  the same node);
- a canonical position keeps its gray level when it passes the criterion
  (equality passes);
- otherwise it takes the *output* of its parent, i.e. the removed component
  is flattened into the closest surviving ancestor.

A root that fails is output as 0. The criterion is applied independently to
every node: with an attribute that is not monotone along the tree, a passing
descendant stays even when an ancestor fails, which is why `direct_filter`
makes no assumption on the attribute. The area is increasing with inclusion, so removing small nodes
is the classical *area opening*.

## Part 3: The tree of shapes

### Definition

Consider a connected component $C$ of an upper or lower level set. Its
boundary is made of closed curves, and exactly one of them encloses $C$; its
interior is the *shape* of $C$ [2]. A shape therefore consists of the
component plus its holes. Shapes are ordered by inclusion, and the parent of a
shape is the smallest shape that contains it. The tree of shapes therefore
contains both bright and dark objects. Its structure is invariant to changes
of contrast that preserve the order of the gray levels, and it contains
enough information to reconstruct the image. These properties are discussed
in [2] for images whose level lines do not meet the border: a border must be
set to a constant value to ensure this, and in the discrete case they hold up
to the connectivity conventions used. We do not claim more here.

### Construction

The Fast Level Lines Transform of [2] grows regions from the outside to the
inside. This library uses another route, in three steps (`deeptos.hierarchy.tos`):

1. `deeptos.topo.immersion` embeds the $h \times w$ `uint8` image in a grid of
   $(2h-1) \times (2w-1)$ cells. The original pixels are the cells
   `[::2, ::2]`; the other cells lie between two or four pixels and carry the
   interval $[m(p), M(p)]$ of the values of their neighbors, so that the level
   lines pass between pixels.
2. `deeptos.dt.lldt` propagates a level from the top-left cell, projecting the
   level onto the interval of each new cell. It outputs the *level map* $F$,
   the gray level assigned to each cell, and a *distance map* $D$, the
   accumulated level variation (see the LLDT page). These two maps are not
   the same quantity: $F$ is an image, $D$ only serves to order the cells. A
   cell is assigned when it is first discovered, so $D$ is not claimed to be a
   minimal path cost.
3. The max-tree of $D$ (4-connectivity) is the tree of shapes. A node of this
   tree has a single level in $F$, and the pair $(F, \text{tree})$ is
   everything needed.

No border is added, and the reference cell is the top-left one; the choice of
the reference decides which part of the image is the exterior.

### Same attribute, same filter

Since the tree is stored with the same `parent` and `R` arrays, the functions
of Part 2 apply unchanged:
`area = compute_area(parent, R)` and
`direct_filter(F, parent, R, area, threshold)`. Two points must be kept in
mind.

- The areas are counted in cells of the immersed grid, i.e. about four per
  original pixel: a threshold of 400 cells correspond to roughly 100 pixels.
- The tree has been built from $D$, but the reconstruction is made from the
  gray levels $F$. This is consistent only if a position is canonical for $D$
  exactly when its level $F$ differs from that of its parent. The script
  checks that on the example below, for both the tiny image and the camera
  image. This is a check of these inputs, not a general proof.

The output is an image of the immersed grid. A removed shape takes the level
of its parent: a bright shape is lowered, a dark one is raised, so the
operator is not antiextensive, unlike the max-tree one. The original image
grid is retrieved with `[::2, ::2]`.

### Filtering the camera image

Figure 1 runs the two filters on `skimage.data.camera()`: the input, the
max-tree result for an area of at least 2000 pixels, and the tree-of-shapes
result for at least 8000 cells (about 2000 pixels), sampled on the original
grid. In the max-tree result only bright components are removed, whereas the
tree of shapes flattens both bright and dark small objects.

### Implementation notes and limits

- The images are shown with the same gray limits, 0 to 255.
- `max_tree` accepts 4- or 8-connectivity; this page uses 4. `tos` takes a
  `uint8` image and uses a fixed reference at the top-left cell.
- `direct_filter` outputs a *new* image; it never changes the tree. A failing
  root is output as 0, which is why the root passes in all the examples.
- The construction is written in Python: expect a few seconds for the camera
  image (the tree of shapes is built on a $1023 \times 1023$ grid).

### Further reading

1. P. Salembier, A. Oliveras and L. Garrido, "Antiextensive connected
   operators for image and sequence processing", *IEEE Transactions on Image
   Processing*, 7(4), 555-570, 1998.
   [doi:10.1109/83.663500](https://doi.org/10.1109/83.663500)
2. P. Monasse and F. Guichard, "Fast computation of a contrast-invariant image
   representation", *IEEE Transactions on Image Processing*, 9(5), 860-872,
   2000. [doi:10.1109/83.841532](https://doi.org/10.1109/83.841532)
"""

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from deeptos.hierarchy import direct_filter, max_tree, tos
from deeptos.hierarchy.attributes import compute_area
from deeptos.utils import add_median_border

# Example image
camera = data.camera()

# Building and filtering the max-tree
mt_parent, mt_R = max_tree(camera, 4)
mt_area = compute_area(mt_parent, mt_R)
mt_filtered = direct_filter(camera, mt_parent, mt_R, mt_area, 1000)

# Building and filtering the ToS
bordered = add_median_border(camera)
F, parent, R = tos(bordered)
# Only the 2-faces (original pixels) count in the area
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
