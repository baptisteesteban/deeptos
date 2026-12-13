r"""Level Lines Distance Transform (LLDT)
=====================================

## What the transform measures

The level lines distance transform (LLDT) is a gray-level-aware distance
transform. A spatial distance measures displacement in pixels; LLDT measures
the accumulated change in gray level as a level propagates through an image.
It is useful when the question is not merely "how far apart are these
locations?" but "how much tonal change separates this location from a
reference?"

A grayscale image can be viewed through its level sets. For a threshold
$\lambda$, the boundary of the superlevel set

$$
\{p \in \Omega : f(p) \geq \lambda\}
$$

is a contour of the image at that level. Varying $\lambda$ describes the
image through a family of contours. LLDT builds on this level-based view by
propagating admissible gray levels over a finer grid and accumulating the
changes required along the propagation.

## Interval-valued image model

Let $f : \Omega \to \{0,\ldots,255\}$ be a grayscale image. Its immersion
creates a finer grid $K$ with locations corresponding to original pixels,
positions between adjacent pixels, and positions between four pixels. Each
location $p \in K$ has an allowed interval

$$
I(p) = [m(p), M(p)].
$$

At an original pixel, the interval is a singleton:
$m(p) = M(p) = f(p)$. Between two neighboring pixels, it spans their minimum
and maximum values. At a location between four pixels, it spans the minimum
and maximum of those four values. Thus, $I(p)$ is the set of gray levels
locally compatible with location $p$.

The interval model is what makes propagation level-aware. A level can pass
through a location unchanged when it belongs to that location's interval.
When it falls outside the interval, it must move to the closest permitted
value. The amount of this adjustment becomes the local distance cost.

## Level selection by projection

Propagation begins at a reference location $p_0$ whose interval is a
singleton, $I(p_0) = \{c_0\}$. This fixes the initial level:
$F(p_0) = c_0$. In the visualization below, a median-valued border supplies
such a fixed boundary; this is a choice of reference condition, not part of
the projection rule.

Suppose a location $p$ has level $F(p)$ and an adjacent location $q$ is
reached next. The level assigned to $q$ is the projection of $F(p)$ onto
$I(q)$:

$$
\begin{aligned}
F(q)
  &= \Pi_{I(q)}(F(p)) \\
  &= \min\bigl(\max(F(p), m(q)), M(q)\bigr).
\end{aligned}
$$

The projection has three cases:

- If $m(q) \leq F(p) \leq M(q)$, then $F(q) = F(p)$. The interval accepts
  the incoming level, so it passes through unchanged.
- If $F(p) < m(q)$, then $F(q) = m(q)$. The incoming level is below the
  interval, so the lower endpoint is the closest permitted value.
- If $F(p) > M(q)$, then $F(q) = M(q)$. The incoming level is above the
  interval, so the upper endpoint is the closest permitted value.

In all cases, $F(q) \in I(q)$. The level map $F$ is therefore a valid
gray-level selection over the immersed grid. It is distinct from the
distance map: $F$ records which level is carried at each location, while
$D$ records the cost of the changes.

## Distance as accumulated level variation

The local cost of moving from $p$ to $q$ is the absolute change in the
assigned level:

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

The accumulated distance starts at $D(p_0)=0$ and adds the local cost at
each transition:

$$
D(q) = D(p) + \delta(p,q).
$$

Along the propagation path $p_0,p_1,\ldots,p_n$, this is the total variation
of its level sequence:

$$
D(p_n) = \sum_{i=1}^{n} |F(p_i)-F(p_{i-1})|.
$$

For example, carrying level $90$ into interval $[60,80]$ selects $80$ and
adds $10$. Carrying it into $[85,100]$ keeps $90$ and adds $0$. Therefore,
$D$ does not count grid steps: many transitions can add no distance when
their intervals contain the current level, while one transition to a distant
interval can add a large amount. Its units are accumulated gray-level units,
not pixels.

## Interpretation and uses

The maps $(F,D)$ separate the level selection from its accumulated cost.
$F$ shows which level is assigned at each location. $D$ shows how much
gray-level variation was needed to reach it from the reference. In the
visualization, $F$ is displayed in grayscale and $D$ uses color to emphasize
locations reached after larger level changes.

This makes LLDT useful when image intensity should affect the notion of
distance. It can compare locations by accumulated contrast from a reference,
show regions where a level remains compatible with the intervals, and
emphasize transitions that require substantial gray-level change. Unlike
Euclidean distance, it is not a physical distance in the image plane.

The implementation uses a heap to process locations in accumulated-distance
order. It assigns a location on first discovery and skips later visits.
Consequently, $D$ is the accumulated level variation along the path that
first assigned each location; it should not be interpreted as the minimum
over every possible path.

The panels below connect the theory to an image: the original camera image
provides context, $F$ displays the selected levels, and $D$ visualizes
accumulated level variation on the immersed grid.
"""

import matplotlib.pyplot as plt
from skimage import data

from deeptos.dt import lldt
from deeptos.topo import immersion
from deeptos.utils import add_median_border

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
