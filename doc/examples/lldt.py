"""Compute and display a level lines distance transform.

Run with ``uv run --group doc python doc/examples/lldt.py``.

The camera image is padded with its median intensity before immersion.
LLDT propagates from a singleton interval on that border, producing a
level-line map and an accumulated distance map on the immersed grid.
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
