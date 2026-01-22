import numpy as np
import matplotlib.pyplot as plt

files = [
    # Existing demos (most recent)
    "data/demos_atlas_sprint/ep_00473.npz",
    "data/demos_atlas_sprint/ep_00474.npz",
    "data/demos_atlas_sprint/ep_00475.npz",
    "data/demos_atlas_sprint/ep_00476.npz",
    "data/demos_atlas_sprint/ep_00477.npz",
    "data/demos_atlas_sprint/ep_00478.npz",
    "data/demos_atlas_sprint/ep_00479.npz",
    "data/demos_atlas_sprint/ep_00480.npz",
    "data/demos_atlas_sprint/ep_00481.npz",
    "data/demos_atlas_sprint/ep_00482.npz",
    # Construction demos (most recent)
    "data/demos_atlas_sprint_construction/ep_00029.npz",
    "data/demos_atlas_sprint_construction/ep_00030.npz",
    "data/demos_atlas_sprint_construction/ep_00031.npz",
    "data/demos_atlas_sprint_construction/ep_00032.npz",
    "data/demos_atlas_sprint_construction/ep_00033.npz",
    "data/demos_atlas_sprint_construction/ep_00034.npz",
    "data/demos_atlas_sprint_construction/ep_00035.npz",
    "data/demos_atlas_sprint_construction/ep_00036.npz",
    "data/demos_atlas_sprint_construction/ep_00037.npz",
]
for filename in files:
    print(f"Displaying file: {filename}")
    data = np.load(filename)
    rgbs = data["rgb"]
    print("rgbs shape:", rgbs.shape)
    print("rgbs min/max:", rgbs.min(), rgbs.max())

    plt.ion()
    fig, ax = plt.subplots()
    im = ax.imshow(rgbs[0])
    plt.axis('off')

    for frame in rgbs:
        im.set_data(frame)
        plt.pause(0.05)

    plt.ioff()
    plt.close(fig)
