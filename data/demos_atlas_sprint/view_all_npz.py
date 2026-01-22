import numpy as np
import matplotlib.pyplot as plt
import glob
import os


# Find all .npz files in the data/demos_atlas_sprint directory, sorted by modification time (newest first)
npz_dir = os.path.dirname(os.path.abspath(__file__))
npz_files = glob.glob(os.path.join(npz_dir, "ep_*.npz"))
if not npz_files:
    print("No .npz files found in demos_atlas_sprint.")
    exit(1)

npz_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)

for filename in npz_files:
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
