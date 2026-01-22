import numpy as np
import matplotlib.pyplot as plt
import glob
import os

# Find the most recently modified .npz file in the current directory
npz_files = glob.glob("*.npz")
if not npz_files:
    print("No .npz files found.")
    exit(1)

# Sort files by modification time (newest first)
npz_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
filename = npz_files[0]
print(f"Displaying most recent file: {filename}")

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
plt.show()
