import numpy as np
import matplotlib.pyplot as plt

# Change this to the episode you want to view
filename = "ep_00176.npz"

data = np.load(filename)
rgbs = data["rgb"]

# Debug: print shape and min/max values
print("rgbs shape:", rgbs.shape)
print("rgbs min/max:", rgbs.min(), rgbs.max())

# If you see only white, confirm the camera view during collection by running with --gui and visually checking the scene.

plt.ion()
fig, ax = plt.subplots()
im = ax.imshow(rgbs[0])
plt.axis('off')

for frame in rgbs:
    im.set_data(frame)
    plt.pause(0.05)

plt.ioff()
plt.show()
