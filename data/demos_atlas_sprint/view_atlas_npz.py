import numpy as np
import matplotlib.pyplot as plt
import re

# Change this to the episode you want to view
filename = "ep_00000.npz"

# Print the episode number being played
match = re.search(r"ep_(\d+).npz", filename)
if match:
    print(f"Playing episode: {match.group(1)}")
else:
    print(f"Playing file: {filename}")

data = np.load(filename)
rgbs = data["rgb"]

# Debug: print shape and min/max values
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
