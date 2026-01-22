import numpy as np
import matplotlib.pyplot as plt
import sys

# Usage: python visualize_demo_episode.py path/to/demo_file.npz
if len(sys.argv) < 2:
    print('Usage: python visualize_demo_episode.py path/to/demo_file.npz')
    sys.exit(1)

file_path = sys.argv[1]
data = np.load(file_path)

if 'rgb' not in data:
    print('No "rgb" array found in this file.')
    sys.exit(1)

imgs = data['rgb']
print(f'Animating {imgs.shape[0]} frames...')

plt.ion()
fig, ax = plt.subplots()
im = ax.imshow(imgs[0])
plt.title('Demo Episode RGB Frames')
for i in range(imgs.shape[0]):
    im.set_data(imgs[i])
    ax.set_xlabel(f'Frame {i+1}/{imgs.shape[0]}')
    plt.pause(0.05)
plt.ioff()
plt.show()
