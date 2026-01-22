import numpy as np
import matplotlib.pyplot as plt
import sys

# Usage: python view_demo_npz.py path/to/demo_file.npz
if len(sys.argv) < 2:
    print('Usage: python view_demo_npz.py path/to/demo_file.npz')
    sys.exit(1)

file_path = sys.argv[1]
data = np.load(file_path)
print('Arrays in file:', data.files)

if 'rgb' in data:
    imgs = data['rgb']
    print('Shape of rgb array:', imgs.shape)
    plt.imshow(imgs[0])
    plt.title('First RGB frame')
    plt.show()
else:
    print('No "rgb" array found in this file.')
