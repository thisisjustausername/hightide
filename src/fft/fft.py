"""
Baseline extraction of parameters from images using FFT.
"""

import os

import matplotlib.pyplot as plt
import src.parameters as params
import torch
from PIL import Image

file_path = os.path.join(params.dataset_base_path, 'wave_dataset', str(0))
images = [Image.open(os.path.join(file_path, f'{i}.png')) for i in range(7)]

exit(1)


# batch of images: (B, H, W) or (B, C, H, W)
imgs = torch.randn(5, 256, 256)

F = torch.fft.fftn(imgs)                 # FFT over the last two dims, complex tensor
F = torch.fft.fftshift(F, dim=(-2, -1))  # center the zero frequency

real, imag = F.real, F.imag
mag, phase = F.abs(), torch.angle(F)

# back to image
rec = torch.fft.ifftn(torch.fft.ifftshift(F, dim=(-2, -1))).real

fig, ax = plt.subplots(1, 5, figsize=(20, 4))
ax[0].imshow(imgs, cmap="gray");                 ax[0].set_title("image")
ax[1].imshow(real, cmap="RdBu");                ax[1].set_title("real")
ax[2].imshow(imag, cmap="RdBu");                ax[2].set_title("imag")
ax[3].imshow(torch.log1p(mag), cmap="magma");      ax[3].set_title("log magnitude")
ax[4].imshow(phase, cmap="twilight");           ax[4].set_title("phase")
plt.show()
