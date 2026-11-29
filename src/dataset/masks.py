from typing import TypedDict

import torch
import torchvision.transforms.functional as TF
from torch import Tensor


def adjust_int_parameter(value: int,
                     min_value: int = 0,
                     force_odd: bool = False) -> int:
    """Adjust parameter for min-range (inclusive) and also
    allow for odd numbers (adding 1 if number is even).

    Example usage could be to make sure that a correct kernel size is used
    (e.g. for GaussianBlur which should be at least 3 and odd)
    """
    value = max(min_value, value)
    if force_odd and value % 2 == 0:
        value += 1
    return value


class GaussBlur(TypedDict):
    """
    A TypedDict for Gaussian blur parameters.

    Attributes:
        kernel_size (int): The size of the Gaussian kernel.
        sigma (float): The standard deviation of the Gaussian kernel.
    """
    kernel_size: int
    sigma: float


class PerlinNoise:
    """
    A class for generating Perlin noise.

    Attributes:
        seed (int | None): The seed for the random number generator.
    """

    def __init__(
        self,
        seed: int | None = None,
        angle: float = 20,
        velocity: float = 0.05,
        octaves: int = 4,
        gauss_blur: GaussBlur | None = None,
        uniform_blur_size: int = 0,
        img_shape: tuple[int, int] = (256, 256),
        steps: int = 7,
    ):
        """
        Initialize a PerlinNoise instance.

        Args:
            seed (int | None): The seed for the random number generator. If None, a random seed is used.
            angle (float): The angle for the noise generation.
            velocity (float): The velocity for the noise generation.
            octaves (int): The number of frequencies for the noise generation.
            gauss_blur (GaussBlur | None): The Gaussian blur parameters. If None, no Gaussian blur is applied.
            uniform_blur_size (int): The size of the uniform blur. If 0, no uniform blur is applied.
            img_shape (tuple[int, int]): The shape of the generated noise images.
            steps (int): The number of time steps for the noise series.
        """
        self.seed = seed
        self.angle = angle
        self.velocity = velocity
        self.octaves = octaves
        self.gauss_blur = gauss_blur
        self.uniform_blur_size = uniform_blur_size
        self.img_shape = img_shape
        self.steps = steps

        self.noise_series: Tensor = self.generate_perlin_noise_series()

    def noise_movement(self, timestep: int, offset: float = 1000):
        """
        Calculate the movement of the noise at a given timestep.

        Args:
            timestep (int): The current timestep.
            offset (float): The offset for the noise movement.

        Returns:
            tuple[float, float]: The x and y coordinates of the noise movement.
        """
        return (torch.cos(torch.deg2rad(Tensor(self.angle))) * self.velocity * timestep + offset,
                torch.sin(torch.deg2rad(Tensor(self.angle))) * self.velocity * timestep + offset)

    def lerp(self, a: Tensor, b: Tensor, x: Tensor) -> Tensor:
        "linear interpolation"
        return a + x * (b - a)

    def fade(self, t: Tensor) -> Tensor:
        "6t^5 - 15t^4 + 10t^3"
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    def gradient(self, h: Tensor, x: Tensor, y: Tensor) -> Tensor:
        "grad converts h to the right gradient vector and return the dot product with (x,y)"
        # Using torch instead of numpy array
        vectors = torch.tensor([[0, 1], [0, -1], [1, 0], [-1, 0]], dtype=torch.float32)
        g = vectors[h % 4]
        return g[:, :, 0] * x + g[:, :, 1] * y

    def _single_perlin(self, x: Tensor, y: Tensor, seed: int | None = None) -> Tensor:
        """
        Generate a single Perlin noise for one frequency.

        Args:
            x (Tensor): The x coordinates for the noise generation.
            y (Tensor): The y coordinates for the noise generation.
            seed (int): The seed for the random number generator.

        Returns:
            Tensor: A tensor containing the generated Perlin noise image.
        """
        if seed is not None:
            torch.manual_seed(seed)
        p = torch.arange(2048, dtype=torch.long)
        p = p[torch.randperm(2048)]
        p = torch.stack([p, p]).flatten()

        # coordinates of the top-left (convert to int)
        xi = x.long()
        yi = y.long()

        # internal coordinates
        xf, yf = x - xi, y - yi

        # fade factors
        u, v = self.fade(xf), self.fade(yf)

        # noise components
        n00 = self.gradient(p[p[xi] + yi], xf, yf)
        n01 = self.gradient(p[p[xi] + yi + 1], xf, yf - 1)
        n11 = self.gradient(p[p[xi + 1] + yi + 1], xf - 1, yf - 1)
        n10 = self.gradient(p[p[xi + 1] + yi], xf - 1, yf)

        # combine noises
        x1 = self.lerp(n00, n10, u)
        x2 = self.lerp(n01, n11, u)
        return self.lerp(x1, x2, v)

    def generate_perlin_noise(self, timestep: int, offset: float = 1024) -> Tensor:
        """
        Generate Perlin noise for a given timestep.

        Args:
            timestep (int): The timestep for which to generate the noise.
            offset (float): The offset for the noise generation.

        Returns:
            Tensor: A tensor containing the generated Perlin noise image.
        """
        perlin = torch.zeros(self.img_shape, dtype=torch.float32)
        mx, my = self.noise_movement(timestep, offset)

        for i in range(self.octaves):
            frequency = 2 ** i
            lin_x = torch.linspace(0, frequency + mx, self.img_shape[1], dtype=torch.float32)
            lin_y = torch.linspace(0, frequency + my, self.img_shape[0], dtype=torch.float32)
            x, y = torch.meshgrid(lin_x, lin_y, indexing='xy')
            perlin = self._single_perlin(x, y, self.seed) / Tensor(frequency) + perlin

        # map to intensity_range without losing information
        p_min, p_max = perlin.min(), perlin.max()
        if p_max != p_min:
            perlin = (perlin - p_min) / (p_max - p_min)
        else:
            perlin = torch.zeros_like(perlin)

        if self.gauss_blur is not None and self.gauss_blur['kernel_size'] > 0:
            ksize = adjust_int_parameter(self.gauss_blur['kernel_size'], min_value=3, force_odd=True)
            # Use torchvision's Gaussian blur implementation for better compatibility
            # Reshape to fit expected input (batch, channels, height, width)
            perlin = perlin.unsqueeze(0).unsqueeze(0)

            # Use torchvision's gaussian_blur
            perlin = TF.gaussian_blur(perlin, kernel_size=ksize, sigma=self.gauss_blur['sigma']) # type: ignore

            perlin = perlin.squeeze(0).squeeze(0)

        if self.uniform_blur_size > 0:
            ksize = adjust_int_parameter(self.uniform_blur_size, min_value=3, force_odd=True)
            # Use torchvision's uniform blur implementation for better compatibility
            # Reshape to fit expected input (batch, channels, height, width)
            perlin = perlin.unsqueeze(0).unsqueeze(0)

            # Use torchvision's uniform blur
            perlin = torch.nn.functional.avg_pool2d(perlin, kernel_size=ksize, stride=1, padding=ksize // 2)
            perlin = perlin.squeeze(0).squeeze(0)

        return perlin

    def generate_perlin_noise_series(self) -> Tensor:
        """
        Generate a series of Perlin noise images.

        Returns:
            Tensor: A tensor containing the generated Perlin noise images.
        """
        return torch.stack([self.generate_perlin_noise(timestep) for timestep in range(self.steps)])
