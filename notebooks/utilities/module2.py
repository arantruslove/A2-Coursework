import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import ifft2
from scipy.ndimage import uniform_filter, gaussian_filter
from skimage.restoration import denoise_bilateral


def visualise_all(images):
    """
    Display all six coil images in a 2x3 grid.

    Args:
        images (np.ndarray): Array of complex or magnitude images,
            with shape (6, H, W), where each element corresponds to a coil.

    Returns:
        None
    """
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=300)
    axes = axes.flatten()

    for i in range(6):
        axes[i].imshow(np.log1p(np.abs(images[i])), cmap="gray")
        axes[i].axis("off")
        axes[i].set_title(f"Coil {i + 1}", fontsize=16)

    plt.tight_layout()
    plt.show()


def centre_kspaces(kspaces):
    """
    Center the zero-frequency component of each k-space using FFT shift.

    Args:
        kspaces (np.ndarray): Array of raw k-space data per coil.

    Returns:
        np.ndarray: Centered k-space array.
    """
    return np.array([np.fft.fftshift(kspace) for kspace in kspaces])


def recon_images(kspaces):
    """
    Reconstruct complex images from k-space data via inverse FFT.

    Args:
        kspaces (np.ndarray): Array of centered k-space data per coil.

    Returns:
        np.ndarray: Array of reconstructed complex images.
    """
    images = []
    for kspace in kspaces:
        # Reconstruct
        img = ifft2(kspace)
        # Rotate
        img = np.rot90(img, k=-1)
        # Split into magnitude and phase
        images.append(img)

    return np.array(images)


def combine_snr(images):
    """
    Combine coil images using SNR-based root-mean-square (RMS) method.

    Args:
        images (np.ndarray): Array of complex images per coil.

    Returns:
        np.ndarray: Combined magnitude image.
    """
    START_COL = -15  # Last 15 columns

    # Obtain the SNR for each image
    images_snr = []
    for image in images:
        image_mag = np.abs(image)

        noise = np.std(image_mag[:, START_COL:])
        image_snr = image_mag / noise
        images_snr.append(image_snr)
    images_snr = np.array(images_snr)

    # Combine the SNR images through RMS
    n_coils = len(images)
    combined_image = np.sqrt(np.sum(np.abs(images_snr) ** 2, axis=0) / n_coils)
    return combined_image


def apply_mean(images, size=3):
    """
    Apply a mean filter to the magnitude of each image.

    Args:
        images (np.ndarray): Array of complex images per coil.
        size (int, optional): Kernel size for the mean filter.

    Returns:
        np.ndarray: Array of mean-filtered images.
    """
    images_mean = []
    for image in images:
        image = np.abs(image)
        image_mean = uniform_filter(image, size=size)
        images_mean.append(image_mean)

    return np.array(images_mean)


def apply_gaussian(images, sigma=1):
    """
    Apply a Gaussian filter to the magnitude of each image.

    Args:
        images (np.ndarray): Array of complex images per coil.
        sigma (float, optional): Standard deviation for Gaussian kernel.

    Returns:
        np.ndarray: Array of Gaussian-filtered images.
    """
    images_gaussian = []
    for image in images:
        image = np.abs(image)
        image_gaussian = gaussian_filter(image, sigma=sigma)
        images_gaussian.append(image_gaussian)

    return np.array(images_gaussian)


def apply_bilateral(images, sigma=1):
    """
    Apply a bilateral filter to the magnitude of each image.

    Args:
        images (np.ndarray): Array of complex images per coil.
        sigma (float, optional): Spatial standard deviation.

    Returns:
        np.ndarray: Array of bilateral-filtered images.
    """
    images_bilateral = []
    for image in images:
        image = np.abs(image)
        image_bilateral = denoise_bilateral(image, sigma_spatial=sigma, mode="reflect")
        images_bilateral.append(image_bilateral)

    return np.array(images_bilateral)


def butterworth_filter(shape, D0=30, n=2):
    """
    Create a low-pass Butterworth filter.

    Args:
        shape (tuple): Shape of the image (height, width).
        D0 (float, optional): Cutoff frequency.
        n (int, optional): Filter order.

    Returns:
        np.ndarray: 2D Butterworth filter.
    """
    P, Q = shape[0], shape[1]
    u = np.arange(P) - P // 2
    v = np.arange(Q) - Q // 2
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U**2 + V**2)
    H = 1 / (1 + (D / D0) ** (2 * n))
    return H


def apply_butterworth(kspaces, D0=30, n=2):
    """
    Apply a Butterworth low-pass filter to each k-space.

    Args:
        kspaces (np.ndarray): Array of k-space data per coil.
        D0 (float): Cutoff frequency of the filter.
        n (int, optional): Order of the Butterworth filter.
    Returns:
        np.ndarray: Filtered k-spaces.
    """
    butterworth_map = butterworth_filter(kspaces.shape[1:], D0, n)

    kspaces_butterworth = []
    for kspace in kspaces:
        kspace_butterworth = kspace * butterworth_map
        kspaces_butterworth.append(kspace_butterworth)

    return np.array(kspaces_butterworth)
