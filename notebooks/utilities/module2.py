import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import ifft2
from scipy.ndimage import uniform_filter, gaussian_filter
from skimage.restoration import denoise_bilateral


def visualise_all(images):
    """
    Visualise all the images in an array of images (either k-spaces or reconstructed
    images).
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
    """Centre k-spaces."""
    return np.array([np.fft.fftshift(kspace) for kspace in kspaces])


def recon_images(kspaces):
    """
    Reconstruct the images from the k-spaces. Return both the magnitude and the phase of
    the images.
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
    """Combine the images by determining their SNRs and taking the RMS of the SNRs."""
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
    """Apply a mean filter to each image."""
    images_mean = []
    for image in images:
        image = np.abs(image)
        image_mean = uniform_filter(image, size=size)
        images_mean.append(image_mean)

    return np.array(images_mean)


def apply_gaussian(images, sigma=1):
    """Apply a Gaussian filter to each image."""
    images_gaussian = []
    for image in images:
        image = np.abs(image)
        image_gaussian = gaussian_filter(image, sigma=sigma)
        images_gaussian.append(image_gaussian)

    return np.array(images_gaussian)


def apply_bilateral(images, sigma=1):
    """Apply a bilateral filter to each image."""
    images_bilateral = []
    for image in images:
        image = np.abs(image)
        image_bilateral = denoise_bilateral(image, sigma_spatial=sigma, mode="reflect")
        images_bilateral.append(image_bilateral)

    return np.array(images_bilateral)


def butterworth_filter(shape, D0=30, n=2):
    """Low pass Butterworth filter."""
    P, Q = shape[0], shape[1]
    u = np.arange(P) - P // 2
    v = np.arange(Q) - Q // 2
    U, V = np.meshgrid(u, v, indexing="ij")
    D = np.sqrt(U**2 + V**2)
    H = 1 / (1 + (D / D0) ** (2 * n))
    return H


def apply_butterworth(kspaces, D0, n=2):
    """Apply a butterworth filter to each k-space."""
    butterworth_map = butterworth_filter(kspaces.shape[1:], D0, n)

    kspaces_butterworth = []
    for kspace in kspaces:
        kspace_butterworth = kspace * butterworth_map
        kspaces_butterworth.append(kspace_butterworth)

    return np.array(kspaces_butterworth)
