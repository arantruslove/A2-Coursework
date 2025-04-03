import numpy as np
from skimage.transform import radon, iradon
from tqdm import tqdm


def calibrate_ct(sino, dark_field, flat_field):
    """
    Calibrate the CT sinogram using dark and flat field images. Apply the Beer-Lambert
    law after calibration.

    Args:
        sino (np.ndarray): The raw CT sinogram.
        dark_field (np.ndarray): The dark field sinogram.
        flat_field (np.ndarray): The flat field sinogram.

    Returns:
        np.ndarray: The calibrated CT sinogram.
    """
    # Incident intensities
    I0 = flat_field - dark_field

    # Resulting intensities
    I = sino - dark_field

    sino_calibrated = -np.log(I / I0)
    return sino_calibrated


def calibrate_pet(sino, gain):
    """
    Calibrate the PET sinogram using the gain correction.

    Args:
        sino (np.ndarray): The raw PET sinogram.
        gain (np.ndarray): Gain correction values per detector element.

    Returns:
        np.ndarray: The calibrated PET sinogram.
    """
    return sino / gain


def recon_ossart(sino, gamma, K, n=10):
    """
    Reconstruct an image from its CT sinogram using OS-SART.

    Args:
        sino (np.ndarray): The calibrated CT sinogram.
        gamma (float): Step size for gradient update.
        K (int): Number of iterations.
        n (int, optional): Number of angle subsets.

    Returns:
        np.ndarray: The reconstructed CT image.
    """
    MAX_ANGLE = 180
    angles = np.linspace(0, MAX_ANGLE, sino.shape[1])

    # Split angles and sinogram into 10 sections
    split_angles = np.array_split(angles, n)
    split_sino = np.array_split(sino, n, axis=1)
    angles = np.arange(0, MAX_ANGLE)

    # Iteratively reconstruct image
    image = np.zeros((sino.shape[0],) * 2)
    i = 0
    for _ in tqdm(range(K)):
        sino_sub = split_sino[i]

        angles_sub = split_angles[i]
        residual = radon(image, angles_sub) - sino_sub
        gradient = iradon(residual, angles_sub, filter_name=None)
        image = image - gamma * gradient

        # Update section index
        i += 1
        i = i % n
    return image


def attenuation_correct(pet_sino, ct_sino):
    """
    Perform attenuation correction on a PET sinogram using the CT sinogram.

    Args:
        pet_sino (np.ndarray): The PET sinogram.
        ct_sino (np.ndarray): The attenuation sinogram from CT.

    Returns:
        np.ndarray: The attenuation-corrected PET sinogram.
    """
    return pet_sino * np.exp(ct_sino)


def recon_osem(sino, K, n=10):
    """
    Reconstruct a PET image using OSEM.

    Args:
        sino (np.ndarray): The PET sinogram.
        K (int): Number of iterations.
        n (int, optional): Number of subsets.

    Returns:
        np.ndarray: The reconstructed PET image.
    """
    MAX_ANGLE = 180
    angles = np.linspace(0, MAX_ANGLE, sino.shape[1])

    split_angles = np.array_split(angles, n)
    split_sino = np.array_split(sino, n, axis=1)

    image = np.ones((sino.shape[0],) * 2)
    i = 0
    for _ in tqdm(range(K)):
        angles_sub = split_angles[i]
        pet_sino_sub = split_sino[i]

        multiplier = iradon(
            pet_sino_sub / (radon(image, angles_sub) + 1e-6),
            angles_sub,
            filter_name=None,
        )
        image *= multiplier

        # Update section index
        i += 1
        i = i % n
    return image
