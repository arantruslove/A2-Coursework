import numpy as np
from skimage.transform import radon, iradon
from tqdm import tqdm


def calibrate_ct(sino, dark_field, flat_field):
    """Calibrate the CT sinogram by using the dark and flat fields."""
    # Incident intensities
    I0 = flat_field - dark_field

    # Resulting intensities
    I = sino - dark_field

    sino_calibrated = -np.log(I / I0)
    return sino_calibrated


def calibrate_pet(sino, gain):
    """Calibrate the PET sinogram by dividing by the gain."""
    return sino / gain


def recon_ossart(sino, gamma, K, n=10):
    """Reconstruct an image from its sinogram using OS-SART."""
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
    """Attenuation correct the PET sinogram from the CT sinogram."""
    return pet_sino * np.exp(ct_sino)


def recon_osem(sino, K, n=10):
    """Reconstruct an image from its sinogram using OSEM."""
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
