import os
import numpy as np
from tqdm import tqdm
import nibabel as nib
from skimage.filters import threshold_otsu


# 3.1) Part 1
N_SCANS = 40


def extract_process_data(data_dir, out_dir):
    """Extract and process the NIfTI data files."""

    os.makedirs("data/module_3/processed", exist_ok=True)
    for i in tqdm(range(N_SCANS)):
        # Loading raw NIfTI data
        scan = nib.load(f"{data_dir}/case_{i}.nii")
        mask = nib.load(f"{data_dir}/case_{i}_mask.nii")

        # Extracting NumPy image
        scan_np = scan.get_fdata().astype(np.float16)
        mask_np = mask.get_fdata().astype(np.bool)

        # Rotating the image
        scan_np = np.rot90(scan_np, k=-1)
        mask_np = np.rot90(mask_np, k=-1)

        # Saving to out_dir
        np.save(f"{out_dir}/case_{i}.npy", scan_np)
        np.save(f"{out_dir}/case_{i}_mask.npy", mask_np)


def load_npy_data(data_dir):
    """Load the scans and masks from the files."""
    scans = []
    masks = []
    for i in tqdm(range(N_SCANS)):
        # Loading raw NIfTI data
        scan = np.load(f"{data_dir}/case_{i}.npy")
        mask = np.load(f"{data_dir}/case_{i}_mask.npy")

        scans.append(scan)
        masks.append(mask)

    return scans, masks


def get_subvolume(scan, mask):
    """
    Retrieve the subvolumes of the scans and masks. Subvolumes found by determining the
    extremity of the masks in each coordinate direction and then adding a margin of 30
    voxels in each direction.
    """
    # Get min and max bounds of tumor region
    coords = np.argwhere(mask)
    x_min, y_min, z_min = coords.min(axis=0)
    x_max, y_max, z_max = coords.max(axis=0)

    # Expand the region
    x_min, x_max = max(0, x_min - 30), min(scan.shape[0], x_max + 30)
    y_min, y_max = max(0, y_min - 30), min(scan.shape[1], y_max + 30)
    z_min, z_max = max(0, z_min - 5), min(scan.shape[2], z_max + 5)

    scan_subvolume = scan[x_min:x_max, y_min:y_max, z_min:z_max]
    mask_subvolume = mask[x_min:x_max, y_min:y_max, z_min:z_max]
    return scan_subvolume, mask_subvolume


def create_save_subvolumes(data_dir, out_dir):
    """
    Extract scans/masks from one directory, obtain the subvolumes, then save to an
    output directory.
    """
    for i in tqdm(range(40)):
        # Loading scan and mask
        scan = np.load(f"{data_dir}/case_{i}.npy")
        mask = np.load(f"{data_dir}/case_{i}_mask.npy")

        # Creating subvolume
        scan_subvolume, mask_subvolume = get_subvolume(scan, mask)

        # Saving to out_dir
        np.save(f"{out_dir}/case_{i}.npy", scan_subvolume)
        np.save(f"{out_dir}/case_{i}_mask.npy", mask_subvolume)


# 3.1) Part 2


# Thresholding functions
def min_max_threshold(scan, mask):
    """
    Creates a binary threshold based off the min/max intensities corresponding to the voxels
    inside the segmentation.
    """
    # Get the scan intensities that correspond to the region where the mask = 1.0
    scan_mask_intensities = scan[mask]

    # Find the min/max intensities
    min_val = np.min(scan_mask_intensities)
    max_val = np.max(scan_mask_intensities)

    # Apply the binary threshold based on the min/max values
    binary_scan = (scan >= min_val) & (scan <= max_val)
    return binary_scan


def min_max_threshold_batch(scans, masks):
    """Applies min_max_threshold to a batch of scans and masks."""
    binary_scans = []
    for scan, mask in zip(scans, masks):
        binary_scan = min_max_threshold(scan, mask)
        binary_scans.append(binary_scan)

    return binary_scans


def otsu_threshold_batch(scans):
    """Applies threshold_otsu to a batch of scans and masks."""
    binary_scans = []
    for scan in scans:
        threshold = threshold_otsu(scan)
        binary_scan = scan >= threshold
        binary_scans.append(binary_scan)

    return binary_scans


# Performance coefficients
def dice_coefficient(truth, pred):
    """Computes the Dice Similarity Coefficient between two binary masks."""
    intersection = np.sum(truth & pred)
    truth_sum = np.sum(truth)
    pred_sum = np.sum(pred)

    if truth_sum + pred_sum == 0:
        return 1.0  # Perfect match if both segmentations are empty

    return (2.0 * intersection) / (truth_sum + pred_sum)


def dice_coefficient_batch(truths, preds):
    """Applies dice_coefficient to a batch of inputs."""
    dice_coeffs = []
    for truth, pred in zip(truths, preds):
        dice_coeff = dice_coefficient(truth, pred)
        dice_coeffs.append(dice_coeff)

    return np.array(dice_coeffs)


# 3.2) Part 1
def compute_energy(intensities):
    """Compute the energy of the pixel intensities."""
    return np.sum(intensities**2)


def compute_mad(intensities):
    """Compute the mean absolute deviation of the pixel intensities from the mean value."""
    mean = np.mean(intensities)
    abs_deviations = np.abs(intensities - mean)
    return np.mean(abs_deviations)


def compute_uniformity(intensities, bins):
    """Compute the uniformity of the pixel values given the number of bins."""
    hist, _ = np.histogram(intensities, bins=bins, density=True)
    return np.sum(hist**2)


def compute_metrics(scan, mask, bins="auto"):
    """Compute the energy, MAD, and uniformity features."""
    # Getting segment intensities
    intensities = scan[mask]

    # Converting to a 64-bit float to ensure the necessary capacity is available
    intensities = intensities.astype(np.float64)

    # Computing intensities
    energy = compute_energy(intensities)
    mad = compute_mad(intensities)
    uniformity = compute_uniformity(intensities, bins)
    return energy, mad, uniformity


def compute_features_batch(scans, masks, bins="auto"):
    """Compute the energy, MAD, and uniformity features across a batch of images."""
    features_batch = []
    for scan, mask in zip(scans, masks):
        features = compute_metrics(scan, mask, bins)
        features_batch.append(features)

    return np.array(features_batch)
