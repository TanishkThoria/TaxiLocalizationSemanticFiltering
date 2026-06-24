#!/usr/bin/env python3
"""
Recalibration utilities for per-bin, cross-track and along-track calibration correction.
"""

import numpy as np
import json
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import chi2, norm
from .calibration_utils import compute_calibration, create_calibration_plot


def rotation_matrix(angle_rad: float) -> np.ndarray:
    """
    Create a 2D rotation matrix for the given angle.
    
    Args:
        angle_rad: Rotation angle in radians
        
    Returns:
        2x2 rotation matrix
    """
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    return np.array([[cos_a, -sin_a], [sin_a, cos_a]])


def correct_covariance(covariance: np.ndarray, heading_psi: float, 
                      a_at: float, a_ct: float) -> np.ndarray:
    """
    Apply cross-track and along-track correction to a covariance matrix.
    
    This function...
    1. Rotates covariance matrix to align with heading
    2. Applies correction factors to cross-track and along-track components
    3. Rotates back to original coordinate system
    
    Args:
        covariance: 2x2 covariance matrix
        heading_psi: Heading angle in radians (psi)
        a_at: Along-track correction factor
        a_ct: Cross-track correction factor
        
    Returns:
        Corrected 2x2 covariance matrix
        
    Example:
        >>> cov = np.array([[4.0, 1.0], [1.0, 9.0]])
        >>> corrected = correct_covariance(cov, np.pi/4, 1.2, 0.8)
        >>> print(f"Original determinant: {np.linalg.det(cov):.3f}")
        >>> print(f"Corrected determinant: {np.linalg.det(corrected):.3f}")
    """
    # Step 1: Rotate to align with heading
    R = rotation_matrix(heading_psi)
    
    # Step 2: Apply rotation to covariance matrix
    rotated_cov = R @ covariance @ R.T
    
    # Step 3: Apply correction factors
    # Assuming the rotated covariance is diagonal or nearly diagonal
    # We apply factors to the diagonal elements
    corrected_cov = rotated_cov.copy()
    
    # Apply along-track factor to diagonal elements
    corrected_cov[0, 0] *= a_at  # Along-track
    corrected_cov[1, 1] *= a_ct  # Cross-track
    
    # Step 4: Rotate back to original coordinate system
    R_inv = R.T  # R^(-1) = R^T for rotation matrices
    final_cov = R_inv @ corrected_cov @ R_inv.T
    
    return final_cov


def get_confidence_for_point(mean: np.ndarray, cov: np.ndarray, truth: np.ndarray) -> float:
    """
    Calculate the confidence level (alpha_model) for a single prediction.
    
    This finds the confidence level of the ellipse containing the ground-truth point.
    
    Args:
        mean: Predicted mean position [x, z]
        cov: 2x2 covariance matrix
        truth: True position [x, z]
        
    Returns:
        Confidence level between 0 and 1
    """
    try:
        # Get eigenvalues and eigenvectors
        eigenvals, eigenvecs = np.linalg.eigh(cov)
        min_eigenval = 1.0
        eigenvals = np.maximum(eigenvals, min_eigenval)
        
        # Normalize
        diff = np.array(truth) - np.array(mean)
        normalized_trueval = eigenvecs.T @ diff / np.sqrt(eigenvals)
        
        # Get confidence lvel using chi-squared distribution and Mahalanobis distance
        mahal_dist = np.linalg.norm(normalized_trueval)
        confidence = chi2.cdf(mahal_dist**2, df=2)
        if np.isnan(confidence):
            return 0.5  # Default to 50% confidence
        
        return confidence
        
    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
        # Handle singular covariance matrices and other errors
        return 0.5  # Default to 50% confidence


def calculate_actual_coverage(means: List[np.ndarray], 
                            corrected_covs: List[np.ndarray], 
                            truths: List[np.ndarray],
                            target_confidence: float) -> float:
    """
    Calculate what percentage of truths are inside their respective ellipses.
    
    Args:
        means: List of predicted means
        corrected_covs: List of corrected covariance matrices
        truths: List of true positions
        target_confidence: Target confidence level
        
    Returns:
        Actual coverage percentage
    """
    if not means or not corrected_covs or not truths:
        return 0.0
    
    # Calculate threshold for the target confidence level
    d = 2 
    threshold = norm.ppf(1/2 + target_confidence**(1/d) / 2)
    
    contained_count = 0
    total_count = len(truths)
    
    for mean, cov, truth in zip(means, corrected_covs, truths):
        try:
            # Get eigenvalues and eigenvectors
            eigenvals, eigenvecs = np.linalg.eigh(cov)
            min_eigenval = 1.0
            eigenvals = np.maximum(eigenvals, min_eigenval)
            
            # Normalize
            diff = np.array(truth) - np.array(mean)
            normalized_trueval = eigenvecs.T @ diff / np.sqrt(eigenvals)
            
            # Check if within threshold
            if np.all(np.abs(normalized_trueval) < threshold):
                contained_count += 1
                
        except np.linalg.LinAlgError:
            total_count -= 1
            continue
    
    return contained_count / total_count if total_count > 0 else 0.0


def load_raw_data(data_path: str) -> Tuple[List[np.ndarray], List[np.ndarray], 
                                         List[np.ndarray], List[float]]:
    """
    Load raw calibration data from JSON file.
    
    Args:
        data_path: Path to the raw calibration data JSON file
        
    Returns:
        Tuple of (means, covariances, truths, headings_psi)
    """
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    means = [np.array(mean) for mean in data['particle_means']]
    covariances = [np.array(cov) for cov in data['particle_covariances']]
    truths = [np.array(truth) for truth in data['ground_truth_positions']]
    headings_psi = data.get('headings_psi', [0.0] * len(means))
    
    return means, covariances, truths, headings_psi


def bin_data_by_confidence(means: List[np.ndarray], 
                          covariances: List[np.ndarray], 
                          truths: List[np.ndarray],
                          num_bins: int = 10) -> Dict[int, List[int]]:
    """
    Bin the data by initial confidence levels.
    
    Args:
        means: List of predicted means
        covariances: List of covariance matrices
        truths: List of true positions
        num_bins: Number of bins to create
        
    Returns:
        Dictionary mapping bin index to list of data indices
    """
    bins = {i: [] for i in range(num_bins)}
    
    for i, (mean, cov, truth) in enumerate(zip(means, covariances, truths)):
        # Calculate initial confidence for this point
        conf = get_confidence_for_point(mean, cov, truth)
        
        # Determine bin index
        bin_index = int(conf * num_bins)
        if bin_index >= num_bins:
            bin_index = num_bins - 1
        
        bins[bin_index].append(i)
    
    return bins


def optimize_bin_correction(bin_means: List[np.ndarray],
                           bin_covs: List[np.ndarray],
                           bin_truths: List[np.ndarray],
                           bin_psis: List[float],
                           target_confidence: float,
                           a_range: np.ndarray) -> Dict[str, float]:
    """
    Optimize correction factors for a single bin.
    
    Args:
        bin_means: Means for this bin
        bin_covs: Covariances for this bin
        bin_truths: Truths for this bin
        bin_psis: Headings for this bin
        target_confidence: Target confidence level for this bin
        a_range: Range of correction factors to search
        
    Returns:
        Dictionary with optimal a_at and a_ct factors
    """
    best_params = {'a_at': 1.0, 'a_ct': 1.0}
    min_error = float('inf')
    
    # Grid search over correction factors
    for a_at in a_range:
        for a_ct in a_range:
            # Apply correction to all covariances in this bin
            corrected_covs = []
            for cov, psi in zip(bin_covs, bin_psis):
                corrected_cov = correct_covariance(cov, psi, a_at, a_ct)
                corrected_covs.append(corrected_cov)
            
            # Calculate actual coverage for this corrected subset
            actual_coverage = calculate_actual_coverage(
                bin_means, corrected_covs, bin_truths, target_confidence
            )
            
            # Calculate error
            error = abs(actual_coverage - target_confidence)
            
            if error < min_error:
                min_error = error
                best_params = {'a_at': a_at, 'a_ct': a_ct}
    
    return best_params


def hybrid_recalibrate(means: List[np.ndarray],
                      covariances: List[np.ndarray],
                      truths: List[np.ndarray],
                      headings_psi: List[float],
                      num_bins: int = 10,
                      a_range: np.ndarray = None,
                      calibration_confidence_levels: np.ndarray = None) -> Tuple[List[np.ndarray], Dict]:
    """
    Apply per-bin recalibration with cross-track and along-track factors.
    
    Args:
        means: List of predicted means
        covariances: List of covariance matrices
        truths: List of true positions
        headings_psi: List of heading angles in radians
        num_bins: Number of confidence level bins
        a_range: Range of correction factors to search (default: np.linspace(0.5, 3.0, 10))
        calibration_confidence_levels: Confidence levels for calibration plots (default: np.linspace(0.1, 0.99, 20))
        
    Returns:
        Tuple of (corrected_covariances, optimization_results)
    """
    if a_range is None:
        a_range = np.linspace(0.5, 3.0, 10)
    
    if calibration_confidence_levels is None:
        calibration_confidence_levels = np.linspace(0.1, 0.99, 20)
    
    print(f"Starting recalibration with {len(means)} timesteps...")
    print(f"Using {len(calibration_confidence_levels)} confidence levels for calibration plots")
    
    # Step 1: Calculate initial confidence for every point
    print("Calculating initial confidence levels...")
    initial_confidences = []
    for mean, cov, truth in zip(means, covariances, truths):
        conf = get_confidence_for_point(mean, cov, truth)
        initial_confidences.append(conf)
    
    # Step 2: Bin the data by confidence level
    print(f"Binning data into {num_bins} bins...")
    bins = bin_data_by_confidence(means, covariances, truths, num_bins)
    
    # Step 3: Per-bin optimization
    print("Optimizing correction factors per bin...")
    optimal_factors_per_bin = {}
    
    for bin_index, indices in bins.items():
        if not indices:
            continue
        
        target_confidence = bin_index / num_bins + 0.5 / num_bins  # Center of bin
        
        # Get data subset for this bin
        bin_means = [means[i] for i in indices]
        bin_covs = [covariances[i] for i in indices]
        bin_truths = [truths[i] for i in indices]
        bin_psis = [headings_psi[i] for i in indices]
        
        # Optimize for this bin
        best_params = optimize_bin_correction(
            bin_means, bin_covs, bin_truths, bin_psis, target_confidence, a_range
        )
        
        optimal_factors_per_bin[bin_index] = best_params
        print(f"Bin {bin_index/num_bins:.1f}-{(bin_index+1)/num_bins:.1f}: "
              f"Optimal factors a_at={best_params['a_at']:.3f}, a_ct={best_params['a_ct']:.3f}")
    
    # Step 4: Apply the full, hybrid correction
    print("Applying hybrid correction to all timesteps...")
    final_corrected_covs = []
    
    for i in range(len(covariances)):
        conf = initial_confidences[i]
        bin_index = int(conf * num_bins)
        if bin_index >= num_bins:
            bin_index = num_bins - 1
        
        if bin_index in optimal_factors_per_bin:
            factors = optimal_factors_per_bin[bin_index]
            a_at, a_ct = factors['a_at'], factors['a_ct']
            corrected_cov = correct_covariance(covariances[i], headings_psi[i], a_at, a_ct)
            final_corrected_covs.append(corrected_cov)
        else:
            # Fallback for empty bins
            final_corrected_covs.append(covariances[i])
    
    # Step 5: Prepare results
    optimization_results = {
        'initial_confidences': initial_confidences,
        'bins': bins,
        'optimal_factors_per_bin': optimal_factors_per_bin,
        'num_bins': num_bins,
        'a_range': a_range.tolist(),
        'calibration_confidence_levels': calibration_confidence_levels.tolist()
    }
    
    print("Hybrid recalibration complete!")
    return final_corrected_covs, optimization_results


def apply_hybrid_recalibration_from_results(
    means: List[np.ndarray],
    covariances: List[np.ndarray],
    truths: List[np.ndarray],
    headings_psi: List[float],
    optimization_results: Dict,
) -> List[np.ndarray]:
    """
    Apply (a_at, a_ct) factors learned by hybrid_recalibrate on *other* data.

    Each point is assigned a bin using its *original* covariance and truth
    (same rule as hybrid_recalibrate Step 4), then scaled with that bin's factors.
    """
    num_bins = int(optimization_results["num_bins"])
    optimal_factors_per_bin = optimization_results["optimal_factors_per_bin"]

    initial_confidences: List[float] = []
    for mean, cov, truth in zip(means, covariances, truths):
        initial_confidences.append(float(get_confidence_for_point(mean, cov, truth)))

    final_corrected_covs: List[np.ndarray] = []
    for i in range(len(covariances)):
        conf = initial_confidences[i]
        bin_index = int(conf * num_bins)
        if bin_index >= num_bins:
            bin_index = num_bins - 1

        if bin_index in optimal_factors_per_bin:
            factors = optimal_factors_per_bin[bin_index]
            a_at, a_ct = factors["a_at"], factors["a_ct"]
            corrected_cov = correct_covariance(covariances[i], headings_psi[i], a_at, a_ct)
            final_corrected_covs.append(corrected_cov)
        else:
            final_corrected_covs.append(covariances[i])

    return final_corrected_covs


def create_calibration_comparison_plot(original_data: Dict,
                                     corrected_data: Dict,
                                     output_path: str = None) -> plt.Figure:
    """
    Create a comparison plot showing original vs corrected calibration.
    
    Args:
        original_data: Original calibration results
        corrected_data: Corrected calibration results
        output_path: Path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Plot original calibration
    ax.scatter(original_data['confidence_levels'], 
               original_data['actual_coverage'], 
               alpha=0.7, s=50, color='red', 
               label='Original', marker='o')
    
    # Plot corrected calibration
    ax.scatter(corrected_data['confidence_levels'], 
               corrected_data['actual_coverage'], 
               alpha=0.7, s=50, color='blue', 
               label='Corrected', marker='s')
    
    # Add perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Perfect Calibration')
    
    # Labels and formatting
    ax.set_xlabel('α_model (Predicted Confidence)', fontsize=12)
    ax.set_ylabel('α_true (Actual Coverage)', fontsize=12)
    ax.set_title('Calibration Comparison: Original vs Corrected', fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Add calibration errors
    orig_error = np.mean(np.abs(np.array(original_data['actual_coverage']) - np.array(original_data['confidence_levels'])))
    corr_error = np.mean(np.abs(np.array(corrected_data['actual_coverage']) - np.array(corrected_data['confidence_levels'])))
    
    ax.text(0.05, 0.95, f'Original Error: {orig_error:.3f}', 
            transform=ax.transAxes, fontsize=10, color='red',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.text(0.05, 0.90, f'Corrected Error: {corr_error:.3f}', 
            transform=ax.transAxes, fontsize=10, color='blue',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {output_path}")
    
    return fig


def test_rotation_correction():
    """
    Test the rotation correction functionality.
    """
    print("Testing rotation correction...")
    
    # Test rotation matrix properties
    angle = np.pi / 4
    R = rotation_matrix(angle)
    
    # Should be orthogonal (R^T * R = I)
    assert np.allclose(R.T @ R, np.eye(2)), "Rotation matrix should be orthogonal"
    
    # Determinant should be 1
    assert np.allclose(np.linalg.det(R), 1.0), "Rotation matrix determinant should be 1"
    
    # Test covariance correction
    cov = np.array([[4.0, 1.0], [1.0, 9.0]])
    heading = np.pi / 6
    corrected = correct_covariance(cov, heading, 1.5, 0.8)
    
    # Should remain symmetric
    assert np.allclose(corrected, corrected.T), "Corrected covariance should be symmetric"
    
    # Should remain positive definite
    eigenvals = np.linalg.eigvals(corrected)
    assert np.all(eigenvals > 0), "Corrected covariance should be positive definite"
    
    print("✅ Rotation correction tests passed!")


if __name__ == "__main__":
    # Run unit tests
    print("Running recalibration unit tests...")
    test_rotation_correction()
    
    print("\nRecalibration module loaded successfully!")
    print("Use hybrid_recalibrate() to apply per-bin calibration correction.")
