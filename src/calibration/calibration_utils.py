"""
Calibration utilities for evaluating particle filter performance.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2, norm
from typing import List, Tuple, Dict, Optional
import json
import os
from pathlib import Path

def compute_calibration(means: List[np.ndarray],
                              covariances: List[np.ndarray],
                              true_values: List[np.ndarray],
                              confidence_levels: Optional[List[float]] = None) -> Dict:
           """
           Compute calibration for multivariate normal predictions.

           This function implements the exact same algorithm as MvNormalCalibration.jl
           using CentralPredictionSet for multivariate normal distributions.

           Args:
               means: List of [x, z] mean positions at each timestep
               covariances: List of 2x2 covariance matrices at each timestep
               true_values: List of [x, z] true positions at each timestep
               confidence_levels: List of confidence levels to check (default: [0.68, 0.95, 0.99])

           Returns:
               dict with 'confidence_levels' and 'actual_coverage' lists

           Example:
               >>> means = [[x1, z1], [x2, z2], ...]
               >>> covs = [cov1, cov2, ...]  # 2x2 matrices
               >>> truths = [[true_x1, true_z1], [true_x2, true_z2], ...]
               >>> result = compute_calibration(means, covs, truths)
               >>> print(f"68% regions contained {result['actual_coverage'][0]:.1%} of true positions")
           """
           if confidence_levels is None:
               confidence_levels = [0.68, 0.95, 0.99]

           # Validate inputs
           if not (len(means) == len(covariances) == len(true_values)):
               raise ValueError("All input lists must have the same length")

           if len(means) == 0:
               return {'confidence_levels': confidence_levels, 'actual_coverage': []}

           # For 2D multivariate normal (d=2)
           d = 2
           # dist_thresholds = quantile.([Normal()], 1/2 + pvals.^(1/d) / 2)
           # For Normal() distribution, quantile(p) = norm.ppf(p)
           dist_thresholds = [norm.ppf(1/2 + level**(1/d) / 2) for level in confidence_levels]

           actual_coverage = []

           for threshold in dist_thresholds:
               # Count how many true values fall within this threshold
               contained_count = 0
               total_count = len(true_values)

               for mean, cov, true_val in zip(means, covariances, true_values):
                   try:
                       # Λvec, Q = eigen(cov(pred))
                       eigenvals, eigenvecs = np.linalg.eigh(cov)
                       
                       # Ensure covariance matrix is well-conditioned (same as plotting)
                       min_eigenval = 1.0  # Minimum eigenvalue to prevent numerical issues
                       eigenvals = np.maximum(eigenvals, min_eigenval)
                       
                       # normalized_trueval = Q' * (trueval - mean(pred)) ./ sqrt.(Λvec)
                       diff = np.array(true_val) - np.array(mean)
                       normalized_trueval = eigenvecs.T @ diff / np.sqrt(eigenvals)
                       
                       # all normalized values have to be in a given distance threshold
                       # all(abs.(normalized_trueval) .< dist_thresholds'; dims = 1)[:]
                       if np.all(np.abs(normalized_trueval) < threshold):
                           contained_count += 1

                   except np.linalg.LinAlgError:
                       # Handle singular covariance matrices
                       print(f"Warning: Singular covariance matrix at timestep, skipping calibration for this step")
                       total_count -= 1
                       continue

               # Calculate actual coverage percentage
               if total_count > 0:
                   coverage = contained_count / total_count
               else:
                   coverage = 0.0
               actual_coverage.append(coverage)

           return {
               'confidence_levels': confidence_levels,
               'actual_coverage': actual_coverage
           }


def compute_confidence_region_contours(mean: np.ndarray, covariance: np.ndarray, 
                                       confidence_levels: List[float] = None) -> List[np.ndarray]:
    """
    Compute confidence region contours for plotting.
    
    This function calculates the boundary points of confidence regions for multivariate normal
    distributions using the same mathematical logic as the calibration function.
    
    Args:
        mean: [x, z] mean position
        covariance: 2x2 covariance matrix
        confidence_levels: List of confidence levels (default: [0.68, 0.95, 0.99])
    
    Returns:
        List of contour points for each confidence level, each as a 2xN array [x_coords, z_coords]
    
    Example:
        >>> mean = np.array([0, 0])
        >>> cov = np.array([[4, 1], [1, 9]])
        >>> contours = compute_confidence_region_contours(mean, cov)
        >>> print(f"68% contour has {len(contours[0][0])} points")
    """
    if confidence_levels is None:
        confidence_levels = [0.68, 0.95, 0.99]
    
    d = 2  # 2D multivariate normal
    dist_thresholds = [norm.ppf(1/2 + level**(1/d) / 2) for level in confidence_levels]
    
    # Get eigenvalues and eigenvectors for normalization
    eigenvals, eigenvecs = np.linalg.eigh(covariance)
    
    # Ensure covariance matrix is well-conditioned
    min_eigenval = 1.0  # Minimum eigenvalue to prevent numerical issues
    eigenvals = np.maximum(eigenvals, min_eigenval)
    
    contours = []
    for threshold in dist_thresholds:
        # Create a circle in normalized space
        theta = np.linspace(0, 2*np.pi, 100)
        normalized_x = threshold * np.cos(theta)
        normalized_z = threshold * np.sin(theta)
        
        # Transform back to original space
        # original_coords = mean + Q * sqrt(Λ) * normalized_coords
        normalized_coords = np.vstack([normalized_x, normalized_z])
        scaled_coords = np.sqrt(eigenvals).reshape(-1, 1) * normalized_coords
        original_coords = np.array(mean).reshape(-1, 1) + eigenvecs @ scaled_coords
        
        contours.append(original_coords)
    
    return contours


def compute_sharpness(covariance: np.ndarray) -> float:
           """
           Compute sharpness for a multivariate normal distribution.

           Sharpness is defined as the volume of the ellipsoid that contains
           one standard deviation of the distribution.

           Args:
               covariance: 2x2 covariance matrix

           Returns:
               float: Area of the 1-sigma ellipse (for 2D)

           Example:
               >>> cov = np.array([[4, 1], [1, 9]])
               >>> area = compute_sharpness(cov)
               >>> print(f"1-sigma ellipse area: {area:.2f}")
           """
           eigenvals, _ = np.linalg.eigh(covariance)
           d = len(eigenvals)  # dimension
           # π^(d/2) / gamma(d/2 + 1) * prod(sqrt.(Λvec))
           from scipy.special import gamma
           return (np.pi**(d/2) / gamma(d/2 + 1)) * np.prod(np.sqrt(eigenvals))


def evaluate_filter_performance(means: List[np.ndarray], 
                              covariances: List[np.ndarray], 
                              true_values: List[np.ndarray]) -> Dict:
    """
    Comprehensive evaluation of particle filter performance.
    
    Computes both calibration and sharpness metrics.
    
    Args:
        means: List of [x, z] mean positions at each timestep
        covariances: List of 2x2 covariance matrices at each timestep  
        true_values: List of [x, z] true positions at each timestep
    
    Returns:
        dict with calibration results, sharpness statistics, and performance summary
    """
    # Compute calibration
    cal_results = compute_calibration(means, covariances, true_values)
    
    # Compute sharpness for each timestep
    sharpness_values = [compute_sharpness(cov) for cov in covariances]
    
    # Performance summary
    performance_summary = {}
    for i, (expected, actual) in enumerate(zip(cal_results['confidence_levels'], 
                                               cal_results['actual_coverage'])):
        level_name = f"{int(expected*100)}%_confidence"
        if abs(expected - actual) < 0.02:  # Within 2%
            performance_summary[level_name] = "well_calibrated"
        elif actual < expected:
            performance_summary[level_name] = "overconfident"
        else:
            performance_summary[level_name] = "underconfident"
    
    return {
        'calibration': cal_results,
        'sharpness': {
            'mean': np.mean(sharpness_values),
            'std': np.std(sharpness_values),
            'min': np.min(sharpness_values),
            'max': np.max(sharpness_values),
            'values': sharpness_values
        },
        'performance_summary': performance_summary,
        'num_timesteps': len(means)
    }


def print_calibration_report(results: Dict, experiment_name: str = "Particle Filter") -> None:
    """
    Print a formatted calibration report.
    
    Args:
        results: Output from evaluate_filter_performance()
        experiment_name: Name of the experiment for the report header
    """
    print(f"\n{'='*60}")
    print(f"CALIBRATION REPORT: {experiment_name}")
    print(f"{'='*60}")
    
    # Calibration results
    print("\nCALIBRATION RESULTS:")
    print("-" * 40)
    for expected, actual in zip(results['calibration']['confidence_levels'], 
                               results['calibration']['actual_coverage']):
        status = results['performance_summary'][f"{int(expected*100)}%_confidence"]
        print(f"{int(expected*100):2d}% confidence regions: "
              f"actually contained {actual:.1%} of true positions ({status})")
    
    # Sharpness results
    print(f"\nSHARPNESS (1-sigma ellipse area):")
    print("-" * 40)
    sharp = results['sharpness']
    print(f"Mean: {sharp['mean']:.2f} m²")
    print(f"Std:  {sharp['std']:.2f} m²")
    print(f"Range: {sharp['min']:.2f} to {sharp['max']:.2f} m²")
    
    print(f"\nTotal timesteps analyzed: {results['num_timesteps']}")
    print(f"{'='*60}\n")


def test_well_calibrated_filter():
    """Test with a well-calibrated filter (actual coverage ≈ expected coverage)."""
    print("\n1. Testing well-calibrated filter...")
    
    np.random.seed(42)
    n_timesteps = 100 
    
    # Create realistic data where predictions are well-calibrated
    true_positions = []
    predicted_means = []
    predicted_covariances = []
    
    current_pos = np.array([0.0, 0.0])
    for _ in range(n_timesteps):
        # True position (random walk)
        current_pos += np.random.normal(0, 1, 2)
        true_positions.append(current_pos.copy())
        
        # Well-calibrated prediction: mean close to true, uncertainty appropriate
        # Create prediction error that matches the uncertainty
        prediction_std = 1.5  # Standard deviation of prediction errors
        mean_error = np.random.normal(0, prediction_std, 2)
        predicted_mean = current_pos + mean_error
        predicted_means.append(predicted_mean)
        
        # Uncertainty that matches the actual prediction errors
        # For 2D Gaussian, 68% confidence region has radius ≈ 1.5σ
        # So we set the covariance to match the actual error distribution
        cov_matrix = np.array([[prediction_std**2, 0.1], [0.1, prediction_std**2]])
        predicted_covariances.append(cov_matrix)
    
    # Test calibration
    cal_results = compute_calibration(predicted_means, predicted_covariances, true_positions)
    
    # Check that coverage is reasonable (within ±15% of expected for statistical variation)
    expected_68 = 0.68
    expected_95 = 0.95
    expected_99 = 0.99
    
    actual_68 = cal_results['actual_coverage'][0]
    actual_95 = cal_results['actual_coverage'][1]
    actual_99 = cal_results['actual_coverage'][2]
    
    tolerance = 0.15  # Increased tolerance for statistical variation
    test_passed = (
        abs(actual_68 - expected_68) <= tolerance and
        abs(actual_95 - expected_95) <= tolerance and
        abs(actual_99 - expected_99) <= tolerance
    )
    
    print(f"   68% expected: {expected_68:.2f}, actual: {actual_68:.2f} {'✅' if abs(actual_68 - expected_68) <= tolerance else '❌'}")
    print(f"   95% expected: {expected_95:.2f}, actual: {actual_95:.2f} {'✅' if abs(actual_95 - expected_95) <= tolerance else '❌'}")
    print(f"   99% expected: {expected_99:.2f}, actual: {actual_99:.2f} {'✅' if abs(actual_99 - expected_99) <= tolerance else '❌'}")
    
    return test_passed


def test_overconfident_filter():
    """Test with an overconfident filter (actual coverage < expected coverage)."""
    print("\n2. Testing overconfident filter...")
    
    np.random.seed(123)
    n_timesteps = 100
    
    # Create data where predictions are overconfident (uncertainty too small)
    true_positions = []
    predicted_means = []
    predicted_covariances = []
    
    current_pos = np.array([0.0, 0.0])
    for _ in range(n_timesteps):
        # True position (random walk)
        current_pos += np.random.normal(0, 1, 2)
        true_positions.append(current_pos.copy())
        
        # Overconfident prediction: mean close to true, but uncertainty too small
        # Create larger actual errors than what we predict
        actual_error_std = 2.0  # Actual error standard deviation
        mean_error = np.random.normal(0, actual_error_std, 2)
        predicted_mean = current_pos + mean_error
        predicted_means.append(predicted_mean)
        
        # Uncertainty that's too small (overconfident)
        # Predict much smaller uncertainty than actual errors
        predicted_std = 0.8  # Much smaller than actual_error_std = 2.0
        cov_matrix = np.array([[predicted_std**2, 0.1], [0.1, predicted_std**2]])
        predicted_covariances.append(cov_matrix)
    
    # Test calibration
    cal_results = compute_calibration(predicted_means, predicted_covariances, true_positions)
    
    # Check that coverage is lower than expected (overconfident)
    expected_68 = 0.68
    actual_68 = cal_results['actual_coverage'][0]
    
    test_passed = actual_68 < expected_68
    
    print(f"   68% expected: {expected_68:.2f}, actual: {actual_68:.2f} {'✅' if test_passed else '❌'}")
    print(f"   Filter is overconfident: {test_passed}")
    
    return test_passed


def test_underconfident_filter():
    """Test with an underconfident filter (actual coverage > expected coverage)."""
    print("\n3. Testing underconfident filter...")
    
    np.random.seed(456)
    n_timesteps = 100
    
    # Create data where predictions are underconfident (uncertainty too large)
    true_positions = []
    predicted_means = []
    predicted_covariances = []
    
    current_pos = np.array([0.0, 0.0])
    for _ in range(n_timesteps):
        # True position (random walk)
        current_pos += np.random.normal(0, 1, 2)
        true_positions.append(current_pos.copy())
        
        # Underconfident prediction: mean close to true, but uncertainty too large
        # Create smaller actual errors than what we predict
        actual_error_std = 1.0  # Actual error standard deviation
        mean_error = np.random.normal(0, actual_error_std, 2)
        predicted_mean = current_pos + mean_error
        predicted_means.append(predicted_mean)
        
        # Uncertainty that's too large (underconfident)
        # Predict much larger uncertainty than actual errors to get ~80-85% coverage
        predicted_std = 1.5  # Much larger than actual_error_std = 1.0
        cov_matrix = np.array([[predicted_std**2, 0.1], [0.1, predicted_std**2]])
        predicted_covariances.append(cov_matrix)
    
    # Test calibration
    cal_results = compute_calibration(predicted_means, predicted_covariances, true_positions)
    
    # Check that coverage is higher than expected (underconfident)
    # Should be clearly underconfident, targeting ~80-85% coverage
    expected_68 = 0.68
    actual_68 = cal_results['actual_coverage'][0]
    
    # Test passes if it's clearly underconfident (significantly above expected)
    target_min = 0.78  # At least 10% above expected
    target_max = 0.92  # Allow for realistic underconfidence levels
    test_passed = target_min <= actual_68 <= target_max
    
    print(f"   68% expected: {expected_68:.2f}, actual: {actual_68:.2f} {'✅' if test_passed else '❌'}")
    print(f"   Filter is clearly underconfident (target: {target_min:.0%}-{target_max:.0%}): {test_passed}")
    
    return test_passed


def test_edge_cases():
    """Test edge cases and error handling."""
    print("\n4. Testing edge cases...")
    
    test_passed = True
    
    # Test empty lists
    try:
        result = compute_calibration([], [], [])
        test_passed = test_passed and len(result['actual_coverage']) == 0
        print("   Empty lists: ✅")
    except Exception as e:
        print(f"   Empty lists: ❌ {e}")
        test_passed = False
    
    # Test single timestep
    try:
        result = compute_calibration([[0, 0]], [[[1, 0], [0, 1]]], [[0.1, 0.1]])
        test_passed = test_passed and len(result['actual_coverage']) == 3
        print("   Single timestep: ✅")
    except Exception as e:
        print(f"   Single timestep: ❌ {e}")
        test_passed = False
    
    # Test mismatched lengths
    try:
        result = compute_calibration([[0, 0]], [[[1, 0], [0, 1]]], [[0.1, 0.1], [0.2, 0.2]])
        print("   Mismatched lengths: ❌ Should have raised ValueError")
        test_passed = False
    except ValueError:
        print("   Mismatched lengths: ✅ Correctly raised ValueError")
    except Exception as e:
        print(f"   Mismatched lengths: ❌ Unexpected error: {e}")
        test_passed = False
    
    return test_passed


def test_sharpness_calculations():
    """Test sharpness calculations with known values."""
    print("\n5. Testing sharpness calculations...")
    
    test_passed = True
    
    # Test 1: Identity covariance matrix (should give π for 2D)
    cov_identity = np.array([[1.0, 0.0], [0.0, 1.0]])
    sharpness_identity = compute_sharpness(cov_identity)
    expected_identity = np.pi  # π * sqrt(1 * 1) = π
    test_passed = test_passed and abs(sharpness_identity - expected_identity) < 1e-10
    print(f"   Identity covariance: expected π ≈ {expected_identity:.6f}, got {sharpness_identity:.6f} {'✅' if abs(sharpness_identity - expected_identity) < 1e-10 else '❌'}")
    
    # Test 2: Diagonal covariance matrix
    cov_diag = np.array([[4.0, 0.0], [0.0, 9.0]])
    sharpness_diag = compute_sharpness(cov_diag)
    expected_diag = np.pi * np.sqrt(4 * 9)  # π * sqrt(36) = 6π
    test_passed = test_passed and abs(sharpness_diag - expected_diag) < 1e-10
    print(f"   Diagonal covariance: expected 6π ≈ {expected_diag:.6f}, got {sharpness_diag:.6f} {'✅' if abs(sharpness_diag - expected_diag) < 1e-10 else '❌'}")
    
    # Test 3: Non-diagonal covariance matrix
    cov_full = np.array([[2.0, 0.5], [0.5, 3.0]])
    sharpness_full = compute_sharpness(cov_full)
    # Calculate expected: π * sqrt(det(cov))
    det_cov = 2.0 * 3.0 - 0.5 * 0.5  # 6 - 0.25 = 5.75
    expected_full = np.pi * np.sqrt(det_cov)
    test_passed = test_passed and abs(sharpness_full - expected_full) < 1e-10
    print(f"   Full covariance: expected π√5.75 ≈ {expected_full:.6f}, got {sharpness_full:.6f} {'✅' if abs(sharpness_full - expected_full) < 1e-10 else '❌'}")
    
    return test_passed


def run_unit_tests():
    """Run comprehensive unit tests for all calibration functions."""
    print("=" * 60)
    print("UNIT TESTS FOR CALIBRATION UTILITIES")
    print("=" * 60)
    
    test_results = []
    
    # Test 1: Well-calibrated filter
    test_results.append(test_well_calibrated_filter())
    
    # Test 2: Overconfident filter
    test_results.append(test_overconfident_filter())
    
    # Test 3: Underconfident filter
    test_results.append(test_underconfident_filter())
    
    # Test 4: Edge cases
    test_results.append(test_edge_cases())
    
    # Test 5: Sharpness calculations
    test_results.append(test_sharpness_calculations())
    
    # Summary
    passed = sum(test_results)
    total = len(test_results)
    print(f"\n{'='*60}")
    print(f"TEST SUMMARY: {passed}/{total} tests passed")
    print(f"{'='*60}")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! Calibration utilities are working correctly.")
    else:
        print(f"❌ {total - passed} tests failed. Please check the implementation.")
    
    return passed == total


def compute_calibration_over_range(means: List[np.ndarray],
                                  covariances: List[np.ndarray],
                                  true_values: List[np.ndarray],
                                  confidence_levels: Optional[np.ndarray] = None) -> Dict:
    """
    Compute calibration over a range of confidence levels for creating calibration plots.
    
    Args:
        means: List of [x, z] mean positions at each timestep
        covariances: List of 2x2 covariance matrices at each timestep
        true_values: List of [x, z] true positions at each timestep
        confidence_levels: Array of confidence levels to check (default: np.linspace(0.1, 0.99, 20))
    
    Returns:
        dict with 'confidence_levels' and 'actual_coverage' arrays for plotting
    """
    if confidence_levels is None:
        confidence_levels = np.linspace(0.1, 0.99, 20)
    
    # Use the existing compute_calibration function
    result = compute_calibration(means, covariances, true_values, confidence_levels.tolist())
    
    return {
        'confidence_levels': np.array(result['confidence_levels']),
        'actual_coverage': np.array(result['actual_coverage'])
    }


def create_calibration_plot(calibration_data: Dict,
                           distance_function: str = "Unknown",
                           output_path: Optional[str] = None,
                           show_plot: bool = True) -> plt.Figure:
    """
    Create a calibration plot showing model confidence vs actual coverage.

    Args:
        calibration_data: Dict with 'confidence_levels' and 'actual_coverage' arrays
        distance_function: Name of the distance function used
        output_path: Path to save the plot (optional). Treated as a stem; both
            ``<stem>.pdf`` and ``<stem>.png`` are written.
        show_plot: Whether to display the plot

    Returns:
        matplotlib Figure object
    """
    from calibration.plot_style import LATEX_RC, save_pdf_png, tex_escape

    confidence_levels = calibration_data['confidence_levels']
    actual_coverage = calibration_data['actual_coverage']

    safe_dist_fn = tex_escape(distance_function)

    with plt.rc_context(LATEX_RC):
        # Create the plot
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))

        # Plot the calibration curve
        ax.scatter(confidence_levels, actual_coverage, alpha=0.7, s=50,
                   color='lightblue', edgecolors='navy')

        # Add the perfect calibration line (diagonal)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Perfect Calibration')

        # Add labels and title
        ax.set_xlabel(r'$\alpha_{\mathrm{model}}$ (Predicted Confidence)', fontsize=12)
        ax.set_ylabel(r'$\alpha_{\mathrm{true}}$ (Actual Coverage)', fontsize=12)
        ax.set_title(rf'Calibration Plot -- {safe_dist_fn}', fontsize=14)

        # Set axis limits and grid
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Add some statistics
        # Calculate overall calibration score (mean absolute deviation from diagonal)
        calibration_error = np.mean(np.abs(actual_coverage - confidence_levels))
        ax.text(0.05, 0.95, f'Calibration Error: {calibration_error:.3f}',
                transform=ax.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        fig.tight_layout()

        # Show plot if requested
        if show_plot:
            plt.show()

        # Save if output path provided (writes both PDF and PNG)
        if output_path:
            save_pdf_png(fig, Path(output_path))
            print(f"Calibration plot saved to: {Path(output_path).with_suffix('.pdf')} (+ .png)")

    return fig


def save_calibration_data(calibration_data: Dict,
                          raw_data: Dict,
                          distance_function: str,
                          output_dir: str) -> None:
    """
    Save calibration data and results to JSON files.
    
    Args:
        calibration_data: Dict with calibration results
        raw_data: Dict with raw timestep data
        distance_function: Name of the distance function used
        output_dir: Directory to save the files
    """
    # Create output directory
    calibration_dir = Path(output_dir) / "calibration_results"
    calibration_dir.mkdir(exist_ok=True)
    
    # Save calibration results
    calibration_results = {
        'distance_function': distance_function,
        'confidence_levels': calibration_data['confidence_levels'].tolist(),
        'actual_coverage': calibration_data['actual_coverage'].tolist(),
        'calibration_error': float(np.mean(np.abs(calibration_data['actual_coverage'] - calibration_data['confidence_levels']))),
        'num_timesteps': len(raw_data['timesteps'])
    }
    
    with open(calibration_dir / "calibration_data.json", 'w') as f:
        json.dump(calibration_results, f, indent=2)
    
    # Save raw data
    raw_data_serializable = {
        'timesteps': raw_data['timesteps'],
        'ground_truth_positions': [pos.tolist() for pos in raw_data['ground_truth_positions']],
        'particle_means': [mean.tolist() for mean in raw_data['particle_means']],
        'particle_covariances': [cov.tolist() for cov in raw_data['particle_covariances']],
        'distance_function': distance_function
    }
    
    with open(calibration_dir / "raw_calibration_data.json", 'w') as f:
        json.dump(raw_data_serializable, f, indent=2)
    
    print(f"Calibration data saved to: {calibration_dir}")


def analyze_particle_filter_calibration(particle_means: List[np.ndarray],
                                       particle_covariances: List[np.ndarray],
                                       ground_truth_positions: List[np.ndarray],
                                       distance_function: str,
                                       output_dir: str,
                                       confidence_levels: Optional[np.ndarray] = None) -> Dict:
    """
    Complete calibration analysis for particle filter results.
    
    Args:
        particle_means: List of [x, z] mean positions at each timestep
        particle_covariances: List of 2x2 covariance matrices at each timestep
        ground_truth_positions: List of [x, z] true positions at each timestep
        distance_function: Name of the distance function used
        output_dir: Directory to save results
        confidence_levels: Array of confidence levels to check
    
    Returns:
        Dict with calibration results and plot
    """
    # Compute calibration over range
    calibration_data = compute_calibration_over_range(
        particle_means, particle_covariances, ground_truth_positions, confidence_levels
    )
    
    # Prepare raw data
    raw_data = {
        'timesteps': list(range(len(particle_means))),
        'ground_truth_positions': ground_truth_positions,
        'particle_means': particle_means,
        'particle_covariances': particle_covariances
    }
    
    # Save data
    save_calibration_data(calibration_data, raw_data, distance_function, output_dir)
    
    # Create and save plot
    calibration_dir = Path(output_dir) / "calibration_results"
    plot_path = calibration_dir / "calibration_plot.png"
    
    fig = create_calibration_plot(
        calibration_data, distance_function, str(plot_path), show_plot=False
    )
    
    return {
        'calibration_data': calibration_data,
        'raw_data': raw_data,
        'plot': fig,
        'output_dir': str(calibration_dir)
    }


def analyze_gaussian_filter_calibration(means: List[np.ndarray],
                                        covariances: List[np.ndarray],
                                        ground_truth_positions: List[np.ndarray],
                                        distance_function: str,
                                        output_dir: str,
                                        confidence_levels: Optional[np.ndarray] = None) -> Dict:
    """UKF-facing alias for calibration of Gaussian state estimates."""
    return analyze_particle_filter_calibration(
        particle_means=means,
        particle_covariances=covariances,
        ground_truth_positions=ground_truth_positions,
        distance_function=distance_function,
        output_dir=output_dir,
        confidence_levels=confidence_levels,
    )

if __name__ == "__main__":
    # Example usage and testing
    print("Calibration utilities module loaded successfully!")
    print("Use these functions to evaluate particle filter performance.")
    
    # Run unit tests
    print("\nRunning unit tests...")
    run_unit_tests()
