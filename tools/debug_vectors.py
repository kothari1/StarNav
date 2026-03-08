"""
Debug script to visualize detected star vectors vs expected star vectors.
This helps identify if the coordinate frame transformations are correct.
"""

import numpy as np
from astropy.time import Time
import astropy.units as u
from test_integration import IntegrationTestSuite
from localization_v1 import LunarLocalizer

# Create test suite and generate synthetic image
suite = IntegrationTestSuite()

# Run tests to generate data
print("Generating test data...")
suite.test_basic_skyplot()
suite.test_synthetic_image_generation()

# Initialize localizer
localizer = LunarLocalizer()

# Get camera parameters
camera_params = {
    'altitude': suite.true_alt,
    'azimuth': suite.true_az,
    'roll': 0.0
}

print("\n" + "="*70)
print("DEBUGGING: Star Vector Analysis")
print("="*70)
print(f"True Location: ({suite.true_lat}°, {suite.true_lon}°)")
print(f"Camera: Alt={suite.true_alt}°, Az={suite.true_az}°, Roll=0.0°")
print()

# Extract observed star vectors from synthetic image
print("1. Observed star vectors (detected from image, transformed to ENU):")
obs_vectors = localizer.image_to_vectors(suite.synthetic_image_array, camera_params=camera_params)
for i, vec in enumerate(obs_vectors):
    # Convert to alt/az for readability
    east, north, up = vec
    alt = np.degrees(np.arcsin(up))
    az = np.degrees(np.arctan2(east, north))
    if az < 0:
        az += 360
    print(f"  Star {i+1}: ENU=({east:.3f}, {north:.3f}, {up:.3f}) -> Alt={alt:.1f}°, Az={az:.1f}°")

print()

# Get expected star vectors at true location
print("2. Expected star vectors (catalog stars at true location in ENU):")
exp_vectors = localizer.get_candidate_star_vectors(suite.true_lat, suite.true_lon, suite.synthetic_obstime)
for i, vec in enumerate(exp_vectors[:15]):  # Show first 15
    east, north, up = vec
    alt = np.degrees(np.arcsin(up))
    az = np.degrees(np.arctan2(east, north))
    if az < 0:
        az += 360
    print(f"  Catalog {i+1}: ENU=({east:.3f}, {north:.3f}, {up:.3f}) -> Alt={alt:.1f}°, Az={az:.1f}°")

print()

# Compare: find closest matches
print("3. Matching observed to expected stars:")
from scipy.spatial.distance import cdist
distances = cdist(obs_vectors, exp_vectors[:15], metric='euclidean')
for i, obs_vec in enumerate(obs_vectors):
    closest_idx = np.argmin(distances[i])
    closest_dist = distances[i, closest_idx]
    angular_sep = np.degrees(2 * np.arcsin(closest_dist / 2))
    print(f"  Observed star {i+1} -> Closest is catalog star {closest_idx+1}, "
          f"separation: {angular_sep:.2f}° (Euclidean dist: {closest_dist:.3f})")
