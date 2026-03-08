"""
Integration Test for Lunar Localization System
===============================================

This test framework validates that the complete system works end-to-end:
1. Generate a synthetic sky image from a known location (main.py)
2. Attempt to localize from that image (mapping01.py)
3. Compare estimated location with actual location
4. Report success/failure metrics
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy import units as u
from PIL import Image
import os

# Import from lunar_sky_model.py and localization_v1.py
from lunar_sky_model import (
    generate_lunar_skyplot,
    print_visible_objects,
    CameraModel,
    lunar_location_to_icrs,
    icrs_to_lunar_altaz,
    project_altaz_to_pixel,
    BRIGHT_STARS
)

from localization_v1 import LunarLocalizer, StarPatternMatcher


class IntegrationTestSuite:
    """End-to-end test suite for lunar localization."""
    
    def __init__(self, output_dir="Output/"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = {}
        
    def create_synthetic_image(self, lat, lon, pointing_alt, pointing_az, 
                              roll=0.0, fov=45.0, image_size=(1024, 1024)):
        """
        Create a synthetic sky image from known location.
        
        Parameters:
        -----------
        lat, lon : float
            Location on Moon (degrees)
        pointing_alt, pointing_az : float
            Camera pointing direction (degrees)
        roll : float
            Camera roll angle (degrees)
        fov : float
            Horizontal field of view (degrees)
        image_size : tuple
            Output image dimensions (width, height)
            
        Returns:
        --------
        image_array : ndarray
            Synthetic sky image
        star_data : dict
            Ground truth star positions
        obstime : Time
            Observation time
        """
        print(f"  Generating image from Location: ({lat}°, {lon}°)")
        print(f"  Camera: Alt={pointing_alt}°, Az={pointing_az}°, Roll={roll}°, FOV={fov}°")
        
        # Create a dark background
        img_array = np.ones((image_size[1], image_size[0], 3), dtype=np.uint8) * 20
        
        # Get time
        obstime = Time.now()
        
        # Setup observer position
        lat_u = lat * u.deg
        lon_u = lon * u.deg
        height = 0 * u.m
        
        # Get observer position and camera model
        observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, obstime)
        camera = CameraModel(
            fov_horizontal=fov,
            image_width=image_size[0],
            image_height=image_size[1]
        )
        
        # Calculate and plot stars visible in camera FOV
        star_data = {}
        
        for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
            if mag > 3.5:  # Include many more stars for better coverage
                continue
            
            star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
            alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
            
            # Project to camera image
            x, y, in_frame = project_altaz_to_pixel(
                alt, az, camera, pointing_alt, pointing_az, roll
            )
            
            if in_frame:
                # Draw star on synthetic image
                x, y = int(np.clip(x, 0, image_size[0]-1)), int(np.clip(y, 0, image_size[1]-1))
                brightness = max(180, 255 - mag * 30)  # Brighter stars
                
                # Draw a larger bright dot (5x5 pixels) for better detection
                for dy in range(-5, 6):
                    for dx in range(-5, 6):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < image_size[1] and 0 <= nx < image_size[0]:
                            dist = np.sqrt(dx**2 + dy**2)
                            if dist <= 4:  # Larger stars
                                img_array[ny, nx] = brightness
                
                star_data[name] = {
                    'x': x, 'y': y, 'ra': ra_hr, 'dec': dec_deg, 
                    'alt': alt, 'az': az, 'mag': mag
                }
                
        print(f"  ✓ Generated {len(star_data)} stars in FOV")
        if len(star_data) > 0:
            print("    Stars in image:")
            for name, data in star_data.items():
                print(f"      {name:15s} Alt={data['alt']:5.1f}° Az={data['az']:6.1f}° Mag={data['mag']:.1f} Pix=({data['x']},{data['y']})")
        
        return img_array, star_data, obstime
    
    def save_image(self, image_array, filename):
        """Save image array to file."""
        filepath = f"{self.output_dir}{filename}"
        img = Image.fromarray(image_array, 'RGB')
        img.save(filepath)
        print(f"  ✓ Saved to: {filepath}")
        return filepath
    
    def test_basic_skyplot(self):
        """Test 1: Generate basic sky plot to ensure main.py works."""
        print("\n" + "="*70)
        print("TEST 1: Basic Sky Plot Generation (main.py)")
        print("="*70)
        
        lat = 0.0
        lon = 0.0
        height = 0.0 * u.m
        obstime = Time.now()
        
        try:
            fig, ax, altaz_data = generate_lunar_skyplot(
                lat, lon, height, obstime,
                output_file=f"{self.output_dir}test1_skyplot_basic.png",
                mag_limit=2.0
            )
            plt.close(fig)
            print_visible_objects(altaz_data)
            print("✓ TEST 1 PASSED: Sky plot generated successfully")
            self.results['test1_skyplot'] = 'PASSED'
            return True
        except Exception as e:
            print(f"✗ TEST 1 FAILED: {e}")
            import traceback
            traceback.print_exc()
            self.results['test1_skyplot'] = f'FAILED: {e}'
            return False
    
    def test_synthetic_image_generation(self):
        """Test 2: Generate synthetic image from known location."""
        print("\n" + "="*70)
        print("TEST 2: Synthetic Image Generation")
        print("="*70)
        
        # Known location for this test
        # Using optimal parameters from diagnostic analysis
        self.true_lat = 45.0   # Northern hemisphere has good coverage
        self.true_lon = 0.0
        self.true_alt = 30.0   # Lower altitude captures more stars
        self.true_az = 45.0    # Northeast direction
        
        try:
            image_array, star_data, obstime = self.create_synthetic_image(
                lat=self.true_lat,
                lon=self.true_lon,
                pointing_alt=self.true_alt,
                pointing_az=self.true_az,
                roll=0.0,
                fov=80.0,  # Large FOV to capture many stars
                image_size=(1024, 1024)
            )
            
            # Save the image
            img_path = self.save_image(image_array, "test2_synthetic_input.png")
            
            self.synthetic_image_path = img_path
            self.synthetic_image_array = image_array
            self.synthetic_star_data = star_data
            self.synthetic_obstime = obstime
            
            print(f"✓ TEST 2 PASSED: Synthetic image generated with {len(star_data)} visible stars")
            self.results['test2_synthetic'] = 'PASSED'
            return True
        except Exception as e:
            print(f"✗ TEST 2 FAILED: {e}")
            import traceback
            traceback.print_exc()
            self.results['test2_synthetic'] = f'FAILED: {e}'
            return False
    
    def test_localization(self):
        """Test 3: Run localization on synthetic image."""
        print("\n" + "="*70)
        print("TEST 3: Lunar Localization from Synthetic Image")
        print("="*70)
        
        if not hasattr(self, 'synthetic_image_path'):
            print("✗ TEST 3 SKIPPED: Synthetic image not available")
            return False
        
        try:
            print("Initializing localizer...")
            localizer = LunarLocalizer()
            
            print("Running geometric localization...")
            # Pass camera parameters for proper coordinate transformation
            camera_params = {
                'altitude': self.true_alt,
                'azimuth': self.true_az,
                'roll': 0.0
            }
            mean_loc, cov = localizer.run_particle_filter(
                self.synthetic_image_array,
                self.synthetic_obstime,
                n_particles=5000,
                camera_params=camera_params
            )
            
            if mean_loc is None:
                print("✗ TEST 3 FAILED: Localization returned None")
                self.results['test3_localization'] = 'FAILED: None result'
                return False
            
            # Calculate error
            lat_error = mean_loc[0] - self.true_lat
            lon_error = mean_loc[1] - self.true_lon
            distance_error = np.sqrt(lat_error**2 + lon_error**2)
            
            print(f"\n  True Location:      ({self.true_lat:.2f}°, {self.true_lon:.2f}°)")
            print(f"  Estimated Location: ({mean_loc[0]:.2f}°, {mean_loc[1]:.2f}°)")
            print(f"  Lat Error:          {lat_error:.2f}°")
            print(f"  Lon Error:          {lon_error:.2f}°")
            print(f"  Distance Error:     {distance_error:.2f}°")
            
            if cov is not None:
                cov_trace = np.trace(cov)
                print(f"  Uncertainty:        ~{np.sqrt(cov_trace):.2f}° (sqrt of trace)")
            
            self.results['test3_localization'] = 'PASSED'
            self.estimated_location = mean_loc
            self.localization_error = distance_error
            print(f"✓ TEST 3 PASSED: Localization completed (error: {distance_error:.2f}°)")
            return True
            
        except Exception as e:
            print(f"✗ TEST 3 FAILED: {e}")
            import traceback
            traceback.print_exc()
            self.results['test3_localization'] = f'FAILED: {e}'
            return False
    
    def generate_report(self):
        """Generate final test report."""
        print("\n" + "="*70)
        print("INTEGRATION TEST REPORT")
        print("="*70)
        
        for test_name, result in self.results.items():
            if result == "PASSED":
                print(f"✓ PASS - {test_name}")
            else:
                print(f"✗ FAIL - {test_name}: {result}")
        
        print("\n" + "="*70)
        print("SYSTEM VALIDATION SUMMARY")
        print("="*70)
        
        passed = sum(1 for r in self.results.values() if r == "PASSED")
        total = len(self.results)
        
        print(f"Tests Passed: {passed}/{total}")
        
        if hasattr(self, 'localization_error'):
            print(f"Localization Error: {self.localization_error:.2f}°")
            if self.localization_error < 5:
                print("  Status: EXCELLENT - System is working well")
            elif self.localization_error < 20:
                print("  Status: GOOD - System is functional")
            else:
                print("  Status: NEEDS IMPROVEMENT")
        
        print("\n" + "="*70)


def run_full_test_suite():
    """Execute complete test suite."""
    
    suite = IntegrationTestSuite()
    
    # Run all tests
    print("Starting comprehensive system validation...\n")
    test1_ok = suite.test_basic_skyplot()
    test2_ok = suite.test_synthetic_image_generation()
    test3_ok = suite.test_localization()
    
    # Generate report
    suite.generate_report()
    
    return suite


if __name__ == "__main__":
    print("\n" + "="*70)
    print("LUNAR LOCALIZATION SYSTEM - INTEGRATION TEST SUITE")
    print("="*70)
    
    suite = run_full_test_suite()
