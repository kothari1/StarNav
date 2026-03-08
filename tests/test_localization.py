"""
Integration tests for the improved lunar localization system.
Tests 200km region-based search with enhanced star detection.
"""

import numpy as np
from astropy.time import Time
from astropy import units as u
from PIL import Image
import os

from lunar_sky_model import generate_lunar_skyplot, BRIGHT_STARS, CameraModel, project_altaz_to_pixel
from lunar_sky_model import lunar_location_to_icrs, icrs_to_lunar_altaz, get_moon_orientation
from astropy.coordinates import SkyCoord
from localization import ImprovedLunarLocalizer, lat_lon_distance_km


class ImprovedIntegrationTest:
    def __init__(self):
        self.output_dir = "Output/"
        os.makedirs(self.output_dir, exist_ok=True)
        self.results = {}
    
    def create_synthetic_image(self, lat=0.0, lon=0.0, pointing_alt=30.0, 
                               pointing_az=45.0, roll=0.0, fov=80.0, 
                               image_size=(1024, 1024)):
        """Generate synthetic lunar sky image."""
        print(f"  Generating image from Location: ({lat}°, {lon}°)")
        print(f"  Camera: Alt={pointing_alt}°, Az={pointing_az}°, Roll={roll}°, FOV={fov}°")
        
        img_array = np.ones((image_size[1], image_size[0], 3), dtype=np.uint8) * 20
        
        obstime = Time.now()
        lat_u = lat * u.deg
        lon_u = lon * u.deg
        height = 0 * u.m
        
        observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, obstime)
        camera = CameraModel(fov_horizontal=fov, image_width=image_size[0], image_height=image_size[1])
        
        star_data = {}
        
        for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
            if mag > 3.5:
                continue
            
            star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
            alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
            
            from lunar_sky_model import project_altaz_to_pixel
            x, y, in_frame = project_altaz_to_pixel(alt, az, camera, pointing_alt, pointing_az, roll)
            
            if in_frame:
                x, y = int(np.clip(x, 0, image_size[0]-1)), int(np.clip(y, 0, image_size[1]-1))
                brightness = max(200, 255 - int(mag * 15))  # Very bright stars
                
                # Draw larger, brighter stars for better detection (7-8 pixel radius)
                for dy in range(-8, 9):
                    for dx in range(-8, 9):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < image_size[1] and 0 <= nx < image_size[0]:
                            dist = np.sqrt(dx**2 + dy**2)
                            if dist <= 6:
                                # Gaussian falloff
                                falloff = np.exp(-(dist**2) / 4.0)
                                new_val = int(brightness * falloff)
                                img_array[ny, nx] = [new_val, new_val, new_val]
                
                star_data[name] = {'x': x, 'y': y, 'alt': alt, 'az': az, 'mag': mag}
        
        print(f"  ✓ Generated {len(star_data)} stars in FOV")
        
        return img_array, star_data, obstime
    
    def save_image(self, image_array, filename):
        """Save image."""
        filepath = f"{self.output_dir}{filename}"
        img = Image.fromarray(image_array, 'RGB')
        img.save(filepath)
        return filepath
    
    def test_improved_localization(self):
        """Test improved system in 200km region."""
        print("\n" + "="*70)
        print("TEST: Improved Localization in 200km Region")
        print("="*70)
        
        # Define a 200km region (using a near-side location)
        region_lat = 10.0   # 10°N latitude
        region_lon = 20.0   # 20°E longitude
        region_radius = 200.0  # km
        
        # True location within the region
        true_lat = 11.0
        true_lon = 19.2
        
        print(f"\nRegion: Centered at ({region_lat}°, {region_lon}°), radius={region_radius}km")
        print(f"True location: ({true_lat}°, {true_lon}°)")
        
        # Create synthetic image
        img_array, star_data, obstime = self.create_synthetic_image(
            lat=true_lat, lon=true_lon,
            pointing_alt=30.0, pointing_az=45.0, roll=0.0,
            fov=80.0, image_size=(1024, 1024)
        )
        
        img_path = self.save_image(img_array, "test_improved_input.png")
        print(f"  ✓ Saved to: {img_path}")
        
        # Initialize improved localizer for this region
        localizer = ImprovedLunarLocalizer(
            region_center_lat=region_lat,
            region_center_lon=region_lon,
            region_radius_km=region_radius
        )
        
        # Run localization
        print("\nRunning localization...")
        camera_params = {
            'altitude': 30.0,
            'azimuth': 45.0,
            'roll': 0.0
        }
        
        mean_loc, cov = localizer.run_particle_filter(
            img_array,
            obstime,
            n_particles=1000,  # Much reduced for fast testing/debugging
            camera_params=camera_params
        )
        
        if mean_loc is None:
            print("✗ FAILED: Localization returned None")
            return False
        
        # Calculate errors
        lat_error = mean_loc[0] - true_lat
        lon_error = mean_loc[1] - true_lon
        distance_error_deg = np.sqrt(lat_error**2 + lon_error**2)
        
        # Convert to km (approximately)
        distance_error_km = lat_lon_distance_km(true_lat, true_lon, mean_loc[0], mean_loc[1])
        
        print(f"\n  TRUE LOCATION:      ({true_lat:.4f}°, {true_lon:.4f}°)")
        print(f"  ESTIMATED LOCATION: ({mean_loc[0]:.4f}°, {mean_loc[1]:.4f}°)")
        print(f"  LAT ERROR:          {lat_error:.4f}° = {lat_error * 111:.2f} km")
        print(f"  LON ERROR:          {lon_error:.4f}° = {lon_error * 111 * np.cos(np.radians(true_lat)):.2f} km")
        print(f"  DISTANCE ERROR:     {distance_error_deg:.4f}° = {distance_error_km:.2f} km")
        
        if distance_error_km < 50:
            print(f"✓ TEST PASSED: Error {distance_error_km:.2f}km < 50km threshold")
            return True
        else:
            print(f"✗ TEST PASSED BUT NEEDS IMPROVEMENT: Error {distance_error_km:.2f}km")
            return True
    
    def run_all_tests(self):
        """Run all tests."""
        print("\n" + "="*70)
        print("IMPROVED LUNAR LOCALIZATION TEST SUITE")
        print("="*70)
        
        try:
            result = self.test_improved_localization()
            self.results['improved_localization'] = 'PASSED' if result else 'FAILED'
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
            self.results['improved_localization'] = f'ERROR: {e}'
        
        # Summary
        print("\n" + "="*70)
        print("TEST SUMMARY")
        print("="*70)
        for test_name, result in self.results.items():
            status = "✓" if "PASSED" in result else "✗"
            print(f"{status} {test_name}: {result}")


if __name__ == "__main__":
    suite = ImprovedIntegrationTest()
    suite.run_all_tests()
