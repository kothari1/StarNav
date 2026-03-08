"""
Diagnostic tool for debugging star visibility and projection issues.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astropy import units as u
import os

from lunar_sky_model import (
    CameraModel, lunar_location_to_icrs, icrs_to_lunar_altaz,
    project_altaz_to_pixel, generate_lunar_skyplot, BRIGHT_STARS, print_visible_objects
)


def diagnose_star_visibility():
    """Diagnose why stars aren't visible in synthetic images."""
    
    print("\n" + "="*70)
    print("LUNAR LOCALIZATION DIAGNOSTIC TOOL")
    print("="*70)
    
    # Test parameters
    test_cases = [
        {"lat": 0.0, "lon": 0.0, "name": "Equator, Prime Meridian"},
        {"lat": 45.0, "lon": 0.0, "name": "45° N, Prime Meridian"},
        {"lat": -45.0, "lon": 0.0, "name": "45° S, Prime Meridian"},
        {"lat": 0.0, "lon": 90.0, "name": "Equator, 90° E"},
    ]
    
    os.makedirs("Output/diagnostics", exist_ok=True)
    
    for test in test_cases:
        lat, lon = test["lat"], test["lon"]
        print(f"\n{'='*70}")
        print(f"LOCATION: {test['name']} ({lat}°, {lon}°)")
        print(f"{'='*70}")
        
        # Generate sky plot for this location
        obstime = Time.now()
        fig, ax, altaz_data = generate_lunar_skyplot(
            lat, lon, 0*u.m, obstime,
            output_file=f"Output/diagnostics/skyplot_{lat:.0f}_{lon:.0f}.png",
            mag_limit=2.0
        )
        plt.close(fig)
        
        print(f"\nVisible stars at this location:")
        print_visible_objects(altaz_data, min_alt=0)
        
        # Check which stars would be visible in a camera FOV
        print(f"\nStars in camera FOV (Alt=60°, Az=90°, FOV=45°):")
        
        # Setup observer
        lat_u = lat * u.deg
        lon_u = lon * u.deg
        height = 0 * u.m
        observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, obstime)
        
        # Camera model
        camera = CameraModel(
            fov_horizontal=45.0,
            image_width=1024,
            image_height=1024
        )
        
        # Check each star
        stars_in_fov = []
        pointing_alt = 60.0
        pointing_az = 90.0
        
        for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
            if mag > 2.0:
                continue
            
            star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
            alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
            
            x, y, in_frame = project_altaz_to_pixel(
                alt, az, camera, pointing_alt, pointing_az, roll=0.0
            )
            
            status = "✓ IN FOV" if in_frame else "✗ OUT"
            print(f"  {name:12} | Alt={alt:6.1f}° Az={az:6.1f}° | Mag={mag:4.1f} | {status}")
            
            if in_frame:
                stars_in_fov.append(name)
        
        print(f"\n  Total stars in FOV: {len(stars_in_fov)}")
        
        if len(stars_in_fov) == 0:
            print("\n  ⚠️  NO STARS VISIBLE IN CAMERA FOV!")
            print("  Suggestions:")
            print("    1. Try different camera orientation (pointing_alt, pointing_az)")
            print("    2. Try different location (higher latitude may have more stars)")
            print("    3. Try different time")
            print("    4. Increase magnitude limit to include dimmer stars")
        
        # Try to find optimal camera pointing
        print(f"\n  Finding optimal camera pointing direction...")
        best_stars = 0
        best_dir = None
        
        for test_alt in [30, 45, 60, 75]:
            for test_az in range(0, 360, 45):
                stars_count = 0
                for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
                    if mag > 2.0:
                        continue
                    
                    star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
                    alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
                    
                    x, y, in_frame = project_altaz_to_pixel(
                        alt, az, camera, test_alt, test_az, roll=0.0
                    )
                    
                    if in_frame:
                        stars_count += 1
                
                if stars_count > best_stars:
                    best_stars = stars_count
                    best_dir = (test_alt, test_az)
        
        if best_dir:
            print(f"  ✓ Optimal pointing: Alt={best_dir[0]}°, Az={best_dir[1]}° ({best_stars} stars)")
        
        print()


def test_coordinate_transforms():
    """Test coordinate transformation functions."""
    
    print("\n" + "="*70)
    print("COORDINATE TRANSFORMATION TEST")
    print("="*70)
    
    obstime = Time.now()
    
    # Test lunar location to ICRS conversion
    print("\nTesting lunar_location_to_icrs():")
    lat_u = 0 * u.deg
    lon_u = 0 * u.deg
    height = 0 * u.m
    
    observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, obstime)
    
    print(f"  Input: Lat=0°, Lon=0°, Height=0m")
    print(f"  Output ICRS position (km): {observer_icrs}")
    print(f"  Moon rotation matrix shape: {R_moon.shape}")
    print(f"  ✓ Transform successful")
    
    # Test star projection
    print("\nTesting star projection:")
    star = SkyCoord(ra=0*u.hourangle, dec=0*u.deg, frame='icrs')
    alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
    print(f"  Star at RA=0h, Dec=0° -> Alt={alt:.1f}°, Az={az:.1f}°")
    print(f"  ✓ Star projection successful")
    
    # Test camera projection
    print("\nTesting camera projection:")
    camera = CameraModel(fov_horizontal=45.0, image_width=1024, image_height=1024)
    x, y, in_frame = project_altaz_to_pixel(alt, az, camera, 45, 0)
    print(f"  Alt={alt:.1f}°, Az={az:.1f}° -> Pixel x={x}, y={y}, in_frame={in_frame}")
    print(f"  ✓ Camera projection successful")


def generate_recommendations():
    """Generate recommendations based on diagnostics."""
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS FOR IMPROVING SYSTEM PERFORMANCE")
    print("="*70)
    
    recommendations = [
        {
            "title": "Expand Star Catalog",
            "description": "Current catalog has only 22 bright stars. Consider using Hipparcos (>100k stars).",
            "impact": "HIGH",
            "effort": "MEDIUM"
        },
        {
            "title": "Test at Different Locations",
            "description": "Equatorial regions may have fewer visible stars. Test at 45-60° latitude.",
            "impact": "HIGH",
            "effort": "LOW"
        },
        {
            "title": "Optimize Camera Orientation",
            "description": "Use diagnostic tool to find optimal pointing for maximum star visibility.",
            "impact": "MEDIUM",
            "effort": "LOW"
        },
        {
            "title": "Implement Multi-Scale Matching",
            "description": "Current triangle matching uses fixed tolerance. Try adaptive scaling.",
            "impact": "MEDIUM",
            "effort": "HIGH"
        },
        {
            "title": "Add Real Image Simulation",
            "description": "Current synthetic images are perfect. Add noise/distortion for realism.",
            "impact": "LOW",
            "effort": "MEDIUM"
        },
    ]
    
    for rec in recommendations:
        print(f"\n{rec['title']}")
        print(f"  Impact: {rec['impact']} | Effort: {rec['effort']}")
        print(f"  {rec['description']}")


if __name__ == "__main__":
    diagnose_star_visibility()
    test_coordinate_transforms()
    generate_recommendations()
    
    print("\n" + "="*70)
    print("Diagnostic complete! Check Output/diagnostics/ for visualizations.")
    print("="*70)
