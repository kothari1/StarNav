"""
Improved Lunar Localization System - Version 2
- Better star detection algorithm
- 200km region-based search
- Increased particle density in region of interest
"""

import numpy as np
import cv2
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy import units as u
from itertools import combinations
from scipy.spatial.distance import cdist

# Import coordinate transforms from lunar_sky_model.py
try:
    from lunar_sky_model import BRIGHT_STARS, lunar_location_to_icrs, icrs_to_lunar_altaz, get_moon_orientation, get_camera_rotation
    USE_REAL_CATALOG = True
except ImportError:
    BRIGHT_STARS = {}
    USE_REAL_CATALOG = False
    print("ERROR: Could not import from lunar_sky_model.py")

FOV_DEG = 45.0
IMAGE_RES = 1024
FOCAL_LENGTH_PX = (IMAGE_RES / 2) / np.tan(np.deg2rad(FOV_DEG / 2))

# Moon radius in km
MOON_RADIUS_KM = 1737.4

def lat_lon_distance_km(lat1, lon1, lat2, lon2):
    """
    Calculate great circle distance between two points on the Moon (in km).
    Using haversine formula.
    """
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    return MOON_RADIUS_KM * c


class ImprovedStarDetector:
    """
    Multi-scale star detection algorithm for synthetic star field images.
    """
    
    @staticmethod
    def detect_stars(image_array, max_stars=20, verbose=False):
        """
        Detect stars using multiple techniques and combine results.
        """
        if len(image_array.shape) == 3:
            img = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            img = image_array
        
        stars = []
        
        # Method 1: Multi-threshold detection (lower thresholds for faint stars)
        for threshold in [50, 70, 90, 110, 130]:
            _, binary = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)
            
            # Dilate to connect nearby pixels
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            dilated = cv2.dilate(binary, kernel, iterations=1)
            
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                
                # Allow wider range of star sizes
                if 2 < area < 40:
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        
                        # Check for duplicates
                        is_duplicate = False
                        for existing_x, existing_y in stars:
                            if np.sqrt((cx - existing_x)**2 + (cy - existing_y)**2) < 6:
                                is_duplicate = True
                                break
                        
                        if not is_duplicate:
                            stars.append((cx, cy))
        
        # Method 2: Blob detection for bright stars
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea = True
        params.minArea = 5
        params.maxArea = 50
        params.filterByCircularity = False
        params.filterByConvexity = False
        
        detector = cv2.SimpleBlobDetector_create(params)
        keypoints = detector.detect(img)
        
        for kp in keypoints:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            is_duplicate = False
            for existing_x, existing_y in stars:
                if np.sqrt((x - existing_x)**2 + (y - existing_y)**2) < 6:
                    is_duplicate = True
                    break
            if not is_duplicate:
                stars.append((x, y))
        
        # Sort by brightness
        stars_with_brightness = []
        for x, y in stars:
            brightness = img[int(np.clip(y, 0, img.shape[0]-1)), int(np.clip(x, 0, img.shape[1]-1))]
            stars_with_brightness.append((x, y, brightness))
        
        stars_with_brightness.sort(key=lambda s: s[2], reverse=True)
        result = [(x, y) for x, y, _ in stars_with_brightness[:max_stars]]
        
        if verbose:
            print(f"  Multi-scale detection found {len(result)} stars (from {len(stars)} candidates)")
        
        return result


class StarPatternMatcher:
    """
    Extract and match geometric features from star sets.
    """
    @staticmethod
    def compute_triangle_signatures(vectors):
        """
        Creates rotation-invariant triangle signatures.
        """
        num_stars = len(vectors)
        if num_stars < 3:
            return []
        
        signatures = []
        for tri in combinations(vectors, 3):
            v1, v2, v3 = tri
            
            # Angular distances (in radians)
            d1 = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
            d2 = np.arccos(np.clip(np.dot(v2, v3), -1.0, 1.0))
            d3 = np.arccos(np.clip(np.dot(v3, v1), -1.0, 1.0))
            
            # Sort to make rotation-invariant
            sig = tuple(sorted((d1, d2, d3)))
            signatures.append(sig)
        
        return signatures
    
    @staticmethod
    def compare_signatures(sig_list_A, sig_list_B, tolerance=0.12):
        """
        Count matching triangles between two signature sets.
        tolerance in radians (0.12 rad ≈ 6.9°)
        """
        matches = 0
        for sigA in sig_list_A:
            for sigB in sig_list_B:
                diff = np.abs(np.array(sigA) - np.array(sigB))
                if np.all(diff < tolerance):
                    matches += 1
                    break
        return matches


class ImprovedLunarLocalizer:
    """
    Enhanced lunar localization with 200km region search.
    """
    
    def __init__(self, region_center_lat=0.0, region_center_lon=0.0, region_radius_km=200.0):
        """
        Initialize localizer for a specific 200km region.
        
        Parameters:
        -----------
        region_center_lat : float
            Latitude of region center (degrees)
        region_center_lon : float
            Longitude of region center (degrees)
        region_radius_km : float
            Radius of search region (km)
        """
        print("Generating enhanced star catalog...")
        if not USE_REAL_CATALOG or len(BRIGHT_STARS) == 0:
            raise RuntimeError("Real star catalog not available")
        
        print(f"  Using catalog with {len(BRIGHT_STARS)} stars")
        self.catalog = self._create_catalog()
        
        # Region of interest
        self.roi_lat = region_center_lat
        self.roi_lon = region_center_lon
        self.roi_radius_km = region_radius_km
        
        print(f"  Search region: Lat={region_center_lat:.2f}°, Lon={region_center_lon:.2f}° "
              f"(±{region_radius_km}km radius)")
        
        self.detector = ImprovedStarDetector()

        # Debug/plotting hooks (populated on each run)
        self.last_image_rgb = None
        self.last_star_pixels = None
        self.last_obs_vectors = None
        self.last_obs_signatures = None
        self.last_particles = None
        self.last_weights = None
        self.last_time_obj = None
        self.last_camera_params = None
    
    def _create_catalog(self):
        """Create astropy catalog from BRIGHT_STARS."""
        ra_list = []
        dec_list = []
        for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
            ra_list.append(ra_hr * 15.0)
            dec_list.append(dec_deg)
        
        return SkyCoord(ra=ra_list*u.deg, dec=dec_list*u.deg, frame='icrs')
    
    def image_to_vectors(self, image_input, camera_params=None):
        """
        Extract stars from image and convert to lunar ENU frame.
        """
        from PIL import Image as PILImage
        
        # Load image
        if isinstance(image_input, str):
            img = cv2.imread(image_input, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not load {image_input}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, PILImage.Image):
            img = np.array(image_input)
        elif isinstance(image_input, np.ndarray):
            if image_input.shape[-1] == 3 and image_input.dtype != np.uint8:
                img = (image_input * 255).astype(np.uint8)
            else:
                img = image_input
        else:
            raise ValueError("Invalid image input type")
        
        print(f"Processing image...")

        # Save for downstream plotting
        self.last_image_rgb = img
        self.last_camera_params = camera_params
        
        # Detect stars with improved algorithm
        star_pixels = self.detector.detect_stars(img, max_stars=30, verbose=True)
        self.last_star_pixels = star_pixels
        
        print(f"  Detected {len(star_pixels)} star candidates")
        
        vectors_camera = []
        img_height, img_width = img.shape[0], img.shape[1]
        
        for px, py in star_pixels:
            # Normalize to [-1, 1]
            x_norm = (px - img_width/2) / (img_width/2)
            y_norm = (py - img_height/2) / (img_height/2)
            
            # Convert to angular coordinates
            angle_x = x_norm * np.radians(FOV_DEG/2)
            angle_y = y_norm * np.radians(FOV_DEG/2)
            
            # Create unit vector in camera frame
            z = np.cos(angle_x) * np.cos(angle_y)
            x = np.sin(angle_x) * np.cos(angle_y)
            y = np.sin(angle_y)
            
            vec = np.array([x, y, z])
            vec = vec / np.linalg.norm(vec)
            vectors_camera.append(vec)
        
        # Transform to lunar ENU frame if camera params provided
        if camera_params and len(vectors_camera) > 0:
            altitude = camera_params['altitude']
            azimuth = camera_params['azimuth']
            roll = camera_params.get('roll', 0.0)
            
            # Get camera rotation matrix
            R_enu_to_cam = get_camera_rotation(altitude, azimuth, roll)
            R_cam_to_enu = R_enu_to_cam.T
            
            vectors_enu = []
            for vec_cam in vectors_camera:
                vec_enu = R_cam_to_enu @ vec_cam
                vectors_enu.append(vec_enu)

            vectors_enu = np.array(vectors_enu)
            self.last_obs_vectors = vectors_enu
            return vectors_enu

        vectors_camera = np.array(vectors_camera)
        self.last_obs_vectors = vectors_camera
        return vectors_camera
    
    def get_candidate_star_vectors(self, lat, lon, time_obj):
        """
        Get star vectors visible at candidate location using proper lunar coordinates.
        """
        lat_u = lat * u.deg
        lon_u = lon * u.deg
        height = 0 * u.m
        
        observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, time_obj)
        
        vectors = []
        for star in self.catalog:
            alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
            
            if alt > 0:
                alt_rad = np.radians(alt)
                az_rad = np.radians(az)
                
                cos_alt = np.cos(alt_rad)
                east = cos_alt * np.sin(az_rad)
                north = cos_alt * np.cos(az_rad)
                up = np.sin(alt_rad)
                
                vector = np.array([east, north, up])
                vectors.append(vector)
                
                if len(vectors) >= 10:  # Reduced from 15 for speed
                    break
        
        if len(vectors) == 0:
            for star in self.catalog[:6]:
                ra_rad = star.ra.rad
                dec_rad = star.dec.rad
                x = np.cos(dec_rad) * np.cos(ra_rad)
                y = np.cos(dec_rad) * np.sin(ra_rad)
                z = np.sin(dec_rad)
                vectors.append(np.array([x, y, z]))
        
        return np.array(vectors[:8])  # Reduced from 12
    
    def generate_region_particles(self, n_particles=5000):
        """
        Generate particles densely sampled within the 200km region.
        
        Returns:
        --------
        particles : ndarray (n_particles, 2)
            Array of [lat, lon] in degrees
        """
        # Convert radius to degrees (Moon radius ≈ 1737 km)
        # 1 degree ≈ 111 km, so radius in degrees ≈ 200/111 ≈ 1.8°
        radius_deg = self.roi_radius_km / 111.0
        
        particles = []
        
        for _ in range(n_particles):
            # Random angle and distance within circle
            angle = np.random.uniform(0, 2*np.pi)
            distance = np.random.uniform(0, radius_deg)
            
            lat = self.roi_lat + distance * np.cos(angle)
            lon = self.roi_lon + distance * np.sin(angle) / np.cos(np.radians(self.roi_lat + 1e-6))
            
            # Wrap longitude
            lon = ((lon + 180) % 360) - 180
            
            # Constrain latitude
            lat = np.clip(lat, -90, 90)
            
            particles.append([lat, lon])
        
        return np.array(particles)
    
    def run_particle_filter(self, image_input, time_obj, n_particles=5000, camera_params=None):
        """
        Run localization within the 200km region.
        """
        print(f"Starting Enhanced Geometric Localization (200km region search)...")
        
        self.last_time_obj = time_obj

        # Extract observed star signatures from image
        obs_vectors = self.image_to_vectors(image_input, camera_params=camera_params)
        obs_signatures = StarPatternMatcher.compute_triangle_signatures(obs_vectors)
        self.last_obs_signatures = obs_signatures
        
        if len(obs_signatures) == 0:
            print("Error: Not enough stars detected to form triangles")
            return None, None
        
        print(f"Extracted {len(obs_signatures)} triangle signatures from image")
        
        # Generate particles within 200km region
        particles = self.generate_region_particles(n_particles)
        weights = np.zeros(n_particles)
        
        print(f"Matching against {n_particles} candidate locations in {self.roi_radius_km}km region...")
        
        # Evaluate each particle
        for i in range(n_particles):
            lat, lon = particles[i]
            
            # Get candidate stars
            candidate_vectors = self.get_candidate_star_vectors(lat, lon, time_obj)
            
            if len(candidate_vectors) < 3:
                weights[i] = 1e-10
                continue
            
            # Compute signatures
            cand_signatures = StarPatternMatcher.compute_triangle_signatures(candidate_vectors)
            
            # Match signatures
            matches = StarPatternMatcher.compare_signatures(obs_signatures, cand_signatures, tolerance=0.12)
            
            # Weight: quadratic emphasis on matches
            if matches > 0:
                weights[i] = matches ** 1.8
            else:
                weights[i] = 1e-10
        
        # Normalize weights
        if weights.sum() == 0:
            print("Warning: No matches found, using uniform weights")
            weights[:] = 1.0 / n_particles
        else:
            weights /= weights.sum()
        
        # Compute weighted mean and covariance
        mean_lat = np.average(particles[:, 0], weights=weights)
        mean_lon = np.average(particles[:, 1], weights=weights)
        cov = np.cov(particles.T, aweights=weights)

        # Save for downstream plotting
        self.last_particles = particles
        self.last_weights = weights
        
        # Calculate distance from region center
        dist_from_center = lat_lon_distance_km(mean_lat, mean_lon, self.roi_lat, self.roi_lon)
        
        print(f"\nEstimated Location: ({mean_lat:.4f}°, {mean_lon:.4f}°)")
        print(f"Distance from region center: {dist_from_center:.1f} km")
        
        return np.array([mean_lat, mean_lon]), cov


# Test
if __name__ == "__main__":
    print("\nImproved Lunar Localization System initialized")
    print("Region-based search (200km) with improved star detection")
