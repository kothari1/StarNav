import numpy as np
import cv2
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy import units as u
from itertools import combinations

# Import the actual star catalog and coordinate transforms from lunar_sky_model.py
try:
    from lunar_sky_model import BRIGHT_STARS, lunar_location_to_icrs, icrs_to_lunar_altaz, get_moon_orientation, get_camera_rotation
    USE_REAL_CATALOG = True
except ImportError:
    BRIGHT_STARS = {}
    USE_REAL_CATALOG = False
    print("ERROR: Could not import from lunar_sky_model.py. Coordinate transforms unavailable.")

# --- CONFIGURATION ---
FOV_DEG = 45.0          
IMAGE_RES = 1024        
FOCAL_LENGTH_PX = (IMAGE_RES / 2) / np.tan(np.deg2rad(FOV_DEG / 2))

class StarPatternMatcher:
    """
    Helper class to extract geometric features (triangles) from star sets.
    """
    @staticmethod
    def get_brightest_vectors(vectors, limit=5):
        """
        Selects the N brightest stars (assuming vectors are sorted by brightness 
        or we just take the first N for this demo).
        """
        # In a real scenario, you'd sort by pixel intensity before passing here.
        return vectors[:limit]

    @staticmethod
    def compute_triangle_signatures(vectors):
        """
        Creates a list of triangle signatures.
        Signature = Sorted tuple of the 3 angular distances (sides of the triangle).
        """
        num_stars = len(vectors)
        if num_stars < 3:
            return []

        signatures = []
        # Get all unique combinations of 3 stars
        for tri in combinations(vectors, 3):
            v1, v2, v3 = tri
            
            # Calculate angular distances (in radians)
            # Clip dot product to [-1, 1] to avoid numerical errors
            d1 = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
            d2 = np.arccos(np.clip(np.dot(v2, v3), -1.0, 1.0))
            d3 = np.arccos(np.clip(np.dot(v3, v1), -1.0, 1.0))
            
            # Sort distances to make signature rotation-invariant
            sig = tuple(sorted((d1, d2, d3)))
            signatures.append(sig)
            
        return signatures

    @staticmethod
    def compare_signatures(sig_list_A, sig_list_B, tolerance=0.1):
        """
        Counts how many triangles match between two sets.
        tolerance is in radians (0.1 rad is approx 5.7 degrees).
        """
        matches = 0
        for sigA in sig_list_A:
            for sigB in sig_list_B:
                diff = np.abs(np.array(sigA) - np.array(sigB))
                if np.all(diff < tolerance):
                    matches += 1
                    break
        return matches

class LunarLocalizer:
    def __init__(self):
        print("Generating star catalog...")
        if not USE_REAL_CATALOG or len(BRIGHT_STARS) == 0:
            raise RuntimeError("Real star catalog not available. Please ensure main.py is importable.")
        
        # Use only real stars from catalog
        print(f"  Using real catalog with {len(BRIGHT_STARS)} stars")
        self.catalog = self._create_catalog_from_bright_stars()
    
    def _create_catalog_from_bright_stars(self):
        """Create astropy catalog from BRIGHT_STARS dictionary."""
        ra_list = []
        dec_list = []
        mag_list = []
        names = []
        
        for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
            ra_list.append(ra_hr * 15.0)  # Convert hours to degrees
            dec_list.append(dec_deg)
            mag_list.append(mag)
            names.append(name)
        
        coords = SkyCoord(ra=ra_list*u.deg, dec=dec_list*u.deg, frame='icrs')
        return coords

    def image_to_vectors(self, image_path, max_stars=6, camera_params=None):
        """
        Extracts stars and returns them as unit vectors in lunar ENU frame.
        
        Parameters:
        -----------
        image_path : str or PIL.Image or ndarray
            Path to image file, PIL Image object, or numpy array
        max_stars : int
            Maximum number of stars to extract
        camera_params : dict, optional
            Camera parameters {'altitude': degrees, 'azimuth': degrees, 'roll': degrees}
            If provided, converts detected star directions from camera frame to lunar ENU frame
            
        Returns:
        --------
        vectors : ndarray
            Unit vectors pointing to detected stars in lunar ENU frame (East, North, Up)
        """
        from PIL import Image as PILImage
        from scipy.spatial.transform import Rotation
        
        print(f"Processing image...")
        
        # Handle different input types
        if isinstance(image_path, str):
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  Warning: Could not load {image_path}, using mock data")
                img = None
        elif isinstance(image_path, PILImage.Image):
            img = cv2.cvtColor(np.array(image_path), cv2.COLOR_RGB2GRAY)
        elif isinstance(image_path, np.ndarray):
            if len(image_path.shape) == 3:
                img = cv2.cvtColor(image_path, cv2.COLOR_RGB2GRAY)
            else:
                img = image_path
        else:
            img = None
        
        vectors_camera = []
        
        if img is not None:
            # Detect bright spots (stars) using thresholding
            # Lower threshold to detect fainter stars
            _, binary = cv2.threshold(img, 80, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Extract centroids of detected stars
            star_pixels = []
            for cnt in contours[:max_stars]:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    star_pixels.append((cx, cy))
            
            print(f"  Detected {len(star_pixels)} star candidates")
            
            # Convert pixel coordinates to unit vectors in camera frame
            img_height, img_width = img.shape
            for px, py in star_pixels:
                # Normalize to [-1, 1] centered at image center
                x_norm = (px - img_width/2) / (img_width/2)
                y_norm = (py - img_height/2) / (img_height/2)
                
                # Convert to angular coordinates (in radians)
                angle_x = x_norm * np.radians(FOV_DEG/2)
                angle_y = y_norm * np.radians(FOV_DEG/2)
                
                # Create unit vector in camera frame (Z forward, X right, Y down)
                z = np.cos(angle_x) * np.cos(angle_y)
                x = np.sin(angle_x) * np.cos(angle_y)
                y = np.sin(angle_y)
                
                vec = np.array([x, y, z])
                vec = vec / np.linalg.norm(vec)
                vectors_camera.append(vec)
        
        # Convert camera frame vectors to lunar ENU frame if camera params provided
        if camera_params and len(vectors_camera) > 0:
            altitude = camera_params['altitude']
            azimuth = camera_params['azimuth']
            roll = camera_params.get('roll', 0.0)
            
            # Get the ENU-to-camera rotation matrix from main.py
            R_enu_to_cam = get_camera_rotation(altitude, azimuth, roll)
            
            # To convert detected stars from camera frame to ENU, use the inverse
            # (which is the transpose for orthogonal rotation matrices)
            R_cam_to_enu = R_enu_to_cam.T
            
            # Transform each detected star vector from camera frame to ENU
            vectors_enu = []
            for vec_cam in vectors_camera:
                vec_enu = R_cam_to_enu @ vec_cam
                vectors_enu.append(vec_enu)
            
            return np.array(vectors_enu)
        elif len(vectors_camera) > 0:
            # No camera params provided, return camera-frame vectors
            return np.array(vectors_camera)
        
        # Fallback if no stars detected
        vectors = []
        
        if len(vectors) == 0:
            # Fallback: use stars from real catalog near zenith for testing
            print(f"  No stars detected in image, using catalog stars for testing")
            # Use a simple zenith approximation
            zenith = SkyCoord(ra=0*u.deg, dec=0*u.deg, frame='icrs')
            visible = self.catalog[self.catalog.separation(zenith).deg < (FOV_DEG/2)]
            
            for star in visible[:max_stars]:
                ra_rad = star.ra.rad
                dec_rad = star.dec.rad
                x = np.cos(dec_rad) * np.cos(ra_rad)
                y = np.cos(dec_rad) * np.sin(ra_rad)
                z = np.sin(dec_rad)
                vectors.append(np.array([x, y, z]))
            
        return np.array(vectors)

    def get_candidate_star_vectors(self, lat, lon, time_obj):
        """
        Calculate what star vectors look like at this candidate Lat/Lon using proper lunar coordinates.
        Uses the same coordinate transformations as main.py for consistency.
        """
        # Use proper lunar coordinate transforms
        lat_u = lat * u.deg
        lon_u = lon * u.deg
        height = 0 * u.m
        
        # Get observer position and Moon orientation using main.py's functions
        observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, time_obj)
        
        # Calculate alt-az for all catalog stars at this location
        vectors = []
        visible_stars = []
        
        for i, star in enumerate(self.catalog):
            # Convert each star to lunar topocentric coordinates
            alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
            
            # Only include stars above horizon
            if alt > 0:
                # Convert alt-az to unit vector in local frame
                alt_rad = np.radians(alt)
                az_rad = np.radians(az)
                
                # ENU (East-North-Up) unit vector
                cos_alt = np.cos(alt_rad)
                east = cos_alt * np.sin(az_rad)
                north = cos_alt * np.cos(az_rad)
                up = np.sin(alt_rad)
                
                vector = np.array([east, north, up])
                vectors.append(vector)
                visible_stars.append((alt, i))
                
            # Limit to top stars by altitude for performance
            if len(vectors) >= 12:
                break
        
        if len(vectors) == 0:
            # Fallback: use simple ICRS vectors if no stars found
            for star in self.catalog[:8]:
                ra_rad = star.ra.rad
                dec_rad = star.dec.rad
                x = np.cos(dec_rad) * np.cos(ra_rad)
                y = np.cos(dec_rad) * np.sin(ra_rad)
                z = np.sin(dec_rad)
                vectors.append(np.array([x, y, z]))
            
        return np.array(vectors[:8])  # Limit to 8 stars for matching

    def run_particle_filter(self, image_input, time_obj, n_particles=2000, camera_params=None):
        """
        Run geometric localization to estimate location from sky image.
        
        Parameters:
        -----------
        image_input : str or PIL.Image or ndarray
            Image path, PIL Image, or numpy array
        time_obj : Time
            Observation time
        n_particles : int
            Number of particles for filtering
        camera_params : dict, optional
            Camera parameters {'altitude': degrees, 'azimuth': degrees, 'roll': degrees}
            Required for proper coordinate frame transformation
            
        Returns:
        --------
        mean_loc : ndarray
            Estimated location [lat, lon] or None if failed
        cov : ndarray
            Covariance matrix of estimated location
        """
        print(f"Starting Geometric Localization...")
        
        # 1. Process Input Image -> Get Triangle Signatures in lunar ENU frame
        obs_vectors = self.image_to_vectors(image_input, camera_params=camera_params)
        obs_signatures = StarPatternMatcher.compute_triangle_signatures(obs_vectors)
        
        if len(obs_signatures) == 0:
            print("Error: Not enough stars in image to form a triangle.")
            return None, None

        # 2. Initialize Particles
        particles = np.random.uniform(low=[-90, -180], high=[90, 180], size=(n_particles, 2))
        weights = np.zeros(n_particles)
        
        # 3. Particle Loop
        print(f"Matching geometry against {n_particles} locations...")
        
        for i in range(n_particles):
            lat, lon = particles[i]
            
            # Get stars visible at this candidate location
            candidate_vectors = self.get_candidate_star_vectors(lat, lon, time_obj)
            
            if len(candidate_vectors) < 3:
                weights[i] = 1e-10
                continue
            
            # Compute signatures for this candidate
            cand_signatures = StarPatternMatcher.compute_triangle_signatures(candidate_vectors)
            
            # COMPARE: Count matching triangles
            matches = StarPatternMatcher.compare_signatures(obs_signatures, cand_signatures, tolerance=0.1)
            
            # Weight function: quadratic emphasis on matches
            if matches > 0:
                weights[i] = matches ** 1.5  # Quadratic-ish weighting for discrimination
            else:
                weights[i] = 1e-10

        # 4. Handle Case where no matches found
        if weights.sum() == 0:
            print("No geometric matches found. Falling back to uniform.")
            weights[:] = 1.0 / n_particles
        else:
            weights /= weights.sum()

        # 5. Compute Result (Mean & Covariance)
        mean_lat = np.average(particles[:, 0], weights=weights)
        mean_lon = np.average(particles[:, 1], weights=weights)
        cov = np.cov(particles.T, aweights=weights)
        
        return np.array([mean_lat, mean_lon]), cov

# --- EXECUTION ---
if __name__ == "__main__":
    localizer = LunarLocalizer()
    t = Time.now()
    
    # We use a mocked "perfect" image input for this test
    # Ideally, you pass your actual image file path here
    mean_loc, cov = localizer.run_particle_filter("lunar_image_input.jpg", t)
    
    print("\n" + "="*40)
    print(" GEOMETRIC LOCALIZATION RESULTS")
    print("="*40)
    print(f"Estimated Location: {mean_loc[0]:.2f}, {mean_loc[1]:.2f}")
    
    # Calculate approximate error radius (degrees)
    # Trace of covariance gives a rough idea of total variance
    error_radius = np.sqrt(cov[0,0] + cov[1,1])
    print(f"Uncertainty Radius: ~{error_radius:.2f} degrees")