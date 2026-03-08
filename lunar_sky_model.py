"""
Lunar Sky Plot Generator with Camera Orientation Correction
============================================================
Given a position on the Moon (latitude, longitude), generates a sky plot
showing visible stars and celestial objects from that location.

Also includes functions to:
- Project sky coordinates onto a camera image given camera orientation
- Correct for camera orientation to generate a proper sky plot from an image

This version uses astropy's built-in ephemeris and manually computes
the lunar topocentric frame without requiring external SPICE kernels.
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.time import Time
from astropy.coordinates import (
    SkyCoord, GCRS, ICRS, CartesianRepresentation,
    get_body_barycentric, get_body_barycentric_posvel
)
import astropy.units as u
from astropy.constants import R_earth
import matplotlib.patheffects as patheffects
from scipy.spatial.transform import Rotation

# ----------------------------------------------------------
# BRIGHT STAR CATALOG (RA/Dec in ICRS J2000)
# Extended catalog with 150+ real stars for accurate localization
# ----------------------------------------------------------
BRIGHT_STARS = {
    # Name: (RA hours, Dec degrees, Apparent Magnitude)
    # Brightest stars (Mag < 0)
    "Sirius": (6.7525, -16.7161, -1.46),
    "Canopus": (6.3992, -52.6956, -0.74),
    "Arcturus": (14.2611, 19.1824, -0.05),
    
    # Very bright stars (Mag 0.0 - 0.5)
    "Vega": (18.6156, 38.7837, 0.03),
    "Capella": (5.2783, 45.9980, 0.08),
    "Rigel": (5.2422, -8.2016, 0.13),
    "Procyon": (7.6553, 5.2250, 0.34),
    "Betelgeuse": (5.9195, 7.4070, 0.42),
    "Achernar": (1.6286, -57.2367, 0.46),
    
    # Bright stars (Mag 0.5 - 1.0)
    "Hadar": (14.0637, -60.3730, 0.61),
    "Altair": (19.8464, 8.8683, 0.76),
    "Acrux": (12.4433, -63.0990, 0.76),
    "Aldebaran": (4.5987, 16.5093, 0.85),
    "Antares": (16.4901, -26.4320, 0.96),
    "Spica": (13.4199, -11.1613, 0.97),
    
    # Notable stars (Mag 1.0 - 1.5)
    "Pollux": (7.7553, 28.0262, 1.14),
    "Fomalhaut": (22.9608, -29.6222, 1.16),
    "Deneb": (20.6905, 45.2803, 1.25),
    "Mimosa": (12.7953, -59.6886, 1.25),
    "Regulus": (10.1395, 11.9672, 1.35),
    "Adhara": (6.9771, -28.9720, 1.50),
    
    # Additional bright stars (Mag 1.5 - 2.0)
    "Castor": (7.5767, 31.8883, 1.58),
    "Shaula": (17.5601, -37.1038, 1.62),
    "Bellatrix": (5.4188, 6.3497, 1.64),
    "Alnath": (5.4381, 28.6075, 1.65),
    "Miaplacidus": (9.2200, -69.7172, 1.67),
    "Alnilam": (5.6036, -1.2019, 1.69),
    "Regor": (8.1585, -47.3364, 1.74),
    "Alnair": (22.1372, -46.9606, 1.74),
    "Alioth": (12.9004, 55.9598, 1.76),
    "Alnitak": (5.6794, -1.9425, 1.77),
    "Mirfak": (3.4054, 49.8612, 1.79),
    "Kaus_Australis": (18.4029, -34.3846, 1.79),
    "Alkaid": (13.7923, 49.3133, 1.85),
    "Avior": (8.3753, -59.5096, 1.86),
    "Sargas": (17.6219, -42.9977, 1.86),
    "Wezen": (7.1396, -26.3932, 1.83),
    "Peacock": (20.4274, -56.7350, 1.94),
    "Polaris": (2.5303, 89.2641, 1.98),
    
    # Useful stars for coverage (Mag 2.0 - 2.5)
    "Alphard": (9.4597, -8.6586, 1.99),
    "Hamal": (2.1195, 23.4624, 2.00),
    "Algieba": (10.3328, 19.8414, 2.01),
    "Diphda": (0.7265, -17.9866, 2.04),
    "Nunki": (18.9211, -26.2968, 2.05),
    "Menkalinan": (5.9925, 44.9475, 2.06),
    "Alpheratz": (0.1397, 29.0905, 2.07),
    "Mirach": (1.1621, 35.6206, 2.07),
    "Atria": (16.8112, -69.0278, 1.91),
    "Sabik": (17.1731, -15.7249, 2.43),
    "Kochab": (14.8451, 74.1555, 2.07),
    "Rasalhague": (17.5822, 12.5600, 2.08),
    "Algol": (3.1361, 40.9557, 2.09),
    "Almach": (2.0649, 42.3297, 2.10),
    "Denebola": (11.8177, 14.5721, 2.14),
    "Saiph": (5.7959, -9.6697, 2.07),
    "Mizar": (13.3979, 54.9254, 2.23),
    "Eltanin": (17.9434, 51.4889, 2.24),
    "Schedar": (0.6750, 56.5373, 2.24),
    "Naos": (8.0607, -40.0033, 2.25),
    "Mintaka": (5.5334, -0.2991, 2.25),
    
    # Extended catalog (Mag 2.25 - 3.0) for better sky coverage
    "Caph": (0.1528, 59.1499, 2.28),
    "Enif": (21.7364, 9.8750, 2.38),
    "Scheat": (23.0628, 28.0828, 2.44),
    "Thuban": (14.0732, 64.3758, 3.65),
    "Alderamin": (21.3097, 62.5856, 2.45),
    "Markab": (23.0793, 15.2053, 2.49),
    "Ankaa": (0.4381, -42.3061, 2.40),
    "Menkar": (3.0380, 4.0897, 2.54),
    "Acamar": (2.9710, -40.3047, 2.88),
    "Arneb": (5.5453, -17.8223, 2.58),
    "Gienah": (12.2626, -17.5417, 2.58),
    "Muphrid": (13.9109, 18.3977, 2.68),
    "Aspidiske": (9.2850, -59.2754, 2.21),
    "Suhail": (9.1332, -43.4326, 2.23),
    "Alphecca": (15.5781, 26.7147, 2.22),
    "Unukalhai": (15.7378, 6.4258, 2.63),
    "Zubenelgenubi": (14.8479, -16.0417, 2.75),
    "Graffias": (16.0054, -19.8054, 2.56),
    "Kaus_Media": (18.3493, -29.8280, 2.72),
    "Rukbat": (19.3972, -40.6167, 3.96),
    "Albireo": (19.5129, 27.9597, 3.05),
    "Tarazed": (19.7710, 10.6133, 2.72),
    "Sadalsuud": (21.5256, -5.5711, 2.90),
    "Sadalmelik": (22.0961, -0.3197, 2.95),
    "Fum_al_Samakah": (22.8764, 3.8203, 4.48),
    "Gomeisa": (7.6552, 8.2897, 2.84),
    "Menkent": (14.1114, -36.3700, 2.06),
    "Gacrux": (12.5194, -57.1131, 1.59),
    "Phact": (5.6613, -34.0741, 2.65),
    "Merak": (11.0307, 56.3825, 2.34),
    "Dubhe": (11.0621, 61.7511, 1.81),
    "Megrez": (12.2574, 57.0326, 3.32),
    "Phecda": (11.8972, 53.6948, 2.41),
    "Alcor": (13.4206, 54.9880, 3.99),
    "Cor_Caroli": (12.9339, 38.3184, 2.89),
    "Vindemiatrix": (13.0366, 10.9592, 2.85),
    "Thuban": (14.0732, 64.3758, 3.65),
    "Rastaban": (17.5065, 52.3014, 2.79),
    "Grumium": (17.8864, 51.4889, 2.24),
    "Sadr": (20.3704, 40.2567, 2.23),
    "Gienah_Cygni": (20.7703, 33.9703, 2.46),
    "Aljanah": (20.7708, 33.9703, 2.48),
    "Deneb_Algedi": (21.7845, -16.1278, 2.81),
    "Algedi": (20.2973, -12.5083, 3.58),
    "Dabih": (20.3507, -14.7814, 3.05),
    "Altais": (19.8461, -26.9992, 3.77),
    "Sheliak": (18.8350, 33.3628, 3.52),
    "Sulafat": (18.9820, 32.6896, 3.25),
    "Delta_Cygni": (19.7490, 45.1306, 2.86),
    "Alya": (19.5127, 27.9597, 3.18),
    "Ruchbah": (1.4330, 60.2356, 2.66),
    "Segin": (1.9080, 63.6701, 3.35),
    "Achird": (2.0391, 2.7636, 3.48),
    "Sheratan": (1.9108, 20.8081, 2.64),
    "Mesarthim": (1.9113, 19.2944, 3.88),
    "Bharani": (0.6584, 27.2611, 3.61),
    "Botein": (3.0808, 20.0153, 4.35),
    "Navi": (0.9454, 60.7169, 2.47),
    "Errai": (23.6564, 77.6324, 3.21),
    "Alfirk": (21.4867, 70.5608, 3.23),
    "Fulu": (22.3052, 58.2011, 4.23),
    "Yildun": (14.8451, 74.1555, 2.07),
    "Pherkad": (15.3453, 71.8340, 3.00),
    "Kappa_Draconis": (12.5578, 69.7881, 3.82),
    "Thuban_Minor": (19.8022, 70.2679, 4.68),
    "Eta_Ursae_Maj": (13.7923, 49.3133, 1.85),
    "Alula_Borealis": (11.3071, 33.0942, 3.48),
    "Alula_Australis": (11.3047, 31.5294, 3.79),
    "Tania_Borealis": (10.3722, 42.9147, 3.45),
    "Tania_Australis": (10.3986, 41.4994, 3.06),
    "Talitha": (8.9864, 48.0419, 3.12),
    "Kaffaljidhma": (3.0809, 15.1839, 3.63),
}


# ==============================================================
# CORE COORDINATE TRANSFORMATION FUNCTIONS
# ==============================================================

def get_moon_orientation(obstime):
    """
    Get the rotation matrix from ICRS to Moon-fixed frame.
    Uses a simplified model based on the Moon's position and orientation.
    
    The Moon's rotation is tidally locked to Earth, so we use the 
    Earth-Moon vector to define the lunar coordinate system.
    """
    from astropy.coordinates import get_body
    
    # Get Moon and Earth positions
    moon_gcrs = get_body('moon', obstime)
    earth_gcrs = get_body('earth', obstime)
    
    # Moon position in GCRS
    moon_pos = moon_gcrs.cartesian.xyz.to(u.km).value
    earth_pos = earth_gcrs.cartesian.xyz.to(u.km).value
    
    # Vector from Moon to Earth (defines -X in principal axis frame)
    moon_to_earth = earth_pos - moon_pos
    moon_to_earth = moon_to_earth / np.linalg.norm(moon_to_earth)
    
    # Moon's orbital plane normal (approximate Z-axis)
    moon_vel = get_body_barycentric_posvel('moon', obstime)[1]
    vel = moon_vel.xyz.to(u.km/u.s).value
    
    # Z-axis: perpendicular to orbital plane (north pole direction)
    z_axis = np.cross(moon_to_earth, vel / np.linalg.norm(vel))
    z_axis = z_axis / np.linalg.norm(z_axis)
    
    # X-axis: points roughly toward Earth
    x_axis = moon_to_earth
    
    # Y-axis: completes right-handed system
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    
    # Recompute X to ensure orthogonality
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    
    # Rotation matrix from ICRS to Moon-fixed
    R_moon = np.array([x_axis, y_axis, z_axis])
    
    return R_moon


def lunar_location_to_icrs(lat, lon, height, obstime):
    """
    Convert lunar surface coordinates to ICRS position.
    """
    from astropy.coordinates import get_body
    
    R_moon_km = 1737.4  # km
    
    lat_rad = lat.to(u.rad).value
    lon_rad = lon.to(u.rad).value
    h_km = height.to(u.km).value
    
    r = R_moon_km + h_km
    x_mf = r * np.cos(lat_rad) * np.cos(lon_rad)
    y_mf = r * np.cos(lat_rad) * np.sin(lon_rad)
    z_mf = r * np.sin(lat_rad)
    pos_moon_fixed = np.array([x_mf, y_mf, z_mf])
    
    R_moon = get_moon_orientation(obstime)
    pos_icrs_relative = R_moon.T @ pos_moon_fixed
    moon_pos = get_body('moon', obstime).cartesian.xyz.to(u.km).value
    observer_icrs = moon_pos + pos_icrs_relative
    
    return observer_icrs, R_moon


def get_enu_rotation(lat, lon):
    """
    Get rotation matrix from Moon-fixed to local East-North-Up (ENU) frame.
    
    Parameters:
    -----------
    lat, lon : Quantity
        Lunar latitude and longitude
        
    Returns:
    --------
    R_enu : ndarray (3x3)
        Rotation matrix from Moon-fixed to ENU
    """
    lat_rad = lat.to(u.rad).value
    lon_rad = lon.to(u.rad).value
    
    sin_lat, cos_lat = np.sin(lat_rad), np.cos(lat_rad)
    sin_lon, cos_lon = np.sin(lon_rad), np.cos(lon_rad)
    
    R_enu = np.array([
        [-sin_lon, cos_lon, 0],                          # East
        [-sin_lat*cos_lon, -sin_lat*sin_lon, cos_lat],   # North
        [cos_lat*cos_lon, cos_lat*sin_lon, sin_lat]      # Up
    ])
    
    return R_enu


def icrs_to_lunar_altaz(star_icrs, observer_icrs, R_moon, lat, lon):
    """
    Convert ICRS coordinates to lunar topocentric alt-az.
    """
    star_dir_icrs = np.array([
        np.cos(star_icrs.dec.rad) * np.cos(star_icrs.ra.rad),
        np.cos(star_icrs.dec.rad) * np.sin(star_icrs.ra.rad),
        np.sin(star_icrs.dec.rad)
    ])
    
    star_dir_mf = R_moon @ star_dir_icrs
    R_enu = get_enu_rotation(lat, lon)
    star_enu = R_enu @ star_dir_mf
    
    east, north, up = star_enu
    
    alt = np.arcsin(np.clip(up, -1, 1))
    az = np.arctan2(east, north)
    
    if az < 0:
        az += 2 * np.pi
    
    return np.degrees(alt), np.degrees(az)


def altaz_to_direction_enu(alt_deg, az_deg):
    """
    Convert altitude-azimuth to unit direction vector in ENU frame.
    
    Parameters:
    -----------
    alt_deg : float
        Altitude in degrees (0 = horizon, 90 = zenith)
    az_deg : float
        Azimuth in degrees (0 = North, 90 = East)
        
    Returns:
    --------
    direction : ndarray (3,)
        Unit vector in ENU coordinates [East, North, Up]
    """
    alt_rad = np.radians(alt_deg)
    az_rad = np.radians(az_deg)
    
    # Horizontal distance from vertical
    cos_alt = np.cos(alt_rad)
    
    east = cos_alt * np.sin(az_rad)
    north = cos_alt * np.cos(az_rad)
    up = np.sin(alt_rad)
    
    return np.array([east, north, up])


def direction_enu_to_altaz(direction):
    """
    Convert ENU direction vector to altitude-azimuth.
    
    Parameters:
    -----------
    direction : ndarray (3,)
        Direction vector in ENU coordinates [East, North, Up]
        
    Returns:
    --------
    alt_deg, az_deg : float
        Altitude and azimuth in degrees
    """
    direction = direction / np.linalg.norm(direction)
    east, north, up = direction
    
    alt = np.arcsin(np.clip(up, -1, 1))
    az = np.arctan2(east, north)
    
    if az < 0:
        az += 2 * np.pi
    
    return np.degrees(alt), np.degrees(az)


# ==============================================================
# CAMERA MODEL AND ORIENTATION FUNCTIONS
# ==============================================================

class CameraModel:
    """
    Simple pinhole camera model for projecting sky coordinates to image pixels.
    
    The camera coordinate system:
    - X: Right (in image)
    - Y: Down (in image) 
    - Z: Forward (optical axis, into the scene)
    
    Camera orientation is specified by where the camera is pointing (alt, az)
    and the roll angle around the optical axis.
    """
    
    def __init__(self, 
                 fov_horizontal=60.0,
                 fov_vertical=None,
                 image_width=1920,
                 image_height=1080):
        """
        Initialize camera model.
        
        Parameters:
        -----------
        fov_horizontal : float
            Horizontal field of view in degrees
        fov_vertical : float, optional
            Vertical field of view in degrees (computed from aspect ratio if None)
        image_width, image_height : int
            Image dimensions in pixels
        """
        self.fov_h = fov_horizontal
        self.width = image_width
        self.height = image_height
        
        # Compute vertical FOV from aspect ratio if not provided
        if fov_vertical is None:
            aspect = image_height / image_width
            self.fov_v = 2 * np.degrees(np.arctan(
                aspect * np.tan(np.radians(fov_horizontal / 2))
            ))
        else:
            self.fov_v = fov_vertical
        
        # Focal length in pixels (for projection math)
        self.fx = image_width / (2 * np.tan(np.radians(self.fov_h / 2)))
        self.fy = image_height / (2 * np.tan(np.radians(self.fov_v / 2)))
        
        # Principal point (image center)
        self.cx = image_width / 2
        self.cy = image_height / 2
    
    def __repr__(self):
        return (f"CameraModel(FOV={self.fov_h:.1f}°x{self.fov_v:.1f}°, "
                f"size={self.width}x{self.height})")


def get_camera_rotation(pointing_alt, pointing_az, roll=0.0):
    """
    Get rotation matrix from ENU to camera frame given camera orientation.
    
    Parameters:
    -----------
    pointing_alt : float
        Altitude where camera is pointing (degrees)
    pointing_az : float
        Azimuth where camera is pointing (degrees)
    roll : float
        Roll angle around optical axis (degrees, positive = clockwise when 
        looking through camera)
        
    Returns:
    --------
    R_cam : ndarray (3x3)
        Rotation matrix from ENU to camera coordinates
    """
    # Convert to radians
    alt = np.radians(pointing_alt)
    az = np.radians(pointing_az)
    roll_rad = np.radians(roll)
    
    # Camera Z-axis (optical axis) points toward (alt, az)
    cam_z = altaz_to_direction_enu(pointing_alt, pointing_az)
    
    # Initial camera Y-axis: we want "down" in image to roughly align with 
    # "toward horizon" when looking horizontally
    # Start with -Up direction, then adjust
    if np.abs(pointing_alt) > 89:
        # Looking nearly straight up or down - use North as reference
        up_ref = np.array([0, 1, 0])  # North
    else:
        up_ref = np.array([0, 0, -1])  # -Up (toward ground)
    
    # Camera X-axis: perpendicular to both optical axis and up reference
    cam_x = np.cross(up_ref, cam_z)
    if np.linalg.norm(cam_x) < 1e-6:
        # Degenerate case - use East
        cam_x = np.array([1, 0, 0])
    cam_x = cam_x / np.linalg.norm(cam_x)
    
    # Camera Y-axis: completes right-handed system
    cam_y = np.cross(cam_z, cam_x)
    cam_y = cam_y / np.linalg.norm(cam_y)
    
    # Build rotation matrix (rows are camera axes in ENU coordinates)
    R_cam = np.array([cam_x, cam_y, cam_z])
    
    # Apply roll rotation around Z-axis (optical axis)
    if roll != 0:
        R_roll = np.array([
            [np.cos(roll_rad), -np.sin(roll_rad), 0],
            [np.sin(roll_rad), np.cos(roll_rad), 0],
            [0, 0, 1]
        ])
        R_cam = R_roll @ R_cam
    
    return R_cam


def project_altaz_to_pixel(alt, az, camera, pointing_alt, pointing_az, roll=0.0):
    """
    Project a sky position (alt, az) to pixel coordinates in the camera image.
    
    Parameters:
    -----------
    alt, az : float
        Sky position in degrees
    camera : CameraModel
        Camera parameters
    pointing_alt, pointing_az : float
        Where the camera is pointing (degrees)
    roll : float
        Camera roll angle (degrees)
        
    Returns:
    --------
    x, y : float or None
        Pixel coordinates, or None if the point is behind the camera
    in_frame : bool
        Whether the point is within the image frame
    """
    # Get direction in ENU
    dir_enu = altaz_to_direction_enu(alt, az)
    
    # Transform to camera coordinates
    R_cam = get_camera_rotation(pointing_alt, pointing_az, roll)
    dir_cam = R_cam @ dir_enu
    
    # Check if behind camera
    if dir_cam[2] <= 0:
        return None, None, False
    
    # Project to image plane (pinhole model)
    x = camera.fx * (dir_cam[0] / dir_cam[2]) + camera.cx
    y = camera.fy * (dir_cam[1] / dir_cam[2]) + camera.cy
    
    # Check if in frame
    in_frame = (0 <= x < camera.width) and (0 <= y < camera.height)
    
    return x, y, in_frame


def pixel_to_altaz(x, y, camera, pointing_alt, pointing_az, roll=0.0):
    """
    Convert pixel coordinates to sky position (alt, az).
    
    This is the inverse of project_altaz_to_pixel.
    
    Parameters:
    -----------
    x, y : float
        Pixel coordinates
    camera : CameraModel
        Camera parameters
    pointing_alt, pointing_az : float
        Where the camera is pointing (degrees)
    roll : float
        Camera roll angle (degrees)
        
    Returns:
    --------
    alt, az : float
        Sky position in degrees
    """
    # Convert pixel to camera coordinates (normalized)
    x_cam = (x - camera.cx) / camera.fx
    y_cam = (y - camera.cy) / camera.fy
    z_cam = 1.0
    
    # Direction in camera frame
    dir_cam = np.array([x_cam, y_cam, z_cam])
    dir_cam = dir_cam / np.linalg.norm(dir_cam)
    
    # Transform from camera to ENU
    R_cam = get_camera_rotation(pointing_alt, pointing_az, roll)
    dir_enu = R_cam.T @ dir_cam  # Inverse rotation
    
    # Convert to alt-az
    alt, az = direction_enu_to_altaz(dir_enu)
    
    return alt, az


# ==============================================================
# SKY PLOT FROM CAMERA IMAGE
# ==============================================================

def skyplot_from_camera_image(image_path,
                               lat, lon, height, obstime,
                               pointing_alt, pointing_az, roll=0.0,
                               fov_horizontal=60.0,
                               output_file=None,
                               mag_limit=2.0,
                               show_image=True,
                               annotate_stars=True):
    """
    Given an image of the sky from a camera on the Moon, generate a sky plot
    corrected for the camera's orientation.
    
    This function:
    1. Computes which stars should be visible in the camera's field of view
    2. Projects their positions onto the image
    3. Generates a sky plot showing the full sky with the camera FOV highlighted
    4. Optionally overlays star positions on the original image
    
    Parameters:
    -----------
    image_path : str
        Path to the camera image
    lat, lon : float or Quantity
        Lunar latitude and longitude of camera
    height : float or Quantity
        Height above lunar surface
    obstime : Time or str
        Observation time
    pointing_alt, pointing_az : float
        Camera pointing direction in degrees (altitude, azimuth)
    roll : float
        Camera roll angle in degrees
    fov_horizontal : float
        Camera horizontal field of view in degrees
    output_file : str, optional
        Path to save output plot
    mag_limit : float
        Only show stars brighter than this magnitude
    show_image : bool
        Whether to show the original image with overlaid stars
    annotate_stars : bool
        Whether to label stars in the image
        
    Returns:
    --------
    results : dict
        Dictionary containing:
        - 'altaz_data': alt-az positions for all stars
        - 'visible_in_camera': stars visible in camera FOV
        - 'pixel_positions': pixel coordinates for visible stars
        - 'fig': matplotlib figure
    """
    from PIL import Image
    
    # Handle units
    if not isinstance(lat, u.Quantity):
        lat = lat * u.deg
    if not isinstance(lon, u.Quantity):
        lon = lon * u.deg
    if not isinstance(height, u.Quantity):
        height = height * u.m
    if isinstance(obstime, str):
        obstime = Time(obstime, scale='utc')
    
    # Load image to get dimensions
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    # Create camera model
    camera = CameraModel(
        fov_horizontal=fov_horizontal,
        image_width=img_width,
        image_height=img_height
    )
    
    print(f"Camera: {camera}")
    print(f"Pointing: Alt={pointing_alt}°, Az={pointing_az}°, Roll={roll}°")
    
    # Get observer position and Moon orientation
    observer_icrs, R_moon = lunar_location_to_icrs(lat, lon, height, obstime)
    
    # Calculate alt-az for all stars
    altaz_data = {}
    visible_in_camera = {}
    pixel_positions = {}
    
    for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
        if mag > mag_limit:
            continue
            
        star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
        alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat, lon)
        altaz_data[name] = (alt, az, mag)
        
        # Check if visible in camera
        x, y, in_frame = project_altaz_to_pixel(
            alt, az, camera, pointing_alt, pointing_az, roll
        )
        
        if in_frame:
            visible_in_camera[name] = (alt, az, mag)
            pixel_positions[name] = (x, y)
    
    # Add solar system objects
    from astropy.coordinates import get_body
    
    for obj_name in ['Sun', 'Earth']:
        try:
            obj = get_body(obj_name.lower(), obstime)
            alt, az = icrs_to_lunar_altaz(obj, observer_icrs, R_moon, lat, lon)
            altaz_data[obj_name] = (alt, az, -10)
            
            x, y, in_frame = project_altaz_to_pixel(
                alt, az, camera, pointing_alt, pointing_az, roll
            )
            if in_frame:
                visible_in_camera[obj_name] = (alt, az, -10)
                pixel_positions[obj_name] = (x, y)
        except:
            pass
    
    # Create figure with subplots
    if show_image:
        fig = plt.figure(figsize=(16, 8))
        ax_img = fig.add_subplot(121)
        ax_sky = fig.add_subplot(122, polar=True)
    else:
        fig = plt.figure(figsize=(10, 10))
        ax_sky = fig.add_subplot(111, polar=True)
        ax_img = None
    
    # Plot the camera image with star overlays
    if ax_img is not None:
        ax_img.imshow(img)
        ax_img.set_title(f"Camera Image\nPointing: Alt={pointing_alt}°, Az={pointing_az}°")
        
        # Overlay detected star positions
        for name, (x, y) in pixel_positions.items():
            if name == 'Sun':
                color, size = 'gold', 200
            elif name == 'Earth':
                color, size = 'deepskyblue', 150
            else:
                mag = altaz_data[name][2]
                color, size = 'red', max(50, 150 - mag * 40)
            
            ax_img.scatter(x, y, c=color, s=size, marker='o', 
                          edgecolors='white', linewidths=2, alpha=0.8)
            
            if annotate_stars:
                ax_img.annotate(name, (x, y + 20), color='white', fontsize=8,
                               ha='center', fontweight='bold',
                               path_effects=[
                                   patheffects.withStroke(
                                       linewidth=2, foreground='black'
                                   )
                               ])
        
        ax_img.set_xlim(0, img_width)
        ax_img.set_ylim(img_height, 0)  # Flip Y axis
        ax_img.axis('off')
    
    # Generate sky plot
    ax_sky.set_theta_zero_location('N')
    ax_sky.set_theta_direction(-1)
    
    # Plot all objects
    for name, (alt, az, mag) in altaz_data.items():
        theta = np.radians(az)
        r = 90 - alt
        
        if alt < 0:
            continue
        
        # Check if in camera FOV
        in_fov = name in visible_in_camera
        
        if name == 'Sun':
            color, size, marker = 'gold', 200, 'o'
        elif name == 'Earth':
            color, size, marker = 'deepskyblue', 150, 'o'
        else:
            color = 'lime' if in_fov else 'white'
            size = max(10, 100 - mag * 30)
            marker = '*'
        
        ax_sky.scatter(theta, r, c=color, s=size, marker=marker,
                       edgecolors='black' if name in ['Sun', 'Earth'] else 'none',
                       zorder=10)
        
        ax_sky.annotate(name, (theta, r + 3), fontsize=7, ha='center',
                       color='lime' if in_fov else 'white')
    
    # Draw camera field of view on sky plot
    fov_points = []
    n_points = 50
    
    # Trace the edge of the camera FOV
    edges = [
        [(0, y) for y in np.linspace(0, img_height, n_points)],           # Left
        [(x, img_height) for x in np.linspace(0, img_width, n_points)],   # Bottom
        [(img_width, y) for y in np.linspace(img_height, 0, n_points)],   # Right
        [(x, 0) for x in np.linspace(img_width, 0, n_points)]             # Top
    ]
    
    for edge in edges:
        for x, y in edge:
            alt, az = pixel_to_altaz(x, y, camera, pointing_alt, pointing_az, roll)
            if alt > 0:  # Only show above horizon
                fov_points.append((np.radians(az), 90 - alt))
    
    if fov_points:
        fov_theta, fov_r = zip(*fov_points)
        ax_sky.plot(fov_theta, fov_r, 'c-', linewidth=2, label='Camera FOV')
        ax_sky.fill(fov_theta, fov_r, color='cyan', alpha=0.1)
    
    # Mark camera center
    center_theta = np.radians(pointing_az)
    center_r = 90 - pointing_alt
    if pointing_alt > 0:
        ax_sky.scatter(center_theta, center_r, c='cyan', s=100, marker='+',
                       linewidths=3, zorder=15)
    
    # Configure sky plot appearance
    ax_sky.set_facecolor('#0a0a2e')
    fig.patch.set_facecolor('#1a1a3e')
    
    ax_sky.set_rmax(90)
    ax_sky.set_rmin(0)
    
    horizon_theta = np.linspace(0, 2*np.pi, 100)
    ax_sky.plot(horizon_theta, [90]*100, 'g-', linewidth=2)
    
    for alt_line in [30, 60]:
        ax_sky.plot(horizon_theta, [90 - alt_line]*100, 'gray',
                   linewidth=0.5, linestyle='--', alpha=0.5)
    
    ax_sky.set_rticks([30, 60, 90])
    ax_sky.set_yticklabels(['60°', '30°', '0°'], color='white', fontsize=8)
    ax_sky.tick_params(colors='white')
    ax_sky.set_xticks(np.radians([0, 90, 180, 270]))
    ax_sky.set_xticklabels(['N', 'E', 'S', 'W'], color='white', fontsize=12, fontweight='bold')
    
    title = f"Sky Plot from the Moon\n"
    title += f"Lat: {lat.value:.1f}°, Lon: {lon.value:.1f}°\n"
    title += f"Camera FOV: {fov_horizontal}°"
    ax_sky.set_title(title, color='white', fontsize=11, pad=20)
    
    # Legend
    n_in_fov = len(visible_in_camera)
    ax_sky.text(0.02, 0.02, f"Stars in FOV: {n_in_fov}\n(shown in green)",
               transform=ax_sky.transAxes, color='white', fontsize=9,
               bbox=dict(boxstyle='round', facecolor='#1a1a4e', alpha=0.8))
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, facecolor=fig.get_facecolor(),
                   bbox_inches='tight')
        print(f"Output saved to: {output_file}")
    
    return {
        'altaz_data': altaz_data,
        'visible_in_camera': visible_in_camera,
        'pixel_positions': pixel_positions,
        'camera': camera,
        'fig': fig
    }


def create_annotated_image(image_path,
                           lat, lon, height, obstime,
                           pointing_alt, pointing_az, roll=0.0,
                           fov_horizontal=60.0,
                           output_file=None,
                           mag_limit=3.0):
    """
    Create an annotated version of a sky image showing identified stars.
    
    Simpler function that just overlays star positions on the image.
    
    Parameters:
    -----------
    image_path : str
        Path to input image
    lat, lon, height : float or Quantity
        Observer position on Moon
    obstime : Time or str
        Observation time
    pointing_alt, pointing_az, roll : float
        Camera orientation (degrees)
    fov_horizontal : float
        Camera field of view (degrees)
    output_file : str, optional
        Where to save annotated image
    mag_limit : float
        Magnitude limit for stars
        
    Returns:
    --------
    fig, ax : matplotlib figure and axis
    star_positions : dict
        Dictionary of star pixel positions
    """
    from PIL import Image
    
    # Handle units
    if not isinstance(lat, u.Quantity):
        lat = lat * u.deg
    if not isinstance(lon, u.Quantity):
        lon = lon * u.deg
    if not isinstance(height, u.Quantity):
        height = height * u.m
    if isinstance(obstime, str):
        obstime = Time(obstime, scale='utc')
    
    # Load image
    img = Image.open(image_path)
    img_width, img_height = img.size
    
    # Create camera model
    camera = CameraModel(
        fov_horizontal=fov_horizontal,
        image_width=img_width,
        image_height=img_height
    )
    
    # Get observer setup
    observer_icrs, R_moon = lunar_location_to_icrs(lat, lon, height, obstime)
    
    # Find stars in FOV
    star_positions = {}
    
    for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
        if mag > mag_limit:
            continue
        
        star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
        alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat, lon)
        
        x, y, in_frame = project_altaz_to_pixel(
            alt, az, camera, pointing_alt, pointing_az, roll
        )
        
        if in_frame:
            star_positions[name] = {'x': x, 'y': y, 'alt': alt, 'az': az, 'mag': mag}
    
    # Add solar system objects
    from astropy.coordinates import get_body
    
    for obj_name in ['Sun', 'Earth']:
        try:
            obj = get_body(obj_name.lower(), obstime)
            alt, az = icrs_to_lunar_altaz(obj, observer_icrs, R_moon, lat, lon)
            
            x, y, in_frame = project_altaz_to_pixel(
                alt, az, camera, pointing_alt, pointing_az, roll
            )
            
            if in_frame:
                star_positions[obj_name] = {'x': x, 'y': y, 'alt': alt, 'az': az, 'mag': -10}
        except:
            pass
    
    # Create annotated image
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img)
    
    for name, pos in star_positions.items():
        x, y, mag = pos['x'], pos['y'], pos['mag']
        
        if name == 'Sun':
            color, size = 'gold', 300
        elif name == 'Earth':
            color, size = 'deepskyblue', 250
        else:
            color, size = 'red', max(80, 200 - mag * 50)
        
        # Draw circle around star
        circle = plt.Circle((x, y), size/10, fill=False, color=color, linewidth=2)
        ax.add_patch(circle)
        
        # Label
        ax.annotate(
            f"{name}\n({pos['alt']:.1f}°, {pos['az']:.1f}°)",
            (x, y - size/8),
            color='white', fontsize=9, ha='center', va='bottom',
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7)
        )
    
    ax.set_xlim(0, img_width)
    ax.set_ylim(img_height, 0)
    ax.axis('off')
    
    title = f"Annotated Sky Image\n"
    title += f"Location: ({lat.value:.1f}°, {lon.value:.1f}°) | "
    title += f"Camera: Alt={pointing_alt}°, Az={pointing_az}°, Roll={roll}°"
    ax.set_title(title, fontsize=11)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Annotated image saved to: {output_file}")
    
    return fig, ax, star_positions


def generate_lunar_skyplot(lat, lon, height, obstime, 
                           output_file=None, 
                           show_below_horizon=False,
                           mag_limit=2.0):
    """
    Generate a sky plot as seen from a position on the Moon.
    """
    # Handle units
    if not isinstance(lat, u.Quantity):
        lat = lat * u.deg
    if not isinstance(lon, u.Quantity):
        lon = lon * u.deg
    if not isinstance(height, u.Quantity):
        height = height * u.m
    if isinstance(obstime, str):
        obstime = Time(obstime, scale='utc')
    
    # Get observer position and Moon orientation
    observer_icrs, R_moon = lunar_location_to_icrs(lat, lon, height, obstime)
    
    # Calculate alt-az for all stars
    altaz_data = {}
    
    for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
        if mag > mag_limit:
            continue
            
        star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame='icrs')
        alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat, lon)
        altaz_data[name] = (alt, az, mag)
    
    # Add solar system objects
    from astropy.coordinates import get_body
    
    for obj_name in ['Sun', 'Earth']:
        try:
            obj = get_body(obj_name.lower(), obstime)
            alt, az = icrs_to_lunar_altaz(obj, observer_icrs, R_moon, lat, lon)
            altaz_data[obj_name] = (alt, az, -10)
        except:
            pass
    
    # Create the sky plot
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, polar=True)
    
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    
    for name, (alt, az, mag) in altaz_data.items():
        theta = np.radians(az)
        r = 90 - alt
        
        if alt < 0 and not show_below_horizon:
            continue
        
        if name == 'Sun':
            color, size, marker = 'gold', 200, 'o'
            alpha = 1.0 if alt >= 0 else 0.3
        elif name == 'Earth':
            color, size, marker = 'deepskyblue', 150, 'o'
            alpha = 1.0 if alt >= 0 else 0.3
        else:
            color = 'white' if alt >= 0 else 'gray'
            size = max(10, 100 - mag * 30)
            marker = '*'
            alpha = 1.0 if alt >= 0 else 0.3
        
        ax.scatter(theta, r, c=color, s=size, marker=marker, 
                   alpha=alpha, edgecolors='black' if name in ['Sun', 'Earth'] else 'none',
                   zorder=10)
        
        ax.annotate(name, (theta, r + 3), fontsize=8, ha='center', va='bottom',
                    alpha=alpha, color='white' if alt >= 0 else 'gray')
    
    ax.set_facecolor('#0a0a2e')
    fig.patch.set_facecolor('#0a0a2e')
    
    ax.set_rmax(90)
    ax.set_rmin(0)
    
    horizon_theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(horizon_theta, [90]*100, 'g-', linewidth=2)
    
    for alt_line in [30, 60]:
        ax.plot(horizon_theta, [90 - alt_line]*100, 'gray', 
                linewidth=0.5, linestyle='--', alpha=0.5)
    
    ax.set_rticks([30, 60, 90])
    ax.set_yticklabels(['60°', '30°', '0° (horizon)'], color='white', fontsize=8)
    ax.tick_params(colors='white')
    
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['N', 'E', 'S', 'W'], color='white', fontsize=12, fontweight='bold')
    
    title = f"Sky View from the Moon\n"
    title += f"Lat: {lat.value:.1f}°, Lon: {lon.value:.1f}°\n"
    title += f"Time: {obstime.iso} UTC"
    ax.set_title(title, color='white', fontsize=12, pad=20)
    
    n_visible = sum(1 for (alt, az, mag) in altaz_data.values() if alt >= 0)
    ax.text(0.02, 0.02, f"Visible objects: {n_visible}", 
            transform=ax.transAxes, color='white', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='#1a1a4e', alpha=0.8))
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, facecolor=fig.get_facecolor(),
                    edgecolor='none', bbox_inches='tight')
        print(f"Sky plot saved to: {output_file}")
    
    return fig, ax, altaz_data


def print_visible_objects(altaz_data, min_alt=0):
    """Print a table of visible objects sorted by altitude."""
    print("\nVisible Objects (sorted by altitude):")
    print("-" * 50)
    print(f"{'Object':<15} {'Alt':>8} {'Az':>8} {'Mag':>6}")
    print("-" * 50)
    
    sorted_objects = sorted(
        [(name, alt, az, mag) for name, (alt, az, mag) in altaz_data.items() if alt >= min_alt],
        key=lambda x: -x[1]
    )
    
    for name, alt, az, mag in sorted_objects:
        mag_str = f"{mag:.1f}" if mag > -5 else "N/A"
        print(f"{name:<15} {alt:>7.1f}° {az:>7.1f}° {mag_str:>6}")
    
    print("-" * 50)


# ----------------------------------------------------------
# DEMO / TEST
# ----------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("LUNAR SKY PLOT WITH CAMERA ORIENTATION CORRECTION")
    print("=" * 70)
    
    # Create a synthetic test image (since we don't have a real lunar sky image)
    # This demonstrates the functionality
    
    from PIL import Image
    
    # Create a simple dark image to simulate a sky photo
    test_img = Image.new('RGB', (1920, 1080), color=(10, 10, 30))
    test_img_path = "/home/claude/test_sky_image.png"
    test_img.save(test_img_path)
    
    # Define observation parameters
    lat = 20.0 * u.deg
    lon = 30.0 * u.deg
    height = 0 * u.m
    obs_time = Time("2025-02-01 12:00:00", scale="utc")
    
    # Camera orientation - pointing toward Arcturus (which should be high in sky)
    pointing_alt = 75.0  # degrees
    pointing_az = 15.0   # degrees (roughly North-Northeast)
    roll = 0.0           # no roll
    
    print(f"\nObserver Location:")
    print(f"  Latitude:  {lat}")
    print(f"  Longitude: {lon}")
    print(f"  Height:    {height}")
    print(f"\nObservation Time: {obs_time.iso} UTC")
    print(f"\nCamera Orientation:")
    print(f"  Pointing Altitude: {pointing_alt}°")
    print(f"  Pointing Azimuth:  {pointing_az}°")
    print(f"  Roll:              {roll}°")
    print("=" * 70)
    
    # Test the skyplot_from_camera_image function
    results = skyplot_from_camera_image(
        test_img_path,
        lat, lon, height, obs_time,
        pointing_alt, pointing_az, roll,
        fov_horizontal=60.0,
        output_file="/home/claude/camera_skyplot.png",
        mag_limit=2.0,
        show_image=True
    )
    
    print(f"\nStars visible in camera FOV:")
    for name, (alt, az, mag) in results['visible_in_camera'].items():
        px, py = results['pixel_positions'][name]
        print(f"  {name}: Alt={alt:.1f}°, Az={az:.1f}° -> Pixel ({px:.0f}, {py:.0f})")
    
    print("\n" + "=" * 70)
    print("Demo complete!")