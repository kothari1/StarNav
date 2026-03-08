"""Generate report-ready plots for the improved StarNav module.

Outputs are written to Output/Report_plots/.

Plots:
- synthetic_input.png: raw synthetic image
- detected_vs_predicted_overlay.png: detected centroids + predicted star labels at estimated pose
- likelihood_heatmap.png: weighted likelihood over the 2D area of interest
- likelihood_surface.png: 3D surface of the same likelihood grid
- region_summary.png: region + true/estimated markers
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial.distance import cdist

from astropy.time import Time
from astropy import units as u
from astropy.coordinates import SkyCoord

from lunar_sky_model import BRIGHT_STARS, CameraModel, project_altaz_to_pixel
from lunar_sky_model import lunar_location_to_icrs, icrs_to_lunar_altaz

from localization import ImprovedLunarLocalizer, lat_lon_distance_km


@dataclass
class Scenario:
    region_lat: float = 10.0
    region_lon: float = 20.0
    region_radius_km: float = 200.0
    true_lat: float = 11.0
    true_lon: float = 19.2
    fov_deg: float = 80.0
    image_size: tuple[int, int] = (1024, 1024)
    camera_alt: float = 30.0
    camera_az: float = 45.0
    camera_roll: float = 0.0
    mag_limit: float = 3.5


def create_synthetic_image(scn: Scenario):
    """Small inlined copy of the improved test's image generation."""
    w, h = scn.image_size
    img_array = np.ones((h, w, 3), dtype=np.uint8) * 20

    obstime = Time.now()
    lat_u = scn.true_lat * u.deg
    lon_u = scn.true_lon * u.deg
    height = 0 * u.m

    observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, obstime)
    camera = CameraModel(fov_horizontal=scn.fov_deg, image_width=w, image_height=h)

    star_data = {}
    for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
        if mag > scn.mag_limit:
            continue
        star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame="icrs")
        alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
        x, y, in_frame = project_altaz_to_pixel(
            alt,
            az,
            camera,
            scn.camera_alt,
            scn.camera_az,
            scn.camera_roll,
        )
        if not in_frame:
            continue

        x = int(np.clip(x, 0, w - 1))
        y = int(np.clip(y, 0, h - 1))
        brightness = max(200, 255 - int(mag * 15))

        for dy in range(-8, 9):
            for dx in range(-8, 9):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    dist = np.sqrt(dx * dx + dy * dy)
                    if dist <= 6:
                        falloff = np.exp(-(dist * dist) / 4.0)
                        new_val = int(brightness * falloff)
                        img_array[ny, nx] = [new_val, new_val, new_val]

        star_data[name] = {"x": x, "y": y, "alt": float(alt), "az": float(az), "mag": mag}

    return img_array, star_data, obstime


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_rgb(path: str, rgb: np.ndarray) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


def draw_overlay(
    img_rgb: np.ndarray,
    detected_pixels: list[tuple[int, int]] | None,
    predicted_named_pixels: list[tuple[int, int, str]] | None,
    title_lines: list[str],
    out_path: str,
) -> None:
    overlay = img_rgb.copy()

    if predicted_named_pixels:
        for x, y, name in predicted_named_pixels:
            cv2.circle(overlay, (x, y), 8, (255, 60, 60), 2)
            cv2.putText(
                overlay,
                name,
                (x + 10, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 140, 140),
                1,
                cv2.LINE_AA,
            )

    if detected_pixels:
        for x, y in detected_pixels:
            cv2.circle(overlay, (x, y), 6, (60, 255, 60), 2)

    y0 = 24
    for line in title_lines:
        cv2.putText(
            overlay,
            line,
            (18, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )
        y0 += 24

    save_rgb(out_path, overlay)


def predicted_star_pixels_at_location(scn: Scenario, lat: float, lon: float, obstime: Time):
    """Predict star pixels (and names) for a given location and camera pointing."""
    w, h = scn.image_size
    camera = CameraModel(fov_horizontal=scn.fov_deg, image_width=w, image_height=h)

    lat_u = lat * u.deg
    lon_u = lon * u.deg
    height = 0 * u.m
    observer_icrs, R_moon = lunar_location_to_icrs(lat_u, lon_u, height, obstime)

    preds = []
    for name, (ra_hr, dec_deg, mag) in BRIGHT_STARS.items():
        if mag > scn.mag_limit:
            continue
        star = SkyCoord(ra=ra_hr * u.hourangle, dec=dec_deg * u.deg, frame="icrs")
        alt, az = icrs_to_lunar_altaz(star, observer_icrs, R_moon, lat_u, lon_u)
        x, y, in_frame = project_altaz_to_pixel(
            alt,
            az,
            camera,
            scn.camera_alt,
            scn.camera_az,
            scn.camera_roll,
        )
        if not in_frame:
            continue
        x = int(np.clip(x, 0, w - 1))
        y = int(np.clip(y, 0, h - 1))
        preds.append((x, y, name))

    return preds


def match_detected_to_predicted(
    detected: list[tuple[int, int]],
    predicted: list[tuple[int, int, str]],
    max_px: float = 18.0,
    max_labels: int = 20,
):
    """Greedy nearest-neighbor matching in pixel space for labeling."""
    if not detected or not predicted:
        return []

    det = np.array(detected, dtype=float)
    pred_xy = np.array([(x, y) for x, y, _ in predicted], dtype=float)

    dists = cdist(det, pred_xy)
    used_pred = set()
    labels = []

    for i in range(det.shape[0]):
        j = int(np.argmin(dists[i]))
        if dists[i, j] > max_px:
            continue
        if j in used_pred:
            continue
        used_pred.add(j)
        x, y = int(predicted[j][0]), int(predicted[j][1])
        name = predicted[j][2]
        labels.append((x, y, name))
        if len(labels) >= max_labels:
            break

    return labels


def make_likelihood_grids(particles: np.ndarray, weights: np.ndarray, bins: int = 60):
    lats = particles[:, 0]
    lons = particles[:, 1]

    lat_edges = np.linspace(lats.min(), lats.max(), bins + 1)
    lon_edges = np.linspace(lons.min(), lons.max(), bins + 1)

    H, _, _ = np.histogram2d(lats, lons, bins=[lat_edges, lon_edges], weights=weights)
    H = H / (H.max() + 1e-12)

    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])

    return lat_centers, lon_centers, H


def main():
    scn = Scenario()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "Output", "Report_plots")
    ensure_dir(out_dir)

    img_rgb, star_data, obstime = create_synthetic_image(scn)
    input_path = os.path.join(out_dir, "synthetic_input.png")
    save_rgb(input_path, img_rgb)

    localizer = ImprovedLunarLocalizer(
        region_center_lat=scn.region_lat,
        region_center_lon=scn.region_lon,
        region_radius_km=scn.region_radius_km,
    )

    camera_params = {"altitude": scn.camera_alt, "azimuth": scn.camera_az, "roll": scn.camera_roll}

    mean_loc, cov = localizer.run_particle_filter(
        img_rgb,
        obstime,
        n_particles=2000,
        camera_params=camera_params,
    )

    if mean_loc is None:
        raise RuntimeError("Localization returned None")

    err_km = lat_lon_distance_km(scn.true_lat, scn.true_lon, float(mean_loc[0]), float(mean_loc[1]))

    # Overlay: detected centroids + predicted star labels at estimated location
    predicted = predicted_star_pixels_at_location(scn, float(mean_loc[0]), float(mean_loc[1]), obstime)
    detected_pixels = list(localizer.last_star_pixels or [])
    labels = match_detected_to_predicted(detected_pixels, predicted)

    overlay_path = os.path.join(out_dir, "detected_vs_predicted_overlay.png")
    draw_overlay(
        img_rgb,
        detected_pixels=detected_pixels,
        predicted_named_pixels=labels,
        title_lines=[
            "StarNav overlay (green=detected, red=labeled prediction)",
            f"True: ({scn.true_lat:.3f}, {scn.true_lon:.3f})  Est: ({mean_loc[0]:.3f}, {mean_loc[1]:.3f})",
            f"Error: {err_km:.1f} km",
        ],
        out_path=overlay_path,
    )

    # Likelihood plots
    particles = localizer.last_particles
    weights = localizer.last_weights
    if particles is None or weights is None:
        raise RuntimeError("No particles/weights captured; cannot plot likelihood")

    lat_c, lon_c, H = make_likelihood_grids(particles, weights, bins=70)

    # Heatmap
    heatmap_path = os.path.join(out_dir, "likelihood_heatmap.png")
    plt.figure(figsize=(7.2, 5.6))
    plt.imshow(
        H.T,
        origin="lower",
        aspect="auto",
        extent=[lat_c.min(), lat_c.max(), lon_c.min(), lon_c.max()],
        cmap="viridis",
    )
    plt.colorbar(label="Normalized likelihood")
    plt.scatter([scn.true_lat], [scn.true_lon], c="red", s=50, marker="x", label="True")
    plt.scatter([float(mean_loc[0])], [float(mean_loc[1])], c="white", s=40, marker="o", label="Estimated")
    plt.xlabel("Latitude (deg)")
    plt.ylabel("Longitude (deg)")
    plt.title("StarNav likelihood over 200 km region")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=180)
    plt.close()

    # 3D surface
    surface_path = os.path.join(out_dir, "likelihood_surface.png")
    Lon, Lat = np.meshgrid(lon_c, lat_c)
    fig = plt.figure(figsize=(8.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(Lat, Lon, H, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("Latitude (deg)")
    ax.set_ylabel("Longitude (deg)")
    ax.set_zlabel("Normalized likelihood")
    ax.set_title("StarNav likelihood surface")
    plt.tight_layout()
    plt.savefig(surface_path, dpi=180)
    plt.close(fig)

    # Region summary plot
    summary_path = os.path.join(out_dir, "region_summary.png")
    plt.figure(figsize=(6.8, 5.4))
    plt.scatter(particles[:, 0], particles[:, 1], c=weights, s=8, cmap="viridis", alpha=0.8)
    plt.colorbar(label="Particle weight")
    plt.scatter([scn.region_lat], [scn.region_lon], c="cyan", s=70, marker="+", label="Region center")
    plt.scatter([scn.true_lat], [scn.true_lon], c="red", s=60, marker="x", label="True")
    plt.scatter([float(mean_loc[0])], [float(mean_loc[1])], c="white", s=45, marker="o", label="Estimated")
    plt.xlabel("Latitude (deg)")
    plt.ylabel("Longitude (deg)")
    plt.title(f"Particles in ROI (error {err_km:.1f} km)")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=180)
    plt.close()

    print("\nSaved report plots to:")
    for p in [input_path, overlay_path, heatmap_path, surface_path, summary_path]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
