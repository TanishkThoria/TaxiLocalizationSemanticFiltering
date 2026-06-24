import csv
import os
import pickle
import shutil
import time

import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from .generate_dataset import (
    ALL_DREFS,
    get_suitable_lines_and_length,
    interpolate_on_line,
    plot_trajectory_on_airport_map,
    screenshot_and_segmentation,
    wait_for_dref_update,
)
from pipeline_config import (
    DEFAULT_ICAO,
    load_config,
    make_run_output_dir,
    seed_rngs,
    write_run_manifest,
)
from .XplaneConnectX import XPlaneConnectX


# =====================================================================
# Controller gains and constants (tune these)
# =====================================================================
KP_THROTTLE = 0.15       # velocity error (m/s) -> throttle
THROTTLE_TRIM = 0.10     # baseline throttle to overcome ground friction
KP_HE = 0.05             # heading error (deg) -> rudder
KP_CTE = 0.05            # cross-track error (m) -> rudder
CONTROL_RATE_HZ = 10     # control loop frequency
MAX_CTE_ABORT = 15.0     # abort if aircraft drifts more than this (meters)
MIN_VELOCITY = 2.0       # m/s minimum taxi speed
MAX_VELOCITY = 7.0       # m/s maximum taxi speed
TOTAL_TIME = 10.0        # seconds per trajectory
RUDDER_TRIM = -0.2       # mild right rudder trim to encourage correction when drifting too far right


def clamp(value, min_val, max_val):
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def normalize_angle(angle_deg):
    """Normalize angle to [-180, 180] degrees."""
    return (angle_deg + 180) % 360 - 180


def get_initial_pos(xpc, suitable_lines, suitable_lines_length,
                    cte_range=[-1, 1], he_range=[-15, 15],
                    min_velocity=MIN_VELOCITY, max_velocity=MAX_VELOCITY,
                    total_time=TOTAL_TIME):
    """
    Use rejection sampling to find a valid initial position on a taxiway centerline.
    Places the aircraft once via DREFs, sets initial velocity, and returns state info.
    """

    # Rejection sampling
    while True:

        # Sample a random line segment, with probabilities proportional to length
        segment_idx = np.random.choice(
            np.arange(len(suitable_lines)),
            p=suitable_lines_length / suitable_lines_length.sum()
        )

        # Sample t in [0, 1]
        t = np.random.rand()

        # Interpolate position along line (always face forward)
        points = suitable_lines[segment_idx.item()]
        position, heading, direction, right = interpolate_on_line(points, t, sequential_collection=True)

        # Compute remaining distance along the line
        segment_lengths = np.linalg.norm(np.diff(np.array(points), axis=0), axis=1)
        total_length = segment_lengths.sum()
        remaining_length = total_length * (1.0 - t)

        # Sample velocity between min and max velocity and accept if the path is long enough
        velocity = np.random.uniform(min_velocity, max_velocity)
        if (velocity + 1) * total_time < remaining_length:
            break

    # Sample cross-track error and heading error perturbations
    cte = np.random.uniform(*cte_range)
    he = np.random.uniform(*he_range)

    # Compute perturbed position: offset by CTE along right vector
    x = position[0] + cte * right[0]
    y = position[1] + cte * right[1]
    z = position[2] + cte * right[2]
    phi = 0.0
    theta = 0.0
    psi = (heading + he) % 360

    # Pause sim and override physics for reliable repositioning.
    # With override_planepath, phi/theta/psi are the master orientation.
    # When we re-enable physics, q[] becomes master, so we set both.
    xpc.pauseSIM(True)
    xpc.sendDREF("sim/operation/override/override_planepath", 1)
    time.sleep(0.1)

    # Set position
    xpc.sendDREF("sim/flightmodel/position/local_x", x)
    xpc.sendDREF("sim/flightmodel/position/local_y", y)
    xpc.sendDREF("sim/flightmodel/position/local_z", z)

    # Set orientation via Euler angles (master when physics is overridden)
    xpc.sendDREF("sim/flightmodel/position/phi", phi)
    xpc.sendDREF("sim/flightmodel/position/theta", theta)
    xpc.sendDREF("sim/flightmodel/position/psi", psi)

    time.sleep(0.5)

    # Adjust for ground level (y_agl correction)
    y_agl = xpc.current_dref_values["sim/flightmodel/position/y_agl"]["value"]
    if y_agl is not None:
        xpc.sendDREF("sim/flightmodel/position/local_y", y - y_agl)

    # Set initial velocity along aircraft heading direction
    # X-Plane OpenGL: vx = East, vz = South (negative)
    psi_rad = np.radians(psi)
    vx_init = velocity * np.sin(psi_rad)
    vz_init = -velocity * np.cos(psi_rad)
    xpc.sendDREF("sim/flightmodel/position/local_vx", vx_init)
    xpc.sendDREF("sim/flightmodel/position/local_vy", 0.0)
    xpc.sendDREF("sim/flightmodel/position/local_vz", vz_init)

    # Zero all accelerations and angular rates
    xpc.sendDREF("sim/flightmodel/position/local_ax", 0.0)
    xpc.sendDREF("sim/flightmodel/position/local_ay", 0.0)
    xpc.sendDREF("sim/flightmodel/position/local_az", 0.0)
    xpc.sendDREF("sim/flightmodel/position/P", 0.0)
    xpc.sendDREF("sim/flightmodel/position/Q", 0.0)
    xpc.sendDREF("sim/flightmodel/position/R", 0.0)
    xpc.sendDREF("sim/flightmodel/position/P_dot", 0.0)
    xpc.sendDREF("sim/flightmodel/position/Q_dot", 0.0)
    xpc.sendDREF("sim/flightmodel/position/R_dot", 0.0)

    # Set quaternion to match Euler angles — q[] becomes master when physics resumes
    psi_half = np.radians(psi) / 2
    theta_half = np.radians(theta) / 2
    phi_half = np.radians(phi) / 2
    xpc.sendDREF("sim/flightmodel/position/q[0]",
                  np.cos(psi_half)*np.cos(theta_half)*np.cos(phi_half) + np.sin(psi_half)*np.sin(theta_half)*np.sin(phi_half))
    xpc.sendDREF("sim/flightmodel/position/q[1]",
                  np.cos(psi_half)*np.cos(theta_half)*np.sin(phi_half) - np.sin(psi_half)*np.sin(theta_half)*np.cos(phi_half))
    xpc.sendDREF("sim/flightmodel/position/q[2]",
                  np.cos(psi_half)*np.sin(theta_half)*np.cos(phi_half) + np.sin(psi_half)*np.cos(theta_half)*np.sin(phi_half))
    xpc.sendDREF("sim/flightmodel/position/q[3]",
                  -np.cos(psi_half)*np.sin(theta_half)*np.sin(phi_half) + np.sin(psi_half)*np.cos(theta_half)*np.cos(phi_half))

    # Re-enable physics before unpausing
    xpc.sendDREF("sim/operation/override/override_planepath", 0)

    # Release parking brake and set initial throttle
    xpc.sendCTRL(lat_control=0, lon_control=0, rudder_control=0,
                 throttle=THROTTLE_TRIM, gear=1, flaps=0,
                 speedbrakes=0, park_break=0)

    time.sleep(0.5)

    return {
        "segment_idx": segment_idx.item(),
        "t": t,
        "target_velocity": velocity,
        "position": np.array([x, y, z]),
        "heading": psi,
        "heading_centerline": heading,
        "direction": direction,
        "right": right,
        "cte_init": cte,
        "he_init": he,
        "points": points,
    }


def find_relevant_subline_with_error(aircraft_pos, aircraft_heading, suitable_lines):
    """
    Find the closest taxiway centerline segment to the aircraft and compute errors.

    Args:
        aircraft_pos: np.array([x, y, z]) in OpenGL coordinates
        aircraft_heading: heading in degrees [0, 360)
        suitable_lines: list of np.arrays, each (N, 3) of XYZ centerline points

    Returns:
        cte: signed cross-track error in meters (positive = right of centerline)
        he: heading error in degrees [-180, 180] (positive = clockwise from centerline)
        closest_info: dict with closest point, line index, distance, etc.
    """
    best_dist_sq = float('inf')
    best_cte = 0.0
    best_he = 0.0
    best_info = None

    ac_pos_2d = np.array([aircraft_pos[0], aircraft_pos[2]])  # x, z (horizontal plane)

    for line_idx, points in enumerate(suitable_lines):
        points = np.array(points)
        for seg_idx in range(len(points) - 1):
            p0 = points[seg_idx]
            p1 = points[seg_idx + 1]
            p0_2d = np.array([p0[0], p0[2]])
            p1_2d = np.array([p1[0], p1[2]])

            # Project aircraft onto segment [p0, p1]
            seg_vec = p1_2d - p0_2d
            seg_len_sq = np.dot(seg_vec, seg_vec)
            if seg_len_sq < 1e-10:
                continue  # degenerate segment

            alpha = np.dot(ac_pos_2d - p0_2d, seg_vec) / seg_len_sq
            alpha = clamp(alpha, 0.0, 1.0)

            # Closest point on segment
            closest_2d = p0_2d + alpha * seg_vec
            diff_2d = ac_pos_2d - closest_2d
            dist_sq = np.dot(diff_2d, diff_2d)

            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq

                # Direction vector of this segment
                direction_3d = p1 - p0
                direction_3d = direction_3d / np.linalg.norm(direction_3d)

                # Centerline heading (matching generate_dataset.py convention)
                centerline_heading = np.degrees(
                    np.arctan2(direction_3d[0], -direction_3d[2])
                ) % 360

                # Right vector (perpendicular, in horizontal plane)
                right_vector = np.cross(direction_3d, np.array([0, 1, 0]))

                # Signed CTE: project offset onto right vector
                offset_3d = aircraft_pos - (p0 + alpha * (p1 - p0))
                cte = np.dot(offset_3d, right_vector)

                # Heading error: aircraft heading minus centerline heading
                he = normalize_angle(aircraft_heading - centerline_heading)

                best_cte = cte
                best_he = he
                best_info = {
                    "line_idx": line_idx,
                    "seg_idx": seg_idx,
                    "alpha": alpha,
                    "closest_point": p0 + alpha * (p1 - p0),
                    "centerline_heading": centerline_heading,
                    "distance": np.sqrt(best_dist_sq),
                }

    return best_cte, best_he, best_info


def controller(current_velocity, target_velocity, heading_error, crosstrack_error):
    """
    Simple P-controller for ground taxi.

    Args:
        current_velocity: current ground speed in m/s
        target_velocity: desired ground speed in m/s
        heading_error: degrees [-180, 180] (positive = clockwise from centerline)
        crosstrack_error: meters (positive = right of centerline)

    Returns:
        throttle: float in [0, 1]
        rudder: float in [-1, 1]
    """
    # Longitudinal control: throttle
    velocity_error = target_velocity - current_velocity
    throttle = clamp(KP_THROTTLE * velocity_error + THROTTLE_TRIM, 0.0, 1.0)

    # Lateral control: rudder
    # Positive HE (aircraft points right of centerline) -> need left rudder (negative)
    # Positive CTE (aircraft is right of centerline) -> need left rudder (negative)
    # Add a mild positive gain to the right side to encourage correction when drifting too far right

    rudder = clamp(-(KP_HE * heading_error + KP_CTE * crosstrack_error + RUDDER_TRIM), -1.0, 1.0)

    return throttle, rudder


def set_up_xplane_connectx(apt, line_length_threshold=10):
    """
    Initialize XPlaneConnectX, subscribe to DREFs, and filter taxiway centerlines.
    """
    xpc = XPlaneConnectX()
    xpc.subscribeDREFs(ALL_DREFS)

    suitable_lines, suitable_lines_length = get_suitable_lines_and_length(apt, line_length_threshold)

    return xpc, suitable_lines, suitable_lines_length


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Collect controller-driven taxi trajectory sequences from X-Plane.")
    parser.add_argument("--config", default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--icao", help="Airport code (default: config icao).")
    parser.add_argument("--n-trajectories", type=int, default=1000)
    parser.add_argument("--output-dir",
                        help="Output dir (default: timestamped run dir under paths.dataset_generation_root).")
    parser.add_argument("--seed", type=int,
                        help="Optional seed; per-trajectory effective seed = seed + traj_idx.")
    parser.add_argument("--airport-pkl", help="Airport pickle (default: paths.airport_pkl).")
    args = parser.parse_args()

    config = load_config(args.config)
    icao = args.icao or config.get("icao", DEFAULT_ICAO)
    airport_pkl = args.airport_pkl or config["paths"]["airport_pkl"]
    data_gen_seed = args.seed
    n_trajectories = args.n_trajectories

    with open(airport_pkl, "rb") as handle:
        apt = pickle.load(handle)

    if args.output_dir:
        filepath = Path(args.output_dir)
        filepath.mkdir(parents=True, exist_ok=True)
    else:
        filepath = make_run_output_dir(
            config["paths"]["dataset_generation_root"], "xplane_trajectory_datasets"
        )
    manifest_path = write_run_manifest(
        filepath,
        mode="trajectory",
        icao=icao,
        data_gen_seed=data_gen_seed,
        n_trajectories=n_trajectories,
        control_rate_hz=CONTROL_RATE_HZ,
        total_time_s=TOTAL_TIME,
        output_dir=str(filepath),
        seed_note="Per-trajectory offset: effective_seed = data_gen_seed + traj_idx (when seed set).",
    )
    print(f"Run manifest: {manifest_path}")
    if data_gen_seed is not None:
        print(f"seed={data_gen_seed} (per-trajectory effective seed = seed + traj_idx)")

    xpc, suitable_lines, suitable_lines_length = set_up_xplane_connectx(apt)

    # Wait for DREF subscriptions to start receiving data
    try:
        wait_for_dref_update(xpc, "sim/flightmodel/position/local_x", ts_before=None, timeout=10.0)
    except TimeoutError:
        print("ERROR: X-Plane DREF subscriptions not responding after 10s. "
              "Is X-Plane running with the plugin loaded?")
        raise

    dt = 1.0 / CONTROL_RATE_HZ
    capture_interval = 1  # capture screenshot every N control steps

    for traj_idx in tqdm(range(n_trajectories), desc="Trajectories"):

        print(f"\n=== Starting trajectory {traj_idx} ===")

        # Create per-trajectory directory
        traj_dir = Path(filepath) / f"trajectory_{str(traj_idx).zfill(8)}"

        # Retry loop: keep resampling until we get a full-length trajectory
        while True:
            if data_gen_seed is not None:
                seed_rngs(data_gen_seed, traj_idx)

            # Clean up any previous (failed) attempt
            if traj_dir.exists():
                shutil.rmtree(traj_dir)
            os.makedirs(traj_dir, exist_ok=True)

            # --- Phase 1: Initialize aircraft position (one-time placement) ---
            init_state = get_initial_pos(xpc, suitable_lines, suitable_lines_length)
            target_velocity = init_state["target_velocity"]

            print(f"Trajectory {traj_idx}: target_vel={target_velocity:.2f} m/s, "
                  f"cte_init={init_state['cte_init']:.2f}m, "
                  f"he_init={init_state['he_init']:.2f}deg")

            # Set weather/time conditions (following generate_dataset_sequence pattern)
            weather_setting = np.random.randint(0, 9)
            local_time_s = np.random.uniform(9 * 3600, 15 * 3600)
            local_date_days = np.random.randint(0, 366)
            runway_condition = np.random.randint(0, 16)

            xpc.sendDREF("sim/weather/region/weather_preset", weather_setting)
            xpc.sendDREF("sim/time/local_date_days", local_date_days)
            xpc.sendDREF("sim/weather/region/runway_friction", runway_condition)

            current_zulu = xpc.current_dref_values["sim/time/zulu_time_sec"]["value"]
            current_local = xpc.current_dref_values["sim/time/local_time_sec"]["value"]
            if current_zulu is not None and current_local is not None:
                tz_delta = current_local - current_zulu
                new_utc = (local_time_s - tz_delta) % 86400
                xpc.sendDREF("sim/time/zulu_time_sec", new_utc)

            xpc.sendCMND("sim/operation/regen_weather")
            time.sleep(2)  # wait for weather to generate

            # --- Phase 2: Real-time control loop ---
            meta_data = []
            max_steps = int(TOTAL_TIME * CONTROL_RATE_HZ) + 50  # extra margin

            time.sleep(2.0)

            for step in range(max_steps):
                ts_before = xpc.current_dref_values["sim/flightmodel/position/local_x"]["timestamp"]
                xpc.pauseSIM(False)  # Ensure unpaused for next iteration
                time.sleep(0.1)  # let sim advance one frame
                xpc.pauseSIM(True)
                wait_for_dref_update(xpc, "sim/flightmodel/position/local_x", ts_before, timeout=5.0)

                # Read current state from subscribed DREFs
                ac_x = xpc.current_dref_values["sim/flightmodel/position/local_x"]["value"]
                ac_y = xpc.current_dref_values["sim/flightmodel/position/local_y"]["value"]
                ac_z = xpc.current_dref_values["sim/flightmodel/position/local_z"]["value"]
                ac_psi = xpc.current_dref_values["sim/flightmodel/position/psi"]["value"]
                ac_vx = xpc.current_dref_values["sim/flightmodel/position/local_vx"]["value"]
                ac_vz = xpc.current_dref_values["sim/flightmodel/position/local_vz"]["value"]
                ac_ax = xpc.current_dref_values["sim/flightmodel/position/local_ax"]["value"]
                ac_az = xpc.current_dref_values["sim/flightmodel/position/local_az"]["value"]

                # Skip if DREFs not yet populated
                if any(v is None for v in [ac_x, ac_y, ac_z, ac_psi, ac_vx, ac_vz, ac_ax, ac_az]):
                    time.sleep(dt)
                    continue

                aircraft_pos = np.array([ac_x, ac_y, ac_z])

                # Compute ground speed (horizontal plane)
                current_velocity = np.sqrt(ac_vx**2 + ac_vz**2)

                # Compute errors relative to closest centerline
                cte, he, closest_info = find_relevant_subline_with_error(
                    aircraft_pos, ac_psi, suitable_lines
                )

                # Check abort condition
                if closest_info is not None and closest_info["distance"] > MAX_CTE_ABORT:
                    print(f"  ABORT: Aircraft drifted {closest_info['distance']:.1f}m from centerline")
                    break

                # Compute control commands
                throttle, rudder = controller(current_velocity, target_velocity, he, cte)

                # Send control commands (ground taxi: no ailerons, no elevator)
                xpc.sendCTRL(
                    lat_control=0.0,
                    lon_control=0.0,
                    rudder_control=rudder,
                    throttle=throttle,
                    gear=1,
                    flaps=0.0,
                    speedbrakes=0.0,
                    park_break=0.0
                )

                print(f"Step {step}: pos=({ac_x:.1f}, {ac_y:.1f}, {ac_z:.1f}), "
                      f"psi={ac_psi:.1f}deg, vel={current_velocity:.1f}m/s, "
                      f"cte={cte:.2f}m, he={he:.2f}deg, "
                      f"throttle={throttle:.2f}, rudder={rudder:.2f}")

                # Capture data periodically
                if step % capture_interval == 0:
                    frame_idx = step // capture_interval

                    for attempt in range(5):
                        try:
                            screenshot_and_segmentation(apt, xpc, str(traj_dir), frame_idx)
                            break
                        except OSError:
                            if attempt < 4:
                                time.sleep(2)
                            else:
                                print(f"Warning: screenshot failed for frame {frame_idx} after 5 attempts")

                    # Record metadata
                    meta = {
                        "id": str(frame_idx).zfill(8),
                        "step": step,
                        "timestamp": time.time(),
                        "x": ac_x,
                        "y": ac_y,
                        "z": ac_z,
                        "psi": ac_psi,
                        "vx": ac_vx,
                        "vz": ac_vz,
                        "ax": ac_ax,
                        "az": ac_az,
                        "cte": cte,
                        "he": he,
                        "velocity": current_velocity,
                        "target_velocity": target_velocity,
                        "throttle": throttle,
                        "rudder": rudder,
                        "centerline_heading": closest_info["centerline_heading"] if closest_info else None,
                        "closest_point_x": closest_info["closest_point"][0] if closest_info else None,
                        "closest_point_z": closest_info["closest_point"][2] if closest_info else None,
                        "line_idx": closest_info["line_idx"] if closest_info else None,
                        "seg_idx": closest_info["seg_idx"] if closest_info else None,
                        "seg_alpha": closest_info["alpha"] if closest_info else None,
                        "weather_setting": weather_setting,
                        "local_time_sec": local_time_s,
                        "local_date_days": local_date_days,
                        "runway_condition": runway_condition,
                    }
                    meta_data.append(meta)

                    # Log full flight data + computed centerline info
                    flight_data = {k: xpc.current_dref_values[k]["value"]
                                   for k in xpc.current_dref_values.keys()}
                    flight_data["cte"] = cte
                    flight_data["he"] = he
                    flight_data["centerline_heading"] = closest_info["centerline_heading"] if closest_info else None
                    flight_data["closest_point_x"] = closest_info["closest_point"][0] if closest_info else None
                    flight_data["closest_point_z"] = closest_info["closest_point"][2] if closest_info else None
                    flight_data["line_idx"] = closest_info["line_idx"] if closest_info else None
                    flight_data["seg_idx"] = closest_info["seg_idx"] if closest_info else None
                    flight_data["seg_alpha"] = closest_info["alpha"] if closest_info else None
                    metadata_filename = traj_dir / "metadata.csv"
                    if metadata_filename.exists():
                        with open(metadata_filename, mode='a', newline='') as csvfile:
                            writer = csv.DictWriter(csvfile, fieldnames=flight_data.keys())
                            writer.writerow(flight_data)
                    else:
                        with open(metadata_filename, mode='w', newline='') as csvfile:
                            writer = csv.DictWriter(csvfile, fieldnames=flight_data.keys())
                            writer.writeheader()
                            writer.writerow(flight_data)


            # --- Phase 3: Cleanup after trajectory ---
            xpc.pauseSIM(True)

            # Zero out controls, engage parking brake
            xpc.sendCTRL(lat_control=0, lon_control=0, rudder_control=0,
                         throttle=0, gear=1, flaps=0, speedbrakes=0, park_break=1)

            # Save trajectory metadata
            if len(meta_data) > 0:
                with open(traj_dir / "metadata_short.csv", mode="w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=meta_data[0].keys())
                    writer.writeheader()
                    writer.writerows(meta_data)

                plot_trajectory_on_airport_map(apt, meta_data, str(traj_dir), show_plot=False)

            # --- Phase 4: Validate trajectory has exactly max_steps frames ---
            # Count rows in metadata_short.csv (excluding header)
            metadata_short_path = traj_dir / "metadata_short.csv"
            metadata_path = traj_dir / "metadata.csv"
            short_csv_lines = 0
            full_csv_lines = 0
            if metadata_short_path.exists():
                with open(metadata_short_path, "r") as f:
                    short_csv_lines = sum(1 for _ in f) - 1  # subtract header
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    full_csv_lines = sum(1 for _ in f) - 1  # subtract header

            # Count image files (PNG files in trajectory directory)
            n_image_files = len(list(traj_dir.glob("*.png")))

            if short_csv_lines == max_steps and full_csv_lines == max_steps:
                print(f"  Completed trajectory {traj_idx}: {short_csv_lines} frames captured "
                      f"({n_image_files} images, {full_csv_lines} metadata rows) — OK")
                break  # trajectory is valid, move to next
            else:
                print(f"  INCOMPLETE trajectory {traj_idx}: "
                      f"metadata_short={short_csv_lines}, metadata={full_csv_lines}, "
                      f"images={n_image_files} (expected {max_steps}). "
                      f"Resampling initial conditions and retrying...")


if __name__ == "__main__":
    main()
