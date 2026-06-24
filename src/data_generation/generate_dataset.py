import csv
import datetime
import os
import pickle
import shutil
import sys
import time
from collections import namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from tqdm import tqdm

from .helpers import *
from .overlay_segmentation import overlay_mask
from .plot_airport_xyz import plot_pavement, plot_runways, plot_lines
from .render_moderngl_xyz import render_pavement, render_lines, render_runway
from pipeline_config import (
    DEFAULT_ICAO,
    load_config,
    make_run_output_dir,
    seed_rngs,
    write_run_manifest,
)
from .XplaneConnectX import XPlaneConnectX

# Compatibility fix for unpickling old files
sys.modules['helpers'] = sys.modules['data_generation.helpers']

# Create named tuple with xpc info
xpcInfo = namedtuple('xpcInfo', ['x', 'y', 'z', 'latitude', 'longitude', 'elevation', 'phi', 'theta', 'psi', 'he', 'cte'])

ZFILL = 8   # number of characters for file identifier

# Timing constants (seconds) -- tune based on empirical testing
SCENE_SETTLE_FIRST = 1.0       # scene settle time when position changed
SCENE_SETTLE_SUBSEQUENT = 0.5  # scene settle time when only weather/time changed
WEATHER_SETTLE_BUFFER = 0.5    # buffer after weather regen confirmed

ALL_DREFS = [("sim/flightmodel/position/latitude", 10),
             ("sim/flightmodel/position/longitude", 10),
             ("sim/flightmodel/position/elevation", 10),
             ("sim/flightmodel/position/local_x", 10),
             ("sim/flightmodel/position/local_y", 10),
             ("sim/flightmodel/position/local_z", 10),
             ("sim/flightmodel/position/local_vx", 10),
             ("sim/flightmodel/position/local_vy", 10),
             ("sim/flightmodel/position/local_vz", 10),
             ("sim/flightmodel/position/local_ax", 10),
             ("sim/flightmodel/position/local_ay", 10),
             ("sim/flightmodel/position/local_az", 10),
             ("sim/flightmodel/position/phi", 10),
             ("sim/flightmodel/position/theta", 10),
             ("sim/flightmodel/position/psi", 10),
             ("sim/flightmodel/position/P", 10),
             ("sim/flightmodel/position/Q", 10),
             ("sim/flightmodel/position/R", 10),
             ("sim/flightmodel/position/P_dot", 10),
             ("sim/flightmodel/position/Q_dot", 10),
             ("sim/flightmodel/position/R_dot", 10),
             ("sim/flightmodel/position/y_agl", 10),
             ("sim/time/zulu_time_sec", 10),
             ("sim/time/local_time_sec", 10),
             ("sim/graphics/view/window_width", 1),
             ("sim/graphics/view/window_height", 1)] + \
            [(f"sim/graphics/view/projection_matrix_3d[{i}]", 10) for i in range(16)] + \
            [(f"sim/graphics/view/acf_matrix[{i}]", 10) for i in range(16)] + \
            [(f"sim/graphics/view/world_matrix[{i}]", 10) for i in range(16)]


def get_suitable_lines_and_length(apt, line_length_threshold=10):
    """Get all taxiway centerlines that exceed a minimum length threshold.

    Args:
        apt: Airport to extract taxiway centerlines from.
        line_length_threshold: Minimum line length for aircraft placement.
    """
    twy_center_line_codes = ["1",]
    suitable_lines = []
    suitable_lines_length = []
    for lr in apt.line_records:
        if lr.line_type in twy_center_line_codes:
            xs,ys,zs = lr.convert2lines(lr.nodes)
            points = np.stack([np.stack(xs), np.stack(ys), np.stack(zs)], axis=1)
            points_diff = np.diff(points, axis=0)
            segment_length = np.linalg.norm(points_diff, axis=1)
            line_length = segment_length.sum()
            if line_length >= line_length_threshold:
                suitable_lines.append(points)
                suitable_lines_length.append(line_length.item())
    suitable_lines_length = np.array(suitable_lines_length)

    return suitable_lines, suitable_lines_length

def wait_for_dref_update(xpc, dref_key, ts_before, timeout=5.0):
    """Poll until a DREF's timestamp is newer than ts_before. Returns the updated value."""
    for _ in range(int(timeout / 0.1)):
        ts = xpc.current_dref_values[dref_key]["timestamp"]
        if ts is not None and (ts_before is None or ts > ts_before):
            return xpc.current_dref_values[dref_key]["value"]
        time.sleep(0.1)
    raise TimeoutError(f"DREF '{dref_key}' did not update within {timeout}s")

def screenshot_and_segmentation(apt:Airport, xpc:XPlaneConnectX, dataset_dir:str, counter:int, xplane_directory=None, scene_settle_time=3.0):
    # X-Plane install dir (where Output/screenshots lives).
    if xplane_directory is None:
        xplane_directory = "~/X-Plane 12/"
    # step 0: create dataset directory if not already existent
    image_dir = Path(dataset_dir) / Path("rgb")
    segmentation_dir = Path(dataset_dir) / Path("segmentation")
    overlay_dir = Path(dataset_dir) / Path("overlay")
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(segmentation_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)
        
    # step 1: pause the sim
    xpc.pauseSIM(True)
    file_stem = str(counter).zfill(ZFILL)
    
    # check that timestamps have been at least updated once
    required_keys = [f"sim/graphics/view/projection_matrix_3d[{i}]" for i in range(16)] + [f"sim/graphics/view/world_matrix[{i}]" for i in range(16)] 
    initial_time_stamps = [xpc.current_dref_values[k]["timestamp"] for k in required_keys]
    while True:
        current_time_stamps = [xpc.current_dref_values[k]["timestamp"] for k in required_keys]
        if all([cts > its for cts,its in zip(current_time_stamps, initial_time_stamps)]):
            break
        else:
            time.sleep(0.1)
    time.sleep(scene_settle_time)
    # step 3: get projection matrix, view matrix, width, and height
    width = int(xpc.current_dref_values["sim/graphics/view/window_width"]["value"])
    height = int(xpc.current_dref_values["sim/graphics/view/window_height"]["value"])
    projection_matrix = np.array([xpc.current_dref_values[f"sim/graphics/view/projection_matrix_3d[{i}]"]["value"] for i in range(16)]).reshape(4,4)
    view_matrix = np.array([xpc.current_dref_values[f"sim/graphics/view/world_matrix[{i}]"]["value"] for i in range(16)]).reshape(4,4)
    
    # step 4: create segmentation maps and save as categories: taxiway center lines, hold short lines, other lines, pavement/runways, background
    twy_center_line_codes = ["1",]    #list that contains all the line types that are considered taxiway center lines
    hold_short_line_codes = ["54", "56"]
    other_line_codes = list(LINE_TYPE_CODES.keys()) # get all line codes from the defintions in helpers.py
    other_line_codes = [code for code in other_line_codes if code not in twy_center_line_codes + hold_short_line_codes] 
    
    # render taxiway center lines
    mask_twy_center = render_lines(apt.line_records, twy_center_line_codes, view_matrix, projection_matrix, width, height)
    
    # render hold short lines
    mask_hold_short = render_lines(apt.line_records, hold_short_line_codes, view_matrix, projection_matrix, width, height)
    
    # render other line types
    mask_other_lines = render_lines(apt.line_records, other_line_codes, view_matrix, projection_matrix, width, height)
    
    # render pavement and runway
    mask_pvt = render_pavement(apt.pavement_records, view_matrix, projection_matrix, width, height)
    mask_rwy = render_runway(apt.runway_records, view_matrix, projection_matrix, width, height)
    mask_pvt_rwy = np.logical_or(mask_pvt, mask_rwy)
    
    # background
    mask_bkgr = np.ones_like(mask_twy_center, dtype=np.bool)
    
    # make sure every pixel is only associated with one class
    mask_bkgr = mask_bkgr & ~mask_pvt_rwy & ~mask_other_lines & ~mask_twy_center & ~mask_hold_short 
    mask_pvt_rwy = mask_pvt_rwy & ~mask_other_lines & ~mask_twy_center & ~mask_hold_short 
    mask_other_lines = mask_other_lines & ~mask_twy_center & ~mask_hold_short 
    mask_twy_center = mask_twy_center & ~mask_hold_short
    
    # save as stacked .pt file (channel order: hold short lines, taxiway centerlines, other lines, pavement/runways, background)
    segmentation_filename = segmentation_dir / f"{file_stem}.pt"
    stacked_masks = torch.stack([torch.BoolTensor(mask_hold_short), torch.BoolTensor(mask_twy_center), torch.BoolTensor(mask_other_lines), torch.BoolTensor(mask_pvt_rwy), torch.BoolTensor(mask_bkgr)], dim=0)
    torch.save(stacked_masks, segmentation_filename)
    
    # step 2: take screenshot and copy it to the dataset directory
    screenshot_dir = Path(xplane_directory).expanduser() / Path("Output/screenshots")
    xpc.sendCMND("sim/operation/screenshot")
    
    # Wait for the screenshot to be fully written (validate with PIL)
    time.sleep(0.2)
    screenshot_files = list(screenshot_dir.glob("*.png"))
    newest_screenshot = max(screenshot_files, key=os.path.getctime)
    for _ in range(50):  # retry up to 5s
        try:
            img = Image.open(newest_screenshot)
            img.load()  # force full read to verify integrity
            img.close()
            break
        except (OSError, SyntaxError):
            time.sleep(0.1)

    # Move the newest screenshot to the image directory and rename it
    new_image_path = image_dir / f"{file_stem}.png"
    shutil.move(newest_screenshot, new_image_path)
    
    # overlay (retry up to 5 times if the screenshot isn't fully written yet)
    overlay_filename = overlay_dir / Path(f"{file_stem}.png")
    for attempt in range(5):
        try:
            overlay_mask(new_image_path, mask_hold_short, mask_twy_center, mask_other_lines, mask_pvt_rwy, mask_bkgr, overlay_filename)
            break
        except OSError:
            if attempt < 4:
                time.sleep(2)
            else:
                print(f"Warning: overlay failed for image {file_stem} after 5 attempts, skipping overlay")
    
    
    # step 5: unpause the sim
    # xpc.pauseSIM(False)
    
    
def interpolate_on_line(points, t, sequential_collection=False):
    if not (0 <= t <= 1):
        raise ValueError("Parameter t must be between 0 and 1")
    
    # Calculate the total length of the line
    points = np.array(points)
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total_length = segment_lengths.sum()
    
    # Find the segment where the interpolated point lies
    target_length = t * total_length
    accumulated_length = 0
    for i, segment_length in enumerate(segment_lengths):
        if accumulated_length + segment_length >= target_length:
            break
        accumulated_length += segment_length
    
    # Interpolate within the segment
    segment_start = points[i]
    segment_end = points[i + 1]
    segment_t = (target_length - accumulated_length) / segment_length
    interpolated_point = segment_start + segment_t * (segment_end - segment_start)
    
    # Calculate the heading
    # If sequential_collection is true, always point in the direction of the line
    if np.random.randint(2) or sequential_collection:    # randomly sample the direction
        direction_vector = segment_end - segment_start
    else:
        direction_vector = segment_start - segment_end
    
    direction_vector = direction_vector / np.linalg.norm(direction_vector)  # normalize direction vector
    
    right_vector = np.cross(direction_vector, np.array([0,1,0]))    # this is helpful for the cross track error
        
    heading = np.degrees(np.arctan2(direction_vector[0], -direction_vector[2]))
    
    heading = heading % 360
    
    return interpolated_point, heading, direction_vector, right_vector

def generate_dataset_with_canonical(apt, dataset_path, cte_range=[-3,3], he_range=[-45,45], n=10, num_per_canonical = 4, xplane_directory=None):
    # set up XPlaneConnectX and define the datarefs of interest
    xpc = XPlaneConnectX()
    xpc.subscribeDREFs(ALL_DREFS)

    suitable_lines, suitable_lines_length = get_suitable_lines_and_length(apt)

    # sample loop
    meta_data = []
    meta_data_idx = 0
    for i in tqdm(range(n)):

        segment_idx = np.random.choice(np.arange(len(suitable_lines)), p=suitable_lines_length/suitable_lines_length.sum())
        t = np.random.rand()
        
        position, heading, direction, right = interpolate_on_line(suitable_lines[segment_idx.item()],t)
        cte = np.random.uniform(*cte_range)
        he = np.random.uniform(*he_range)

        # Get x, y, z for metadata and sending to X-plane
        x = position[0] + cte * right[0]
        y = position[1] + cte * right[1]
        z = position[2] + cte * right[2]
        phi = 0.0
        theta = 0.0
        psi = (heading + he) % 360
                
        xpc.pauseSIM(True)
        ts_before = xpc.current_dref_values["sim/flightmodel/position/y_agl"]["timestamp"]
        xpc.sendDREF("sim/flightmodel/position/local_x", x)
        xpc.sendDREF("sim/flightmodel/position/local_y", y)
        xpc.sendDREF("sim/flightmodel/position/local_z", z)
        xpc.sendDREF("sim/flightmodel/position/phi", phi)
        xpc.sendDREF("sim/flightmodel/position/theta", theta)
        xpc.sendDREF("sim/flightmodel/position/psi", psi)

        y_agl = wait_for_dref_update(xpc, "sim/flightmodel/position/y_agl", ts_before)
        xpc.sendDREF("sim/flightmodel/position/local_y", y-y_agl) #adjust for local agl

        # get lat and lon
        latitude = xpc.current_dref_values["sim/flightmodel/position/latitude"]["value"]
        longitude = xpc.current_dref_values["sim/flightmodel/position/longitude"]["value"]
        elevation = xpc.current_dref_values["sim/flightmodel/position/elevation"]["value"]
        x= xpc.current_dref_values["sim/flightmodel/position/local_x"]["value"]
        y = xpc.current_dref_values["sim/flightmodel/position/local_y"]["value"]
        z = xpc.current_dref_values["sim/flightmodel/position/local_z"]["value"]
        phi = xpc.current_dref_values["sim/flightmodel/position/phi"]["value"]
        theta = xpc.current_dref_values["sim/flightmodel/position/theta"]["value"]
        psi = xpc.current_dref_values["sim/flightmodel/position/psi"]["value"]

        xpc_info = xpcInfo(x, y, z, latitude, longitude, elevation, phi, theta, psi, he, cte)
        
        meta_data_idx = i * (num_per_canonical + 1)
        capture_image_with_random_settings(apt, xpc, xpc_info, dataset_path, meta_data_idx, meta_data, canonical=True, scene_settle_time=SCENE_SETTLE_FIRST)
        for j in range(num_per_canonical):
            capture_image_with_random_settings(apt, xpc, xpc_info, dataset_path, meta_data_idx + j + 1, meta_data, canonical=False, scene_settle_time=SCENE_SETTLE_SUBSEQUENT)


def capture_image_with_random_settings(apt, xpc, xpc_info, dataset_path, meta_data_idx, meta_data, canonical=False, scene_settle_time=SCENE_SETTLE_FIRST):
        
        # Choose settings for the weather, time of day, day of year, and runway condition
        # The canonical ("standard") image has clear sky, 12pm local time, June 21st day, and dry runway
        weather_setting = 0 if canonical else np.random.randint(1,9)    # Clear(0), VFR Few(1), VFR Scattered(2), VFR Broken(3), VFR Marginal(4), IFR Non-precision(5), IFR Precision(6), Convective(7), Large-cell Storms(8)
        # 70% chance of daytime (9am-3pm) if not canonical, 30% chance of any time
        if canonical:
            local_time_s = 12*3600
        elif np.random.rand() < 0.7:
            local_time_s = np.random.uniform(9*3600, 15*3600)
        else:
            local_time_s = np.random.uniform(0, 24*3600)
        local_date_days = 173 if canonical else np.random.randint(0,366)
        runway_condition = 0 if canonical else np.random.randint(1,16) # Dry = 0, wet(1-3), puddly(4-6), snowy(7-9), icy(10-12), snowy/icy(13-15)

        # Send conditions to x-plane
        ts_before = xpc.current_dref_values["sim/time/zulu_time_sec"]["timestamp"]
        xpc.sendDREF("sim/weather/region/weather_preset",weather_setting)
        current_zulu = xpc.current_dref_values["sim/time/zulu_time_sec"]["value"]
        current_local = xpc.current_dref_values["sim/time/local_time_sec"]["value"]

        # Calculate zulu time and send
        tz_delta = current_local - current_zulu
        new_utc = (local_time_s - tz_delta) % 86400 # make sure it's within bounds for a day
        xpc.sendDREF("sim/time/zulu_time_sec", new_utc)
        xpc.sendDREF("sim/time/local_date_days", local_date_days)
        xpc.sendDREF("sim/weather/region/runway_friction", runway_condition)

        # force weather regen (mostly for clouds)
        xpc.sendCMND("sim/operation/regen_weather")

        # wait for X-Plane to process the commands, then buffer for weather rendering
        wait_for_dref_update(xpc, "sim/time/zulu_time_sec", ts_before)
        time.sleep(WEATHER_SETTLE_BUFFER)
        screenshot_and_segmentation(apt, xpc, dataset_path, meta_data_idx, xplane_directory=xplane_directory, scene_settle_time=scene_settle_time)

        # save metadata
        meta = {"id":str(meta_data_idx).zfill(ZFILL),
                "x":xpc_info.x,
                "y":xpc_info.y,
                "z":xpc_info.z,
                "latitude":xpc_info.latitude,
                "longitude":xpc_info.longitude,
                "elevation":xpc_info.elevation,
                "phi":xpc_info.phi,
                "theta":xpc_info.theta,
                "psi":xpc_info.psi,
                "cte":xpc_info.cte,
                "he":xpc_info.he,
                "weather_setting":weather_setting,
                "local_time_sec":local_time_s,
                "zulu_time_sec":new_utc,
                "local_date_days":local_date_days,
                "runway_condition":runway_condition,
                "canonical": canonical,
                }
        meta_data.append(meta)

        # save full flight data
        flight_data = {k:xpc.current_dref_values[k]["value"] for k in xpc.current_dref_values.keys()}
        metadata_filename = Path(dataset_path) / Path("metadata.csv")
        if metadata_filename.exists():
            with open(metadata_filename, mode='a', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=flight_data.keys())
                writer.writerow(flight_data)
        else:
            os.makedirs(Path(dataset_path), exist_ok=True)
            with open(metadata_filename, mode='w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=flight_data.keys())
                writer.writeheader()
                writer.writerow(flight_data)

        # save every iteration
        os.makedirs(Path(dataset_path), exist_ok=True)
        with open(Path(dataset_path) / Path("metadata_short.csv"), mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=meta_data[0].keys())  # Use keys as headers
            writer.writeheader()  # Write header row
            writer.writerows(meta_data)  # Write all rows

def generate_dataset(apt, dataset_path, cte_range=[-3, 3], he_range=[-45, 45], n=10):
    """Legacy: random static poses (superseded by ``generate_dataset_with_canonical`` in main())."""
    # set up XPlaneConnectX and define the datarefs of interest
    xpc = XPlaneConnectX()
    xpc.subscribeDREFs(ALL_DREFS)

    suitable_lines, suitable_lines_length = get_suitable_lines_and_length(apt)

    # sample loop
    meta_data = []
    for i in tqdm(range(n)):        
        segment_idx = np.random.choice(np.arange(len(suitable_lines)), p=suitable_lines_length/suitable_lines_length.sum())
        t = np.random.rand()
        
        position, heading, direction, right = interpolate_on_line(suitable_lines[segment_idx.item()],t)
        
        cte = np.random.uniform(*cte_range)
        he = np.random.uniform(*he_range)
        weather_setting = np.random.randint(0,9)    # Clear(0), VFR Few(1), VFR Scattered(2), VFR Broken(3), VFR Marginal(4), IFR Non-precision(5), IFR Precision(6), Convective(7), Large-cell Storms(8)
        local_time_s = np.random.uniform(9*3600, 15*3600)
        local_date_days = np.random.randint(0,366)
        runway_condition = np.random.randint(0,16) # Dry = 0, wet(1-3), puddly(4-6), snowy(7-9), icy(10-12), snowy/icy(13-15)
        
        
        
        x = position[0] + cte * right[0]
        y = position[1] + cte * right[1]
        z = position[2] + cte * right[2]
        phi = 0.0
        theta = 0.0
        psi = (heading + he) % 360
                
        xpc.pauseSIM(True)
        xpc.sendDREF("sim/flightmodel/position/local_x", x)
        xpc.sendDREF("sim/flightmodel/position/local_y", y)
        xpc.sendDREF("sim/flightmodel/position/local_z", z)
        xpc.sendDREF("sim/flightmodel/position/phi", phi)
        xpc.sendDREF("sim/flightmodel/position/theta", theta)
        xpc.sendDREF("sim/flightmodel/position/psi", psi)
        
        time.sleep(0.5)
        y_agl = xpc.current_dref_values["sim/flightmodel/position/y_agl"]["value"]
        xpc.sendDREF("sim/flightmodel/position/local_y", y-y_agl) #adjust for local agl
        xpc.sendDREF("sim/weather/region/weather_preset",weather_setting)
        # time of day
        current_zulu = xpc.current_dref_values["sim/time/zulu_time_sec"]["value"]
        current_local = xpc.current_dref_values["sim/time/local_time_sec"]["value"]
        tz_delta = current_local - current_zulu
        new_utc = (local_time_s - tz_delta) % 86400 # make sure it's within bounds for a day
        xpc.sendDREF("sim/time/zulu_time_sec", new_utc)
        
        # date
        xpc.sendDREF("sim/time/local_date_days", local_date_days)
        
        # runway conditions
        xpc.sendDREF("sim/weather/region/runway_friction", runway_condition)
        
        # force weather regen (mostly for clouds)
        xpc.sendCMND("sim/operation/regen_weather")
        
        # get lat and lon
        latitude = xpc.current_dref_values["sim/flightmodel/position/latitude"]["value"]
        longitude = xpc.current_dref_values["sim/flightmodel/position/longitude"]["value"]
        elevation = xpc.current_dref_values["sim/flightmodel/position/elevation"]["value"]
        x= xpc.current_dref_values["sim/flightmodel/position/local_x"]["value"]
        y = xpc.current_dref_values["sim/flightmodel/position/local_y"]["value"]
        z = xpc.current_dref_values["sim/flightmodel/position/local_z"]["value"]
        phi = xpc.current_dref_values["sim/flightmodel/position/phi"]["value"]
        theta = xpc.current_dref_values["sim/flightmodel/position/theta"]["value"]
        psi = xpc.current_dref_values["sim/flightmodel/position/psi"]["value"]
        
        # take screenshot and segmentation
        time.sleep(1)   # time to wait for weather to be generated
        screenshot_and_segmentation(apt, xpc, dataset_path, i)

        # save metadata
        meta = {"id":str(i).zfill(ZFILL),
                "x":x,
                "y":y,
                "z":z,
                "latitude":latitude,
                "longitude":longitude,
                "elevation":elevation,
                "phi":phi,
                "theta":theta,
                "psi":psi,
                "cte":cte,
                "he":he,
                "weather_setting":weather_setting,
                "local_time_sec":local_time_s,
                "zulu_time_sec":new_utc,
                "local_date_days":local_date_days,
                "runway_condition":runway_condition,
                }
        meta_data.append(meta)
        
        # save every iteration
        os.makedirs(Path(dataset_path), exist_ok=True)
        with open(Path(dataset_path) / Path("metadata_short.csv"), mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=meta_data[0].keys())  # Use keys as headers
            writer.writeheader()  # Write header row
            writer.writerows(meta_data)  # Write all rows

# Generates a dataset with sequences of images along taxiway centerlines.
# Parameters:
# - apt: Airport object containing airport data.
# - dataset_path: Path to save the dataset.
# - n: Number of sequences to generate.
# - step_size: Step size for interpolation along the line (e.g., 0.1 for 10 images per sequence).
def generate_dataset_sequence(apt, dataset_path, n=10, step_size=0.1):
    """Legacy: interpolate poses along centerlines (see README sequential generation)."""
    # set up XPlaneConnectX and define the datarefs of interest
    xpc = XPlaneConnectX()
    xpc.subscribeDREFs(ALL_DREFS)

    suitable_lines, suitable_lines_length = get_suitable_lines_and_length(apt)

    # Loops over the number of sequences to create
    for i in tqdm(range(n)):

        # Create a new directory for each sequence
        seq_dataset_path = Path(dataset_path) / Path(f"sequence_{i}")

        # sample loop
        meta_data = []

        # Sample a random line segment, with probabilities proportional to the length of the lines
        segment_idx = np.random.choice(np.arange(len(suitable_lines)), p=suitable_lines_length/suitable_lines_length.sum())
        
        # Set the runway conditions
        weather_setting = np.random.randint(0,9)    # Clear(0), VFR Few(1), VFR Scattered(2), VFR Broken(3), VFR Marginal(4), IFR Non-precision(5), IFR Precision(6), Convective(7), Large-cell Storms(8)
        local_time_s = np.random.uniform(9*3600, 15*3600)
        local_date_days = np.random.randint(0,366)
        runway_condition = np.random.randint(0,16) # Dry = 0, wet(1-3), puddly(4-6), snowy(7-9), icy(10-12), snowy/icy(13-15)

        xpc.pauseSIM(True)

        # Wait for time datarefs to be available
        time.sleep(0.5)
        while (xpc.current_dref_values["sim/time/zulu_time_sec"]["value"] is None or
               xpc.current_dref_values["sim/time/local_time_sec"]["value"] is None):
            print("Waiting for time datarefs to be available...")
            time.sleep(0.1)
        
        xpc.sendDREF("sim/weather/region/weather_preset", weather_setting)
        xpc.sendDREF("sim/time/local_date_days", local_date_days)
        xpc.sendDREF("sim/weather/region/runway_friction", runway_condition)

        # Set time of day
        current_zulu = xpc.current_dref_values["sim/time/zulu_time_sec"]["value"]
        current_local = xpc.current_dref_values["sim/time/local_time_sec"]["value"]
        tz_delta = current_local - current_zulu
        new_utc = (local_time_s - tz_delta) % 86400
        xpc.sendDREF("sim/time/zulu_time_sec", new_utc)

        # Force weather regen once at the start of the sequence
        xpc.sendCMND("sim/operation/regen_weather")
        time.sleep(2)  # Give weather time to generate
        
        # Loop over t values from 0 to 1 with the specified step size to generate sequential positions
        # For each t, interpolate the position and heading along the selected taxiway centerline
        # Set the aircraft's position, orientation, and environmental conditions in X-Plane
        # Capture a screenshot, generate segmentation masks, and save metadata for the current frame
        for i_seq, t in enumerate(tqdm(np.arange(0.0, 1.0, step_size), desc=f"Sequence {i+1}/{n}")):
            
            position, heading, direction, right = interpolate_on_line(suitable_lines[segment_idx.item()], t, sequential_collection=True)
        
            x = position[0]
            y = position[1]
            z = position[2]
            phi = 0.0
            theta = 0.0
            psi = (heading) % 360
                    
            xpc.pauseSIM(True)
            xpc.sendDREF("sim/flightmodel/position/local_x", x)
            xpc.sendDREF("sim/flightmodel/position/local_y", y)
            xpc.sendDREF("sim/flightmodel/position/local_z", z)
            xpc.sendDREF("sim/flightmodel/position/phi", phi)
            xpc.sendDREF("sim/flightmodel/position/theta", theta)
            xpc.sendDREF("sim/flightmodel/position/psi", psi)
            
            time.sleep(0.5)
            y_agl = xpc.current_dref_values["sim/flightmodel/position/y_agl"]["value"]
            xpc.sendDREF("sim/flightmodel/position/local_y", y-y_agl) #adjust for local agl
            
            # get lat and lon
            latitude = xpc.current_dref_values["sim/flightmodel/position/latitude"]["value"]
            longitude = xpc.current_dref_values["sim/flightmodel/position/longitude"]["value"]
            elevation = xpc.current_dref_values["sim/flightmodel/position/elevation"]["value"]
            x= xpc.current_dref_values["sim/flightmodel/position/local_x"]["value"]
            y = xpc.current_dref_values["sim/flightmodel/position/local_y"]["value"]
            z = xpc.current_dref_values["sim/flightmodel/position/local_z"]["value"]
            phi = xpc.current_dref_values["sim/flightmodel/position/phi"]["value"]
            theta = xpc.current_dref_values["sim/flightmodel/position/theta"]["value"]
            psi = xpc.current_dref_values["sim/flightmodel/position/psi"]["value"]
            
            # take screenshot and segmentation
            time.sleep(1)   # time to wait for weather to be generated

            # Make counter more interpretable across sequences
            screenshot_and_segmentation(apt, xpc, seq_dataset_path, i_seq)

            # save metadata
            meta = {"id":str(i_seq).zfill(ZFILL),
                    "x":x,
                    "y":y,
                    "z":z,
                    "latitude":latitude,
                    "longitude":longitude,
                    "elevation":elevation,
                    "phi":phi,
                    "theta":theta,
                    "psi":psi,
                    "cte":0.0,
                    "he":0.0,
                    "weather_setting":weather_setting,
                    "local_time_sec":local_time_s,
                    "zulu_time_sec":new_utc,
                    "local_date_days":local_date_days,
                    "runway_condition":runway_condition,
                    }
            meta_data.append(meta)

            # step 3: flight_data
            flight_data = {k:xpc.current_dref_values[k]["value"] for k in xpc.current_dref_values.keys()}
            metadata_filename = Path(seq_dataset_path) / Path("metadata.csv")
           
            if metadata_filename.exists():
                with open(metadata_filename, mode='a', newline='') as csvfile:
                    fieldnames = flight_data.keys()
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writerow(flight_data)
            
            else:
                with open(metadata_filename, mode='w', newline='') as csvfile:
                    fieldnames = flight_data.keys()
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    # write header 
                    writer.writeheader()
                    writer.writerow(flight_data)
        
        # save every iteration
        os.makedirs(Path(seq_dataset_path), exist_ok=True)
        with open(Path(seq_dataset_path) / Path("metadata_short.csv"), mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=meta_data[0].keys())  # Use keys as headers
            writer.writeheader()  # Write header row
            writer.writerows(meta_data)  # Write all rows

        # Plot the trajectory on the airport map
        plot_trajectory_on_airport_map(apt, meta_data, seq_dataset_path, show_plot=False)

# Generates a dataset with 100 random images along taxiway centerlines.
# Parameters:
# - apt: Airport object containing airport data.
# - dataset_path: Path to save the dataset.
# - n: Number of sequences to generate.
# - step_size: Step size for interpolation along the line (e.g., 0.1 for 10 images per sequence).
def generate_uniform_points_for_svd(apt, dataset_path, n=1, step_size=0.1):
    """Legacy: uniform centerline sampling for SVD experiments."""
    # set up XPlaneConnectX and define the datarefs of interest
    xpc = XPlaneConnectX()
    xpc.subscribeDREFs(ALL_DREFS)

    suitable_lines, suitable_lines_length = get_suitable_lines_and_length(apt, line_length_threshold=10)

    # Loops over the number of sequences to create
    for i in tqdm(range(n)):

        # Create a new directory for each sequence
        seq_dataset_path = Path(dataset_path) / Path(f"sequence_{i}")

        # sample loop
        meta_data = []
        
        # Set the runway conditions
        weather_setting = 0    # Clear(0), VFR Few(1), VFR Scattered(2), VFR Broken(3), VFR Marginal(4), IFR Non-precision(5), IFR Precision(6), Convective(7), Large-cell Storms(8)
        local_time_s = 12*3600
        local_date_days = 120
        runway_condition = 0 # Dry = 0, wet(1-3), puddly(4-6), snowy(7-9), icy(10-12), snowy/icy(13-15)

        xpc.pauseSIM(True)

        # Wait for time datarefs to be available
        time.sleep(0.5)
        while (xpc.current_dref_values["sim/time/zulu_time_sec"]["value"] is None or
               xpc.current_dref_values["sim/time/local_time_sec"]["value"] is None):
            print("Waiting for time datarefs to be available...")
            time.sleep(0.1)
        
        xpc.sendDREF("sim/weather/region/weather_preset", weather_setting)
        xpc.sendDREF("sim/time/local_date_days", local_date_days)
        xpc.sendDREF("sim/weather/region/runway_friction", runway_condition)

        # Set time of day
        current_zulu = xpc.current_dref_values["sim/time/zulu_time_sec"]["value"]
        current_local = xpc.current_dref_values["sim/time/local_time_sec"]["value"]
        tz_delta = current_local - current_zulu
        new_utc = (local_time_s - tz_delta) % 86400
        xpc.sendDREF("sim/time/zulu_time_sec", new_utc)

        # Force weather regen once at the start of the sequence
        xpc.sendCMND("sim/operation/regen_weather")
        time.sleep(2)  # Give weather time to generate
        
        # Loop over t values from 0 to 1 with the specified step size to generate sequential positions
        # For each t, interpolate the position and heading along the selected taxiway centerline
        # Set the aircraft's position, orientation, and environmental conditions in X-Plane
        # Capture a screenshot, generate segmentation masks, and save metadata for the current frame
        for i_seq, t in enumerate(tqdm(range(0, 100), desc=f"Sequence {i+1}/{n}")):
            
            # Set to start
            t = np.random.uniform(0,1)

            # Sample a random line segment, with probabilities proportional to the length of the lines
            segment_idx = np.random.choice(np.arange(len(suitable_lines)), p=suitable_lines_length/suitable_lines_length.sum())
            
            position, heading, direction, right = interpolate_on_line(suitable_lines[segment_idx.item()], t, sequential_collection=True)
        
            x = position[0]
            y = position[1]
            z = position[2]
            phi = 0.0
            theta = 0.0
            psi = (heading) % 360
                    
            xpc.pauseSIM(True)
            xpc.sendDREF("sim/flightmodel/position/local_x", x)
            xpc.sendDREF("sim/flightmodel/position/local_y", y)
            xpc.sendDREF("sim/flightmodel/position/local_z", z)
            xpc.sendDREF("sim/flightmodel/position/phi", phi)
            xpc.sendDREF("sim/flightmodel/position/theta", theta)
            xpc.sendDREF("sim/flightmodel/position/psi", psi)
            
            time.sleep(0.5)
            y_agl = xpc.current_dref_values["sim/flightmodel/position/y_agl"]["value"]
            xpc.sendDREF("sim/flightmodel/position/local_y", y-y_agl) #adjust for local agl
            
            # get lat and lon
            latitude = xpc.current_dref_values["sim/flightmodel/position/latitude"]["value"]
            longitude = xpc.current_dref_values["sim/flightmodel/position/longitude"]["value"]
            elevation = xpc.current_dref_values["sim/flightmodel/position/elevation"]["value"]
            x= xpc.current_dref_values["sim/flightmodel/position/local_x"]["value"]
            y = xpc.current_dref_values["sim/flightmodel/position/local_y"]["value"]
            z = xpc.current_dref_values["sim/flightmodel/position/local_z"]["value"]
            phi = xpc.current_dref_values["sim/flightmodel/position/phi"]["value"]
            theta = xpc.current_dref_values["sim/flightmodel/position/theta"]["value"]
            psi = xpc.current_dref_values["sim/flightmodel/position/psi"]["value"]
            
            # take screenshot and segmentation
            time.sleep(1)   # time to wait for weather to be generated

            # Make counter more interpretable across sequences
            screenshot_and_segmentation(apt, xpc, seq_dataset_path, i_seq)

            # save metadata
            meta = {"id":str(i_seq).zfill(ZFILL),
                    "x":x,
                    "y":y,
                    "z":z,
                    "latitude":latitude,
                    "longitude":longitude,
                    "elevation":elevation,
                    "phi":phi,
                    "theta":theta,
                    "psi":psi,
                    "cte":0.0,
                    "he":0.0,
                    "weather_setting":weather_setting,
                    "local_time_sec":local_time_s,
                    "zulu_time_sec":new_utc,
                    "local_date_days":local_date_days,
                    "runway_condition":runway_condition,
                    }
            meta_data.append(meta)

            # step 3: flight_data
            flight_data = {k:xpc.current_dref_values[k]["value"] for k in xpc.current_dref_values.keys()}
            metadata_filename = Path(seq_dataset_path) / Path("metadata.csv")
           
            if metadata_filename.exists():
                with open(metadata_filename, mode='a', newline='') as csvfile:
                    fieldnames = flight_data.keys()
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writerow(flight_data)
            
            else:
                with open(metadata_filename, mode='w', newline='') as csvfile:
                    fieldnames = flight_data.keys()
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    # write header 
                    writer.writeheader()
                    writer.writerow(flight_data)
        
        # save every iteration
        os.makedirs(Path(seq_dataset_path), exist_ok=True)
        with open(Path(seq_dataset_path) / Path("metadata_short.csv"), mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=meta_data[0].keys())  # Use keys as headers
            writer.writeheader()  # Write header row
            writer.writerows(meta_data)  # Write all rows

        # Plot the trajectory on the airport map
        plot_trajectory_on_airport_map(apt, meta_data, seq_dataset_path, show_plot=False)

def plot_trajectory_on_airport_map(apt, meta_data, plot_filepath, meta_data_filepath=None, show_plot=True, icao="KUNI"):

    if meta_data is None and meta_data_filepath is None:
        print("No metadata provided for trajectory plotting.")
        return
    elif meta_data is None:
        # Read in metadata_short.csv file from filepath
        # Each row corresponds to a frame in the simulation trajectory
        meta_data = []

        # Check if file exists
        if not os.path.isfile(meta_data_filepath):
            print(f"File {meta_data_filepath} does not exist.")
            return
        
        with open(meta_data_filepath, mode="r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert string values back to appropriate types
                meta = {
                    "id": row["id"],
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "elevation": float(row["elevation"]),
                    "phi": float(row["phi"]),
                    "theta": float(row["theta"]),
                    "psi": float(row["psi"]),
                    "cte": float(row["cte"]),
                    "he": float(row["he"]),
                    "weather_setting": int(row["weather_setting"]),
                    "local_time_sec": float(row["local_time_sec"]),
                    "zulu_time_sec": float(row["zulu_time_sec"]),
                    "local_date_days": int(row["local_date_days"]),
                    "runway_condition": int(row["runway_condition"]),
                }
                meta_data.append(meta)

    # Plot airport data
    _, axs = plt.subplots(1, 1, figsize=(20, 10), constrained_layout=True)
    axs.invert_yaxis()  # in opengl, the positive z axis is southwards
    plot_pavement(apt.pavement_records, axs)
    plot_runways(apt.runway_records,axs)
    plot_lines(apt.line_records,axs)
    axs.autoscale_view()
    axs.set_aspect('equal')
    axs.set_xlabel(r"$X [m]$")
    axs.set_ylabel(r"$Z [m]$")

    # Plot the trajectory on the airport
    for i, meta in enumerate(meta_data):
        if i == 0:
            axs.plot(meta["x"], meta["z"], 'go', markersize=4, label='Trajectory start')  # Start point in green
        else:
            axs.plot(meta["x"], meta["z"], 'ro', markersize=4, label='Trajectory point' if i == 1 else '')  # Other points in red

    axs.legend()

    # Save and show plot
    axs.set_title(icao + " Airport with Trajectory Overlay")
    plot_filename = Path(plot_filepath, f"{icao}_trajectory_diagram.png")
    os.makedirs(plot_filepath, exist_ok=True)
    plt.savefig(plot_filename,dpi=600)
    print(f"Saved trajectory plot to {plot_filename}")

    if show_plot:
        plt.show()

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate the static taxi dataset via X-Plane.")
    parser.add_argument("--config", default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--icao", help="Airport code (default: config icao).")
    parser.add_argument("--n-positions", type=int, default=10000)
    parser.add_argument("--per-canonical", type=int, default=4)
    parser.add_argument("--output-dir",
                        help="Output dir (default: timestamped run dir under paths.dataset_generation_root).")
    parser.add_argument("--seed", type=int, help="Optional reproducibility seed.")
    parser.add_argument("--airport-pkl", help="Airport pickle (default: paths.airport_pkl).")
    parser.add_argument("--xplane-dir",
                        help="X-Plane install dir with Output/screenshots (default: xplane.install_dir).")
    args = parser.parse_args()

    config = load_config(args.config)
    icao = args.icao or config.get("icao", DEFAULT_ICAO)
    airport_pkl = args.airport_pkl or config["paths"]["airport_pkl"]
    xplane_directory = args.xplane_dir or config.get("xplane", {}).get("install_dir") or None

    with open(airport_pkl, "rb") as handle:
        apt = pickle.load(handle)

    if args.output_dir:
        filepath = Path(args.output_dir)
        filepath.mkdir(parents=True, exist_ok=True)
    else:
        filepath = make_run_output_dir(
            config["paths"]["dataset_generation_root"], "xplane_canonical_datasets"
        )
    if args.seed is not None:
        seed_rngs(args.seed)
        print(f"seed={args.seed}")

    manifest_path = write_run_manifest(
        filepath,
        mode="canonical_with_variations",
        icao=icao,
        data_gen_seed=args.seed,
        n_positions=args.n_positions,
        num_per_canonical=args.per_canonical,
        output_dir=str(filepath),
    )
    print(f"Run manifest: {manifest_path}")

    generate_dataset_with_canonical(
        apt, str(filepath), n=args.n_positions, num_per_canonical=args.per_canonical,
        xplane_directory=xplane_directory,
    )

if __name__ == "__main__":
    main()