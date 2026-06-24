from .helpers import *
import argparse
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import os
import requests
import zipfile
import shutil
from pymap3d import enu2geodetic, geodetic2enu
from scipy.spatial.transform import Rotation as R
from pyrr import Matrix44
import pickle

from pipeline_config import DEFAULT_ICAO, load_config

def plot_pavement(pavement_records,axs):
    
    for pavement_record in pavement_records:
        # ext_coords = [(n.e, n.n) for n in pavement_record.nodes] + [(0,0)]
        ext_coords = [(pe, pn) for pe,pn,_ in zip(*pavement_record.convert2lines(pavement_record.nodes))]
        ext_coords_path_desc = [Path.MOVETO] + [Path.LINETO] * (len(ext_coords)-2)  + [Path.CLOSEPOLY]
        # int_hole_coords = [[(n.e, n.n) for n in h]+[(0,0)] for h in pavement_record.hole_nodes]
        int_hole_coords = [[(pe, pn) for pe,pn,_ in zip(*pavement_record.convert2lines(h))]+[(0,0)] for h in pavement_record.hole_nodes]
        int_hole_path_desc = [[Path.MOVETO] + [Path.LINETO] * (len(inh)-2)  + [Path.CLOSEPOLY] for inh in int_hole_coords]
        complete_coords = ext_coords
        complete_path_desc = ext_coords_path_desc
        for hc,hpd in zip(int_hole_coords, int_hole_path_desc):
            complete_coords += hc
            complete_path_desc += hpd
        
        patch = PathPatch(Path(complete_coords, complete_path_desc), facecolor=(0.7,0.7,0.7), edgecolor="none", alpha=1)
        axs.add_patch(patch)

def plot_runways(runway_records,axs):
    for runway_record in runway_records:
        ext_coords = [(pe, pn) for pe,pn,_ in zip(*runway_record.convert2lines(runway_record.nodes))]
        ext_coords_path_desc = [Path.MOVETO] + [Path.LINETO] * (len(ext_coords)-2)  + [Path.CLOSEPOLY]
        
        patch = PathPatch(Path(ext_coords, ext_coords_path_desc), facecolor=(0.5,0.5,0.5), edgecolor="none", alpha=1)
        axs.add_patch(patch)
    
def plot_lines(line_records,axs):
    for line_record in line_records:
        # print(line_record.line_type) # 1 54 56 needs to be realized
        if line_record.line_type in LINE_TYPE_CODES.keys():
            e_coords, n_coords, _ = line_record.convert2lines(line_record.nodes)
            axs.plot(e_coords,n_coords,color=LINE_TYPE_COLORS[line_record.line_type],linestyle=LINE_TYPE_LINSTYLE[line_record.line_type]) 
        else:
            # raise ValueError("Line Type ", line_record.line_type)
            print(f"Cannot plot line type {line_record.line_type}")
        
def airport_downloader(icao,data_directory="./data/",temp_directory="./temp/"):
    dat_exists = os.path.exists(data_directory+icao+".dat")
    url = "https://gateway.x-plane.com/apiv1/airport/"+icao
    if not dat_exists:
        all_data = dict(requests.get(url).json())
        found = False
        i = -1
        while not found:
            if all_data["airport"]["scenery"][i]["Status"] == "Approved":
                scenery_id = all_data["airport"]["scenery"][i]["sceneryId"]
                found = True
            else:
                i -= 1
                
        # create temp directory
        os.makedirs(temp_directory, exist_ok=True)
        
        # download file
        url = f"https://gateway.x-plane.com/airports/{icao}/scenery/{scenery_id}/download"
        destination_path = temp_directory + icao + ".zip"

        # Download the file
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(destination_path, "wb") as file:
                for chunk in response.iter_content(chunk_size=8192):
                    file.write(chunk)
        
        # unpack the zipfile
        with zipfile.ZipFile(destination_path, "r") as zip_ref:
            zip_ref.extractall(temp_directory)
        
        # copy the apt.dat file
        shutil.copy(temp_directory+icao+"_Scenery_Pack/Earth nav data/apt.dat",data_directory+icao+".dat")
        
        # delete the temp folder
        shutil.rmtree(temp_directory)
        
        print(f" Successfully downloaded {icao}.dat")
    
    else:
        print(f"{icao}.dat already exists." )

def convert_camera_position(e_aft,n_aft,u_aft,yaw_airplane_deg, pitch_airplane_deg, roll_airplane_deg,x_cam, y_cam, z_cam):

    def rotation_matrix_body_to_ned(roll, pitch, yaw):
        """Compute the transformation matrix from body frame to NED frame.
        
        Args:
            roll (float): Roll angle (φ) in radians
            pitch (float): Pitch angle (θ) in radians
            yaw (float): Yaw angle (ψ) in radians
        
        Returns:
            np.ndarray: 3x3 rotation matrix
        """
        s_phi = np.sin(roll)
        c_phi = np.cos(roll)
        s_theta = np.sin(pitch)
        c_theta = np.cos(pitch)
        s_psi = np.sin(yaw)
        c_psi = np.cos(yaw)
        
        # R = np.array([
        #     [c_theta * c_psi,  c_theta * s_psi, -s_theta],
        #     [s_phi * s_theta * c_psi - c_phi * s_psi, s_phi * s_theta * s_psi + c_phi * c_psi, s_phi * c_theta],
        #     [c_phi * s_theta * c_psi + s_phi * s_psi, c_phi * s_theta * s_psi - s_phi * c_psi, c_phi * c_theta]
        # ])
        
        R = np.array([[c_psi * c_theta, s_psi * c_theta, -s_theta],
                      [-s_psi * c_phi + c_psi*s_theta*s_phi, c_psi*c_phi + s_psi*s_theta*s_phi, c_theta*s_phi],
                      [s_psi*s_phi + c_psi*s_theta*c_phi, -c_psi*s_phi + s_psi*s_theta*c_phi, c_theta*c_phi]])
        
        return np.linalg.inv(R)

    # Given data
    p_airplane_ENU = np.array([e_aft,n_aft,u_aft,])  # Airplane's position in ENU
    yaw_airplane, pitch_airplane, roll_airplane = np.radians([yaw_airplane_deg, pitch_airplane_deg, roll_airplane_deg])

    # Rotation matrices
    R_swap = np.array([[0,1,0],[1,0,0],[0,0,-1]])   # this converts NED in ENU
    R_airplane_NED = rotation_matrix_body_to_ned(roll_airplane, pitch_airplane, yaw_airplane)
    # R_camera_airplane = rotation_matrix(yaw_camera, pitch_camera, roll_camera)

    # Camera position relative to airplane in airplane frame
    p_camera_airplane = np.array([x_cam, y_cam, z_cam])  # Given in right/up/backward frame
    theta_cam = np.radians(20)
    # defines a righ-randed system
    f_camera_airplane = np.array([-np.cos(theta_cam), 0, -np.sin(theta_cam)])   # looks into the viewer's eye
    r_camera_airplane = np.array([0,1,0])                                       # along right wing of aircraft
    u_camera_airplane = np.array([np.sin(theta_cam), 0, -np.cos(theta_cam)])    # defines the up direction of the camera

    # Convert to ENU
    p_camera_ENU = p_airplane_ENU + R_swap @ R_airplane_NED @ p_camera_airplane
    # f_camera_ENU = R_swap @ R_airplane_NED @ np.array([np.cos(np.radians(17.5)),0,np.sin(np.radians(17.5))])
    # r_camera_ENU = np.cross(np.array([0,0,1]),f_camera_ENU) / np.linalg.norm(np.cross(np.array([0,0,1]),f_camera_ENU))
    # u_camera_ENU = np.cross(f_camera_ENU, r_camera_ENU)
    f_camera_ENU = R_swap @ R_airplane_NED @ f_camera_airplane
    r_camera_ENU = R_swap @ R_airplane_NED @ r_camera_airplane
    u_camera_ENU = R_swap @ R_airplane_NED @ u_camera_airplane
    
    # translation for view matrix
    t_x_ENU = np.dot(p_camera_ENU, r_camera_ENU)
    t_y_ENU = np.dot(p_camera_ENU, u_camera_ENU)
    t_z_ENU = np.dot(p_camera_ENU, f_camera_ENU)
    
    view_matrix = Matrix44(np.array([[r_camera_ENU[0], u_camera_ENU[0], f_camera_ENU[0], 0],
                                     [r_camera_ENU[1], u_camera_ENU[1], f_camera_ENU[1], 0],
                                     [r_camera_ENU[2], u_camera_ENU[2], f_camera_ENU[2], 0],
                                     [-t_x_ENU, -t_y_ENU, -t_z_ENU, 1]]))

    # Output camera position and orientation in ENU
    # print("Camera Position in ENU:", p_camera_ENU)
    # print("Camera target in ENU:", f_camera_ENU)
    # print("Camera Orientation in ENU (Rotation Matrix):\n", R_camera_ENU)
    return view_matrix

        
def build_airport_pickle(icao=DEFAULT_ICAO, output_path=None, download_dir=None):
    """Download the airport's X-Plane data and pickle a parsed ``Airport``."""
    output_path = output_path or os.path.join("processed_data", f"{icao}.pkl")
    download_dir = download_dir \
        or os.path.join(os.path.dirname(os.path.abspath(output_path)), "apt_dat")
    download_dir = os.path.join(download_dir, "")  # ensure trailing separator

    os.makedirs(download_dir, exist_ok=True)
    airport_downloader(icao, data_directory=download_dir,
                       temp_directory=os.path.join(download_dir, "temp", ""))
    apt = Airport(icao, data_directory=download_dir)

    out_parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_parent, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(apt, f)
    print(f"Saved {icao} airport map to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Download the airport's X-Plane data and build the parsed map pickle."
    )
    parser.add_argument("--config", default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--icao", help="Airport code (default: config icao).")
    parser.add_argument("--output", help="Output pickle path (default: paths.airport_pkl).")
    parser.add_argument("--download-dir",
                        help="Where <icao>.dat is downloaded (default: paths.repo_data_airport_map/apt_dat).")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the output pickle already exists.")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Skip the X-Plane placement confirmation.")
    args = parser.parse_args()

    config = load_config(args.config)
    icao = args.icao or config.get("icao", DEFAULT_ICAO)
    output_path = args.output or config["paths"]["airport_pkl"]
    download_dir = args.download_dir \
        or os.path.join(config["paths"]["repo_data_airport_map"], "apt_dat")

    if os.path.islink(output_path):
        print(f"Note: {output_path} is a symlink -> {os.readlink(output_path)}. "
              "Removing the link (not its target).")
        os.remove(output_path)
    elif os.path.isfile(output_path) and not args.force:
        print(f"{output_path} already exists. Re-run with --force to rebuild it.")
        return

    if not args.yes and sys.stdin.isatty():
        reply = input(f"Have you manually placed the aircraft at {icao} in X-Plane? [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            raise SystemExit(f"Aborting. Place the aircraft at {icao} in X-Plane first.")

    build_airport_pickle(icao, output_path, download_dir)


if __name__ == "__main__":
    main()

