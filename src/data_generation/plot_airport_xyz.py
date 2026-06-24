from .helpers import *
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import os
import requests
import zipfile
import shutil
import pickle

def plot_pavement(pavement_records,axs):
    
    for pavement_record in pavement_records:
        # ext_coords = [(n.e, n.n) for n in pavement_record.nodes] + [(0,0)]
        ext_coords = [(px, pz) for px,_,pz in zip(*pavement_record.convert2lines(pavement_record.nodes))] + [(0,0)]
        ext_coords_path_desc = [Path.MOVETO] + [Path.LINETO] * (len(ext_coords)-2)  + [Path.CLOSEPOLY]
        # int_hole_coords = [[(n.e, n.n) for n in h]+[(0,0)] for h in pavement_record.hole_nodes]
        int_hole_coords = [[(px, pz) for px,_,pz in zip(*pavement_record.convert2lines(h))]+[(0,0)] for h in pavement_record.hole_nodes]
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
        ext_coords = [(px, pz) for px, _, pz in zip(*runway_record.convert2lines(runway_record.nodes))]
        ext_coords_path_desc = [Path.MOVETO] + [Path.LINETO] * (len(ext_coords)-2)  + [Path.CLOSEPOLY]
        
        patch = PathPatch(Path(ext_coords, ext_coords_path_desc), facecolor=(0.5,0.5,0.5), edgecolor="none", alpha=1)
        axs.add_patch(patch)
    
def plot_lines(line_records,axs):
    for line_record in line_records:
        # print(line_record.line_type) # 1 54 56 needs to be realized
        if line_record.line_type in LINE_TYPE_CODES.keys():
            x_coords, _, z_coords = line_record.convert2lines(line_record.nodes)
            axs.plot(x_coords,z_coords,color=LINE_TYPE_COLORS[line_record.line_type],linestyle=LINE_TYPE_LINSTYLE[line_record.line_type]) 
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

def main():
    icao = "KUNI"
    # airport_downloader(icao)
    # apt = Airport(icao)
    with open(f"./processed_data/{icao}.pkl","rb") as f:
        apt = pickle.load(f)

    fig,axs = plt.subplots(1,1,figsize=(20,10),constrained_layout=True)
    axs.invert_yaxis()  # in opengl, the positive z axis is southwards
    plot_pavement(apt.pavement_records, axs)
    plot_runways(apt.runway_records,axs)
    plot_lines(apt.line_records,axs)
    axs.autoscale_view()
    # fig.tight_layout()
    axs.set_aspect('equal') 
    axs.set_xlabel(r"$X [m]$")
    axs.set_ylabel(r"$Z [m]$")
    plt.savefig(icao+".png",dpi=600)
    axs.set_title(icao)
    plt.show()

if __name__ == "__main__":
    main()