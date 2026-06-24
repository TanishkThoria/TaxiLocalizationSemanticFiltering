import re
# import matplotlib.pyplot as plt
# from matplotlib.patches import PathPatch
# from matplotlib.path import Path
from cycler import cycler
from matplotlib import cm
from copy import copy
import numpy as np
from pymap3d import enu2geodetic, geodetic2enu
from copy import copy
from tqdm import tqdm

import bezier

from .XPlaneCoordinateConverter import XPlaneCoordinateConverter

converter = XPlaneCoordinateConverter()


def generate_color_cycler(n, colormap='viridis'):
    # Get the colormap
    cmap = cm.get_cmap(colormap, n)  # Get n colors from the colormap
    colors = [cmap(i) for i in range(n)]  # Extract colors
    return cycler(color=colors)

ALL_ROW_CODES = data_dict = {
    "1": "Land airport header",
    "16": "Seaplane base header",
    "17": "Heliport header",
    "100": "Runway",
    "101": "Water runway",
    "102": "Helipad",
    "110": "Pavement (taxiway or ramp) header",
    "120": "Linear feature (painted line or light string) header",
    "130": "Airport boundary header",
    "111": "Node",
    "112": "Node with Bezier control point",
    "113": "Node with implicit close of loop",
    "114": "Node with Bezier control point, with implicit close of loop",
    "115": "Node terminating a string (no close loop)",
    "116": "Node with Bezier control point, terminating a string (no close loop)",
    "14": "Airport viewpoint",
    "15": "Aeroplane startup location",
    "18": "Airport light beacon",
    "19": "Windsock",
    "20": "Taxiway sign (inc. runway distance-remaining signs)",
    "21": "Lighting object (VASI, PAPI, Wig-Wag, etc.)",
    "1000": "Airport traffic flow",
    "1001": "Traffic flow wind rule",
    "1002": "Traffic flow minimum ceiling rule",
    "1003": "Traffic flow minimum visibility rule",
    "1004": "Traffic flow time rule",
    "1100": "Runway-in-use arrival/departure constraints, 10kHz frequency resolution",
    "1110": "Runway-in-use arrival/departure constraints, 1kHz frequency resolution",
    "1101": "VFR traffic pattern",
    "1200": "Header indicating that taxi route network data follows",
    "1201": "Taxi route network node",
    "1202": "Taxi route network edge",
    "1204": "Taxi route edge active zone",
    "1205": "Taxi route edge control",
    "1206": "Taxi route edge (Ground vehicles only)",
    "1300": "Start up location (deprecates code 15)",
    "1301": "Start up location metadata",
    "1302": "Airport identification metadata",
    "1400": "Truck Parking Location",
    "1401": "Truck Destination Location",
    "1402": "Custom Truck Objects",
    "1050": "8.33kHz communication frequencies (11.30+)",
    "1051": "8.33kHz communication frequencies (11.30+)",
    "1052": "8.33kHz communication frequencies (11.30+)",
    "1053": "8.33kHz communication frequencies (11.30+)",
    "1054": "8.33kHz communication frequencies (11.30+)",
    "1055": "8.33kHz communication frequencies (11.30+)",
    "1056": "8.33kHz communication frequencies (11.30+)",
    "50": "Legacy 25kHz communication frequencies",
    "51": "Legacy 25kHz communication frequencies",
    "52": "Legacy 25kHz communication frequencies",
    "53": "Legacy 25kHz communication frequencies",
    "54": "Legacy 25kHz communication frequencies",
    "55": "Legacy 25kHz communication frequencies",
    "56": "Legacy 25kHz communication frequencies",
    "1500": "Active jetway",
    "1502": "Custom Jetway Objects"
}

LINE_TYPE_CODES = {
    "0": "Nothing",
    "1": "Solid yellow line",
    "2": "Broken yellow line",
    "3": "Double solid yellow lines",
    "4": "Two broken yellow lines and two solid yellow lines. Broken line on left of string.",
    "5": "Broken yellow line with parallel solid yellow line. Broken line on left of string.",
    "6": "Yellow cross-hatched line",
    "7": "Solid yellow line with broken yellow line on each side",
    "8": "Widely separated, broken yellow line",
    "9": "Widely separated, broken double yellow line",
    "10": "Wide yellow line",
    "12": "Unknown",
    "19": "Unknown",
    "42": "Unknown",
    "51": "Solid yellow line with a black border",
    "52": "Broken yellow line with a black border",
    "53": "Double solid yellow lines with a black border",
    "54": "Two broken yellow lines and two solid yellow lines. Broken line on left of string. with a black border",
    "55": "Broken yellow line with parallel solid yellow line. Broken line on left of string. with a black border",
    "56": "Yellow cross-hatched line with a black border",
    "57": "Solid yellow line with broken yellow line on each side with a black border",
    "58": "Widely separated, broken yellow line with a black border",
    "59": "Widely separated, broken double yellow line with a black border",
    "60": "Wide yellow line with black border",
    "62": "Unknown",
    "63": "Unknown",
    "20": "Solid white line",
    "21": "White chequerboard pattern",
    "22": "Broken white line",
    "24": "Unknown",
    "30": "Unknown",
}

LINE_TYPE_WIDTH = {
    "0": 0.15,
    "1": 0.15,
    "2": 0.15,
    "3": 0.15,
    "4": 0.15,
    "5": 0.15,
    "6": 0.15,
    "7": 0.15,
    "8": 0.15,
    "9": 0.15,
    "10":0.15,
    "12":0.15,
    "19":0.15,
    "42":0.15,
    "51":0.15,
    "52":0.15,
    "53":0.15,
    "54":1.0,
    "55":0.15,
    "56":1.0,
    "57":0.15,
    "58":0.15,
    "59":0.15,
    "60":0.15,
    "62":0.15,
    "63":0.15,
    "20":0.15,
    "21":0.15,
    "22":0.15,
    "24":0.15,
    "30":0.15,
}

# color_cycler = plt.rcParams['axes.prop_cycle']
# Set all line types to dark grey instead of using colormap
LINE_TYPE_COLORS = {str(k): '#8A8A8A' for k in LINE_TYPE_CODES.keys()}
LINE_TYPE_COLORS["0"] = (0,0,0,0)

LINE_TYPE_LINSTYLE = {str(k): "-" for k in LINE_TYPE_CODES.keys()}

LIGHT_TYPE_CODES = {
    "101": "Green embedded lights, bidirectional along string axis",
    "102": "Blue lights, omnidirectional",
    "103": "Closely spaced, embedded amber lights. Unidirectional to right of string",
    "104": "Closely spaced, pulsating embedded amber lights. Unidirectional to right of string",
    "105": "Alternating green and amber embedded lights, bidirectional along string axis",
    "106": "Red lights, omnidirectional",
    "107": "unidirectional steady green lights",
    "108": "unidirectional, alternating green and amber lights"
}

GEOMETRY_ROW_CODES = ["111", "112", "113", "114", "115", "116"]

RUNWAY_CODE = "100"

PAVEMENT_CODE = "110"

MARKING_CODE = "120"

class Geometry():
    def __init__(self, subsample_max_distance = 10):
        self.subsample_max_distance = subsample_max_distance
        
    def convert_geodetic2enu(self, lat, lon):
        lat0, lon0, h0 = self.datum
        # assume flat airport because X-Plane database doesn't give give elevation for each point
        return geodetic2enu(lat, lon, h0, lat0, lon0, h0)    
    
    def linear_interpolation(self, node_1, node_2):
        # if distance between PointGeometry -> PointGeometry is larger than 10m (in XYZ coordinates), subsample to have at least one point evert 10m
        distance = np.linalg.norm(np.array([node_1.x, node_1.y, node_1.z])-np.array([node_2.x, node_2.y, node_2.z]))
        if distance >= self.subsample_max_distance:
            no_subsamples = int(distance // self.subsample_max_distance)
            t_subsamples = np.linspace(0,1,no_subsamples+2)[1:-1]   # first and last point are nodes itself
            
            # interpolate lat and lon
            intermediate_nodes = []
            lat_1, lon_1 = node_1.lat, node_1.lon
            lat_2, lon_2 = node_2.lat, node_2.lon
            
            for t in t_subsamples:
                lat_interp = (1-t) * lat_1 + t * lat_2
                lon_interp = (1-t) * lon_1 + t * lon_2
                intermediate_nodes.append(Node(lat_interp, lon_interp, node_1.datum, marking=node_1.marking, light=node_1.light))
            
            return intermediate_nodes
        
        else:
            return []

class PointGeometry(Geometry):
    def __init__(self):
        super().__init__()

class BezierGeometry(Geometry):
    def __init__(self):
        super().__init__()
           

class Node(PointGeometry):   # row code 111
    def __init__(self, lat, lon, datum, marking=None, light=None):
        super().__init__()
        self.datum  = datum
        self.lat = lat
        self.lon = lon
        self.e, self.n, self.u = self.convert_geodetic2enu(self.lat,self.lon)
        self.x, self.y, self.z = converter.convert_geodetic2xyz(self.lat,self.lon,self.datum[2])
        self.marking = marking
        self.light = light
        
        assert -90 <= self.lat <= 90
        assert -180 <= self.lon <= 180
        assert isinstance(self.marking, str) or (self.marking is None)
        assert isinstance(self.light, str) or (self.light is None)
        
    
    def __repr__(self):
        return f"Node(Lat/Lon ({self.lat}, {self.lon}), ENU ({self.e}, {self.n}, {self.u}), Type {self.marking}/{self.light})"

class BezierNode(BezierGeometry): # row code 112
    def __init__(self, lat, lon, ctrl_lat, ctrl_lon, datum, marking=None, light=None):
        super().__init__()
        self.datum  = datum
        self.lat = lat
        self.lon = lon
        self.e, self.n, self.u = self.convert_geodetic2enu(self.lat,self.lon)
        self.x, self.y, self.z = converter.convert_geodetic2xyz(self.lat,self.lon,self.datum[2])
        self.ctrl_lat_f = ctrl_lat
        self.ctrl_lon_f = ctrl_lon
        self.ctrl_lat_b = self.lat - (ctrl_lat - self.lat)
        self.ctrl_lon_b = self.lon - (ctrl_lon - self.lon)
        self.ctrl_e_f, self.ctrl_n_f, self.ctrl_u_f = self.convert_geodetic2enu(self.ctrl_lat_f, self.ctrl_lon_f)
        self.ctrl_e_b, self.ctrl_n_b, self.ctrl_u_b = self.convert_geodetic2enu(self.ctrl_lat_b, self.ctrl_lon_b)
        self.ctrl_x_f, self.ctrl_y_f, self.ctrl_z_f = converter.convert_geodetic2xyz(self.ctrl_lat_f, self.ctrl_lon_f, self.datum[2])
        self.ctrl_x_b, self.ctrl_y_b, self.ctrl_z_b = converter.convert_geodetic2xyz(self.ctrl_lat_b, self.ctrl_lon_b, self.datum[2])
        self.marking = marking
        self.light = light
        
        assert -90 <= self.lat <= 90
        assert -180 <= self.lon <= 180
        assert -90 <= self.ctrl_lat_f <= 90
        assert -180 <= self.ctrl_lon_f <= 180
        assert -90 <= self.ctrl_lat_b <= 90
        assert -180 <= self.ctrl_lon_b <= 180
        assert isinstance(self.marking, str) or (self.marking is None)
        assert isinstance(self.light, str) or (self.light is None)
    
    def __repr__(self):
        return f"BezierNode(Lat/Lon ({self.lat}, {self.lon}), ENU ({self.e}, {self.n}, {self.u}), Control Lat/Lon Forward ({self.ctrl_lat_f}, {self.ctrl_lon_f}), Control ENU Forward ({self.ctrl_e_f}, {self.ctrl_n_f}, {self.ctrl_u_f}), Control Lat/Lon Backward ({self.ctrl_lat_b}, {self.ctrl_lon_b}), Control ENU Backward ({self.ctrl_e_b}, {self.ctrl_n_b}, {self.ctrl_u_b}), Type {self.marking})"

class NodeImplictClose(PointGeometry): # row code 113
    def __init__(self, lat, lon, datum, marking=None, light=None):
        super().__init__()
        self.datum  = datum
        self.lat = lat
        self.lon = lon
        self.e, self.n, self.u = self.convert_geodetic2enu(self.lat,self.lon)
        self.x, self.y, self.z = converter.convert_geodetic2xyz(self.lat,self.lon,self.datum[2])
        self.marking = marking
        self.light = light
        
        assert -90 <= self.lat <= 90
        assert -180 <= self.lon <= 180
    
    def __repr__(self):
        return f"NodeImplicitClose(Lat/Lon ({self.lat}, {self.lon}), ENU ({self.e}, {self.n}, {self.u}), Type {self.marking})"
        
class BezierNodeImplictClose(BezierGeometry): # row code 114
    def __init__(self, lat, lon, ctrl_lat, ctrl_lon, datum, marking=None, light=None):
        super().__init__()
        self.datum  = datum
        self.lat = lat
        self.lon = lon
        self.e, self.n, self.u = self.convert_geodetic2enu(self.lat,self.lon)
        self.x, self.y, self.z = converter.convert_geodetic2xyz(self.lat,self.lon,self.datum[2])
        self.ctrl_lat_f = ctrl_lat
        self.ctrl_lon_f = ctrl_lon
        self.ctrl_lat_b = self.lat - (ctrl_lat - self.lat)
        self.ctrl_lon_b = self.lon - (ctrl_lon - self.lon)
        self.ctrl_e_f, self.ctrl_n_f, self.ctrl_u_f = self.convert_geodetic2enu(self.ctrl_lat_f, self.ctrl_lon_f)
        self.ctrl_e_b, self.ctrl_n_b, self.ctrl_u_b = self.convert_geodetic2enu(self.ctrl_lat_b, self.ctrl_lon_b)
        self.ctrl_x_f, self.ctrl_y_f, self.ctrl_z_f = converter.convert_geodetic2xyz(self.ctrl_lat_f, self.ctrl_lon_f,self.datum[2])
        self.ctrl_x_b, self.ctrl_y_b, self.ctrl_z_b = converter.convert_geodetic2xyz(self.ctrl_lat_b, self.ctrl_lon_b,self.datum[2])
        self.marking = marking
        self.light = light
        
        assert -90 <= self.lat <= 90
        assert -180 <= self.lon <= 180
        assert -90 <= self.ctrl_lat_f <= 90
        assert -180 <= self.ctrl_lon_f <= 180
        assert -90 <= self.ctrl_lat_b <= 90
        assert -180 <= self.ctrl_lon_b <= 180
        assert isinstance(self.marking, str) or (self.marking is None)
        assert isinstance(self.light, str) or (self.light is None)
    
    def __repr__(self):
        return f"BezierNodeImplicitClose(Lat/Lon ({self.lat}, {self.lon}), ENU ({self.e}, {self.n}, {self.u}), Control Lat/Lon Forward ({self.ctrl_lat_f}, {self.ctrl_lon_f}), Control ENU Forward ({self.ctrl_e_f}, {self.ctrl_n_f}, {self.ctrl_u_f}), Control Lat/Lon Backward ({self.ctrl_lat_b}, {self.ctrl_lon_b}), Control ENU Backward ({self.ctrl_e_b}, {self.ctrl_n_b}, {self.ctrl_u_b}), Type {self.marking})"

class NodeTerminal(PointGeometry):   # row code 115
    def __init__(self, lat, lon, datum):
        super().__init__()
        self.datum  = datum
        self.lat = lat
        self.lon = lon
        self.e, self.n, self.u = self.convert_geodetic2enu(self.lat,self.lon)
        self.x, self.y, self.z = converter.convert_geodetic2xyz(self.lat,self.lon,self.datum[2])
        self.marking = None # terminal nodes don't have any marking
        self.light = None
        
        assert -90 <= self.lat <= 90
        assert -180 <= self.lon <= 180
    
    def __repr__(self):
        return f"NodeTerminal(Lat/Lon ({self.lat}, {self.lon}), ENU ({self.e}, {self.n}, {self.u}))"

class BezierNodeTerminal(BezierGeometry): # row code 116
    def __init__(self, lat, lon , ctrl_lat, ctrl_lon, datum):
        super().__init__()
        self.datum  = datum
        self.lat = lat
        self.lon = lon
        self.e, self.n, self.u = self.convert_geodetic2enu(self.lat,self.lon)
        self.x, self.y, self.z = converter.convert_geodetic2xyz(self.lat,self.lon,self.datum[2])
        self.ctrl_lat_f = ctrl_lat
        self.ctrl_lon_f = ctrl_lon
        self.ctrl_lat_b = self.lat - (ctrl_lat - self.lat)
        self.ctrl_lon_b = self.lon - (ctrl_lon - self.lon)
        self.ctrl_e_f, self.ctrl_n_f, self.ctrl_u_f = self.convert_geodetic2enu(self.ctrl_lat_f, self.ctrl_lon_f)
        self.ctrl_e_b, self.ctrl_n_b, self.ctrl_u_b = self.convert_geodetic2enu(self.ctrl_lat_b, self.ctrl_lon_b)
        self.ctrl_x_f, self.ctrl_y_f, self.ctrl_z_f = converter.convert_geodetic2xyz(self.ctrl_lat_f, self.ctrl_lon_f,self.datum[2])
        self.ctrl_x_b, self.ctrl_y_b, self.ctrl_z_b = converter.convert_geodetic2xyz(self.ctrl_lat_b, self.ctrl_lon_b,self.datum[2])
        self.marking = None
        self.light = None
        
        assert -90 <= self.lat <= 90
        assert -180 <= self.lon <= 180
        assert -90 <= self.ctrl_lat_f <= 90
        assert -180 <= self.ctrl_lon_f <= 180
        assert -90 <= self.ctrl_lat_b <= 90
        assert -180 <= self.ctrl_lon_b <= 180
        assert isinstance(self.marking, str) or (self.marking is None)
        assert isinstance(self.light, str) or (self.light is None)
    
    def __repr__(self):
        return f"BezierNodeTerminal(Lat/Lon ({self.lat}, {self.lon}), ENU ({self.e}, {self.n}, {self.u}), Control Lat/Lon Forward ({self.ctrl_lat_f}, {self.ctrl_lon_f}), Control ENU Forward ({self.ctrl_e_f}, {self.ctrl_n_f}, {self.ctrl_u_f}), Control Lat/Lon Backward ({self.ctrl_lat_b}, {self.ctrl_lon_b}), Control ENU Backward ({self.ctrl_e_b}, {self.ctrl_n_b}, {self.ctrl_u_b}))"

class AirportRecord():
    def __init__(self,ICAO,datum_lat,datum_lon,elevation):
        self.icao = ICAO
        self.datum_lat = datum_lat
        self.datum_lon = datum_lon
        self.elevation = elevation
    
    def __repr__(self):
        return f"""AirportRecord(ICAO {self.icao}, Latitude {self.datum_lat} deg, Longitude {self.datum_lon} deg, Elevation {self.elevation} m)"""
    
    def get_datum(self):
        return (self.datum_lat, self.datum_lon, self.elevation)

class GeometryRecord():
    def __init__(self,):
        pass
    
    def convert2lines(self, node_string, n_eval=100, cs="XYZ"):
        """Function that converts list of nodes to points. Mostly used to discretize bezier curves into lines

        Args:
            node_string (_type_): List of nodes.
            n_eval (int, optional): Number of points to discretize Bezier curves. Defaults to 50.

        Returns:
            _type_: e_coordinates, n_corodinates, u_coordinates
        """
        
        # if isinstance(node_string[-1], NodeImplictClose) or isinstance(node_string[-1], BezierNodeImplictClose):
        #     node_string = node_string + [node_string[0]]    # add first element to end
            
        #######################################################################################
        ### For ENU coordinates ########################
        #######################################################################################
        if cs=="ENU":
        
            e_points = []
            n_points = []
            u_points = []
            
            for i in range(len(node_string)-1):
                minus_node = node_string[i]
                plus_node = node_string[i+1]
                
                # case node -> node: line
                if isinstance(minus_node,PointGeometry) and isinstance(plus_node,PointGeometry):
                    e_points.append(minus_node.e)
                    n_points.append(minus_node.n)
                    u_points.append(minus_node.u)

                # case node -> bezier: cubic bezier with the first control point being the point itself
                elif isinstance(minus_node,PointGeometry) and isinstance(plus_node,BezierGeometry):
                    nodes_segment = np.array([[minus_node.e, minus_node.e, plus_node.ctrl_e_b, plus_node.e],
                                            [minus_node.n, minus_node.n, plus_node.ctrl_n_b, plus_node.n],
                                            [minus_node.u, minus_node.u, plus_node.ctrl_u_b, plus_node.u]])
                    curve = bezier.Curve(nodes_segment, degree=3)   # quadratic bezier
                    
                    eval_points = curve.evaluate_multi(np.linspace(0,1,n_eval))
                    
                    e_points += list(eval_points[0,:-1])
                    n_points += list(eval_points[1,:-1])
                    u_points += list(eval_points[2,:-1])
                    
                    
                # case bezier -> node: cubic bezier with the second control being the terminal point itself
                elif isinstance(minus_node,BezierGeometry) and isinstance(plus_node,PointGeometry):
                    nodes_segment = np.array([[minus_node.e, minus_node.ctrl_e_f,  plus_node.e, plus_node.e],
                                            [minus_node.n, minus_node.ctrl_n_f, plus_node.n, plus_node.n],
                                            [minus_node.u, minus_node.ctrl_u_f, plus_node.u, plus_node.u]])
                    curve = bezier.Curve(nodes_segment, degree=3)   # quadratic bezier
                    
                    eval_points = curve.evaluate_multi(np.linspace(0,1,n_eval))
                    
                    e_points += list(eval_points[0,:-1])
                    n_points += list(eval_points[1,:-1])
                    u_points += list(eval_points[2,:-1])
                
                # case bezier -> bezier: cubic bezier
                elif isinstance(minus_node,BezierGeometry) and isinstance(plus_node,BezierGeometry):
                    nodes_segment = np.array([[minus_node.e, minus_node.ctrl_e_f, plus_node.ctrl_e_b, plus_node.e],
                                            [minus_node.n, minus_node.ctrl_n_f, plus_node.ctrl_n_b, plus_node.n],
                                            [minus_node.u, minus_node.ctrl_u_f, plus_node.ctrl_u_b, plus_node.u]])
                    curve = bezier.Curve(nodes_segment, degree=3)   # cubic bezier
                    
                    eval_points = curve.evaluate_multi(np.linspace(0,1,n_eval))
                    
                    e_points += list(eval_points[0,:-1])
                    n_points += list(eval_points[1,:-1])
                    u_points += list(eval_points[2,:-1])
                
                else:
                    raise ValueError
                
            # add last_segment
            e_points.append(node_string[-1].e)
            n_points.append(node_string[-1].n)
            u_points.append(node_string[-1].u)
            
            return e_points, n_points, u_points
        
        #######################################################################################
        ### For XYZ coordinates ########################
        #######################################################################################
        elif cs=="XYZ":
        
            x_points = []
            y_points = []
            z_points = []
            
            for i in range(len(node_string)-1):
                minus_node = node_string[i]
                plus_node = node_string[i+1]
                
                # case node -> node
                if isinstance(minus_node,PointGeometry) and isinstance(plus_node,PointGeometry):
                    x_points.append(minus_node.x)
                    y_points.append(minus_node.y)
                    z_points.append(minus_node.z)

                # case node -> bezier: cubic bezier with the first control point being the point itself
                elif isinstance(minus_node,PointGeometry) and isinstance(plus_node,BezierGeometry):
                    nodes_segment = np.array([[minus_node.x, minus_node.x, plus_node.ctrl_x_b, plus_node.x],
                                            [minus_node.y, minus_node.y, plus_node.ctrl_y_b, plus_node.y],
                                            [minus_node.z, minus_node.z, plus_node.ctrl_z_b, plus_node.z]])
                    curve = bezier.Curve(nodes_segment, degree=3)   # quadratic bezier
                    
                    eval_points = curve.evaluate_multi(np.linspace(0,1,n_eval))
                    
                    x_points += list(eval_points[0,:-1])
                    y_points += list(eval_points[1,:-1])
                    z_points += list(eval_points[2,:-1])
                    
                    
                # case bezier -> node: cubic bezier with the second control being the terminal point itself
                elif isinstance(minus_node,BezierGeometry) and isinstance(plus_node,PointGeometry):
                    nodes_segment = np.array([[minus_node.x, minus_node.ctrl_x_f, plus_node.x, plus_node.x],
                                            [minus_node.y, minus_node.ctrl_y_f, plus_node.y, plus_node.y],
                                            [minus_node.z, minus_node.ctrl_z_f, plus_node.z, plus_node.z]])
                    curve = bezier.Curve(nodes_segment, degree=3)   # quadratic bezier
                    
                    eval_points = curve.evaluate_multi(np.linspace(0,1,n_eval))
                    
                    x_points += list(eval_points[0,:-1])
                    y_points += list(eval_points[1,:-1])
                    z_points += list(eval_points[2,:-1])
                
                # case bezier -> bezier: cubic bezier
                elif isinstance(minus_node,BezierGeometry) and isinstance(plus_node,BezierGeometry):
                    nodes_segment = np.array([[minus_node.x, minus_node.ctrl_x_f, plus_node.ctrl_x_b, plus_node.x],
                                            [minus_node.y, minus_node.ctrl_y_f, plus_node.ctrl_y_b, plus_node.y],
                                            [minus_node.z, minus_node.ctrl_z_f, plus_node.ctrl_z_b, plus_node.z]])
                    curve = bezier.Curve(nodes_segment, degree=3)   # cubic bezier
                    
                    eval_points = curve.evaluate_multi(np.linspace(0,1,n_eval))
                    
                    x_points += list(eval_points[0,:-1])
                    y_points += list(eval_points[1,:-1])
                    z_points += list(eval_points[2,:-1])
                
                else:
                    raise ValueError
                
            # add last_segment
            x_points.append(node_string[-1].x)
            y_points.append(node_string[-1].y)
            z_points.append(node_string[-1].z)
            
            return x_points, y_points, z_points

class LineRecord(GeometryRecord):
    def __init__(self, name, nodes):
        super().__init__()
        self.name = name
        self.nodes = nodes
        self.line_type = self.get_line_type()
        self.mesh = None
    
    def __repr__(self):
        return f"LineRecord({self.name}, {len(self.nodes)} Nodes, Line Type {self.line_type})"
    
    def get_line_type(self):
        all_line_types = set([n.marking for n in self.nodes])
        all_line_types -= {None}    # the none type comes from terminal nodes that don't specify a marking type
        # all_line_types1  = all_line_types & set(LINE_TYPE_CODES.keys())  # set intersection
        if len(all_line_types) == 0:   # empty case
            return '0'
        elif len(all_line_types) == 1:     # multiple marking types
            return list(all_line_types)[0]
        else:
            # raise ValueError(f"Multiple marking types detected. {all_line_types1}")
            
            print("multiple line types detected")
            return "Multiple"
    


class PavementRecord(GeometryRecord):
    def __init__(self, name, nodes, hole_nodes, surface_type):
        super().__init__()
        self.name = name
        self.nodes = nodes
        self.hole_nodes = hole_nodes    # nested list
        self.surface_type = surface_type
        self.mesh = None
    
    def __repr__(self):
        return f"PavementRecord({self.name}, {len(self.nodes)} Nodes, {len(self.hole_nodes)} Holes, Surface Type {self.surface_type})"
    
class RunwayRecord(GeometryRecord):
    def __init__(self, name, start_lat, start_lon, end_lat, end_lon, width_m, datum):
        super().__init__()
        self.name = name
        self.datum = datum
        self.start_lat = start_lat
        self.start_lon = start_lon
        self.start_e, self.start_n, self.start_u = self.geodetic2enu(self.start_lat, self.start_lon)
        self.start_x, self.start_y, self.start_z = converter.convert_geodetic2xyz(self.start_lat, self.start_lon, self.datum[2])
        self.end_lat = end_lat
        self.end_lon = end_lon
        self.end_e, self.end_n, self.end_u = self.geodetic2enu(self.end_lat, self.end_lon)
        self.end_x, self.end_y, self.end_z = converter.convert_geodetic2xyz(self.end_lat, self.end_lon, self.datum[2])
        self.width_m = width_m
        self.nodes = self.get_runway_perimeter()
        self.mesh = None
        
        
    def geodetic2enu(self,lat,lon):
        lat0, lon0, h0 = self.datum
        return geodetic2enu(lat, lon, h0, lat0, lon0, h0) 

    def enu2geodetic(self,e,n,u):
        lat0, lon0, h0 = self.datum
        return enu2geodetic(e, n, u,lat0, lon0, h0)
    
    def get_runway_perimeter(self):
        xyz_start = np.array([self.start_x, self.start_y, self.start_z])
        xyz_end = np.array([self.end_x, self.end_y, self.end_z])
        
        # add the two points at the start
        unit_start_end = (xyz_end-xyz_start)/np.linalg.norm(xyz_end-xyz_start)
        p1 = xyz_start + 0.5 * self.width_m * np.array([-unit_start_end[2], unit_start_end[1], unit_start_end[0]])  #right
        p2 = xyz_start + 0.5 * self.width_m * np.array([unit_start_end[2], unit_start_end[1], -unit_start_end[0]])  #left
        
        # add the two points at the end
        unit_end_start = (xyz_start-xyz_end)/np.linalg.norm(xyz_start-xyz_end)
        p3 = xyz_end + 0.5 * self.width_m * np.array([-unit_end_start[2], unit_end_start[1], unit_end_start[0]])  #right
        p4 = xyz_end + 0.5 * self.width_m * np.array([unit_end_start[2], unit_end_start[1], -unit_end_start[0]])  #left
        
        # corner nodes
        node_1 = Node(*converter.convert_xyz2geodetic(*p1)[:2],self.datum)
        node_2 = Node(*converter.convert_xyz2geodetic(*p2)[:2],self.datum)
        node_3 = Node(*converter.convert_xyz2geodetic(*p3)[:2],self.datum)
        node_4 = Node(*converter.convert_xyz2geodetic(*p4)[:2],self.datum)
        
        # get intermediate_nodes (sequence is p1, p2, p3, p4)
        intermediate_nodes_12 = node_1.linear_interpolation(node_1, node_2)
        intermediate_nodes_23 = node_1.linear_interpolation(node_2, node_3)
        intermediate_nodes_34 = node_1.linear_interpolation(node_3, node_4)
        intermediate_nodes_41 = node_1.linear_interpolation(node_4, node_1)
        
        if len(intermediate_nodes_41) == 0: # if there are no points between node_4 and node_1 (highly unlikeley), convert node_4 to NodeImplicitClose
            node_4 = NodeImplictClose(*converter.convert_xyz2geodetic(*p4)[:2],self.datum)
        else:
            intermediate_nodes_41[-1] = NodeImplictClose(intermediate_nodes_41[-1].lat, intermediate_nodes_41[-1].lon, intermediate_nodes_41[-1].datum) 
        
        return [node_1, *intermediate_nodes_12, node_2, *intermediate_nodes_23, node_3, *intermediate_nodes_34, node_4, *intermediate_nodes_41]
        
        # enu_start = np.array([self.start_e,self.start_n,self.start_u])
        # enu_end = np.array([self.end_e,self.end_n,self.end_u])
        
        # # add the two points at the start
        # unit_start_end = (enu_end-enu_start)/np.linalg.norm(enu_end-enu_start)
        # p1 = enu_start + 0.5 * self.width_m * np.array([-unit_start_end[1], unit_start_end[0], unit_start_end[2]])  #left
        # p2 = enu_start + 0.5 * self.width_m * np.array([unit_start_end[1], -unit_start_end[0], unit_start_end[2]])  #right
        
        # # add the two points at the end
        # unit_end_start = (enu_start-enu_end)/np.linalg.norm(enu_start-enu_end)
        # p3 = enu_end + 0.5 * self.width_m * np.array([-unit_end_start[1], unit_end_start[0], unit_end_start[2]])  #left
        # p4 = enu_end + 0.5 * self.width_m * np.array([unit_end_start[1], -unit_end_start[0], unit_end_start[2]])  #right
        
        # return [Node(*self.enu2geodetic(*p1)[:2],self.datum), Node(*self.enu2geodetic(*p2)[:2],self.datum), Node(*self.enu2geodetic(*p3)[:2],self.datum), NodeImplictClose(*self.enu2geodetic(*p4)[:2],self.datum)]
    
    def __repr__(self):
        return f"RunwayRecord({self.name}, Start Lat/Lon ({self.start_lat}/{self.start_lon}), End Lat/Lon ({self.end_lat}/{self.end_lon}), Width {self.width_m} m)"
        


class Airport():
    def __init__(self,icao,data_directory="./data/"):
        self.raw_lines = load_preprocess_dat_file(data_directory+icao+".dat")
        print("Imported .dat file")
        self.airport_record = self.get_airport_record()
        print("Got airport record")
        self.line_records  = self.get_line_records()
        print("Processed line records")
        self.pavement_records = self.get_pavement_records()
        print("Processed pavement records")
        self.runway_records = self.get_runway_records()
        print("Processed runway records")
        
    def get_airport_record(self):
        icao = None
        datum_lat = None
        datum_lon = None
        field_elevation =  None
        
        for l in self.raw_lines:
            if l.split(" ")[0] == "1":  #this is the airport record
                icao = l.split(" ")[4]
                field_elevation = float(l.split(" ")[1])*0.3048 # X-Plane gives the field elevation in ft, we convert to m
            
            if l.startswith("1302 datum_lat"):
                datum_lat = float(l.split(" ")[2])
            
            if l.startswith("1302 datum_lon"):
                datum_lon = float(l.split(" ")[2]) 
        
        return AirportRecord(icao, datum_lat, datum_lon, field_elevation)
    
    def get_runway_records(self):
        rwy_records = []
        for i,l in tqdm(enumerate(self.raw_lines), total=len(self.raw_lines)):
            if l.split(" ")[0] == RUNWAY_CODE:
                vals = l.split(" ")
                width_m = float(vals[1])
                lat_start = float(vals[9])
                lon_start = float(vals[10])
                lat_end = float(vals[18])
                lon_end = float(vals[19])
                name = f"{vals[8]}/{vals[17]}"

                rwy_records.append(RunwayRecord(name,lat_start,lon_start,lat_end,lon_end,width_m,self.airport_record.get_datum()))
        
        return rwy_records
    
    def get_line_records(self):
        non_geometry_row_codes = list(ALL_ROW_CODES.keys())
        [non_geometry_row_codes.remove(gc) for gc in GEOMETRY_ROW_CODES]
        
        line_features = []
        current_line_feature = None
        for i,l in tqdm(enumerate(self.raw_lines), total=len(self.raw_lines)):
            if l.split(" ")[0] in non_geometry_row_codes:   # new record start
                if current_line_feature is not None:
                    print("contact")
                    line_features.append(copy(current_line_feature))
                    current_line_feature = None
                
            if l.split(" ")[0] == "120": # row code for linear features such as taxiway markings
                name = l[4:]
                current_line_feature = {"name": name, "nodes":[]}
            
            # case node row code 111
            elif (l.split(" ")[0] == "111") and (current_line_feature is not None):
                vals = unpack_nodes(l)
                node = Node(**vals, datum=self.airport_record.get_datum())
                intermediate_nodes = []
                if len(current_line_feature["nodes"]) > 0:
                    previous_node = current_line_feature["nodes"][-1]
                    if isinstance(previous_node, PointGeometry):
                        intermediate_nodes = node.linear_interpolation(previous_node, node)
                    
                current_line_feature["nodes"].extend([*intermediate_nodes, node])
            
            # case node row code 112
            elif (l.split(" ")[0] == "112") and (current_line_feature is not None):
                vals = unpack_nodes(l)
                current_line_feature["nodes"].append(BezierNode(**vals, datum=self.airport_record.get_datum()))
            
            # case node row code 113
            elif (l.split(" ")[0] == "113") and (current_line_feature is not None):
                vals = unpack_nodes(l)
                node = NodeImplictClose(**vals, datum=self.airport_record.get_datum())
                intermediate_nodes = []
                if len(current_line_feature["nodes"]) > 0:
                    previous_node = current_line_feature["nodes"][-1]
                    if isinstance(previous_node, PointGeometry):
                        intermediate_nodes = node.linear_interpolation(previous_node, node)
                    
                current_line_feature["nodes"].extend([*intermediate_nodes, node])
            
            # case node row code 114
            elif (l.split(" ")[0] == "114") and (current_line_feature is not None):
                vals = unpack_nodes(l)
                current_line_feature["nodes"].append(BezierNodeImplictClose(**vals, datum=self.airport_record.get_datum()))
            
            # case node row code 115
            elif (l.split(" ")[0] == "115") and (current_line_feature is not None):
                vals = unpack_nodes(l)
                node = NodeTerminal(**vals, datum=self.airport_record.get_datum())
                intermediate_nodes = []
                if len(current_line_feature["nodes"]) > 0:
                    previous_node = current_line_feature["nodes"][-1]
                    if isinstance(previous_node, PointGeometry):
                        intermediate_nodes = node.linear_interpolation(previous_node, node)
                    
                current_line_feature["nodes"].extend([*intermediate_nodes, node])

            
            # case node row code 116
            elif (l.split(" ")[0] == "116") and (current_line_feature is not None):
                vals = unpack_nodes(l)
                current_line_feature["nodes"].append(BezierNodeTerminal(**vals, datum=self.airport_record.get_datum()))
            
            # else:
            #     raise ValueError("Invalid geometry code.")

        
        return [LineRecord(lf["name"], lf["nodes"]) for lf in line_features]
    
    def get_pavement_records(self):
        non_geometry_row_codes = list(ALL_ROW_CODES.keys())
        [non_geometry_row_codes.remove(gc) for gc in GEOMETRY_ROW_CODES]
        
        pavement_features = []
        current_pavement_feature = None
        for i,l in tqdm(enumerate(self.raw_lines), total=len(self.raw_lines)):
            if l.split(" ")[0] in non_geometry_row_codes:   # new record start
                if current_pavement_feature is not None:
                    pavement_features.append(copy(current_pavement_feature))
                    current_pavement_feature = None
                
            if l.split(" ")[0] == "110": # row code for linear features such as taxiway markings
                if len(l.split(" ")) >= 5:  # there is a name defined
                    name = " ".join(l.split(" ")[4:])
                else:
                    name = ""
                    
                current_pavement_feature = {"name": name, "nodes":[], "hole_nodes":[], "surface_type": l.split(" ")[1]}
                current_node_string = []
            
            # case node row code 111
            elif (l.split(" ")[0] == "111") and (current_pavement_feature is not None):
                vals = unpack_nodes(l)
                node = Node(**vals, datum=self.airport_record.get_datum())
                intermediate_nodes = []
                if len(current_node_string) > 0:
                    previous_node = current_node_string[-1]
                    if isinstance(previous_node, PointGeometry):
                        intermediate_nodes = node.linear_interpolation(previous_node, node)
                    
                current_node_string.extend([*intermediate_nodes, node])
            
            # case node row code 112
            elif (l.split(" ")[0] == "112") and (current_pavement_feature is not None):
                vals = unpack_nodes(l)
                current_node_string.append(BezierNode(**vals, datum=self.airport_record.get_datum()))
            
            # case node row code 113
            elif (l.split(" ")[0] == "113") and (current_pavement_feature is not None):
                vals = unpack_nodes(l)
                node = NodeImplictClose(**vals, datum=self.airport_record.get_datum())
                intermediate_nodes = []
                if len(current_node_string) > 0:
                    previous_node = current_node_string[-1]
                    if isinstance(previous_node, PointGeometry):
                        intermediate_nodes = node.linear_interpolation(previous_node, node)
                    
                current_node_string.extend([*intermediate_nodes, node])
                
                if len(current_pavement_feature["nodes"])==0:
                    current_pavement_feature["nodes"] = copy(current_node_string)
                else:
                    current_pavement_feature["hole_nodes"].append(copy(current_node_string))
                current_node_string = []
                    
            # case node row code 114
            elif (l.split(" ")[0] == "114") and (current_pavement_feature is not None):
                vals = unpack_nodes(l)
                current_node_string.append(BezierNodeImplictClose(**vals, datum=self.airport_record.get_datum()))
                if len(current_pavement_feature["nodes"])==0:
                    current_pavement_feature["nodes"] = copy(current_node_string)
                else:
                    current_pavement_feature["hole_nodes"].append(copy(current_node_string))
                current_node_string = []
            
            # case node row code 115
            elif (l.split(" ")[0] == "115") and (current_pavement_feature is not None):
                vals = unpack_nodes(l)
                node = NodeTerminal(**vals, datum=self.airport_record.get_datum())
                intermediate_nodes = []
                if len(current_node_string) > 0:
                    previous_node = current_node_string[-1]
                    if isinstance(previous_node, PointGeometry):
                        intermediate_nodes = node.linear_interpolation(previous_node, node)
                    
                current_node_string.extend([*intermediate_nodes, node])
                
                if len(current_pavement_feature["nodes"])==0:
                    current_pavement_feature["nodes"] = copy(current_node_string)
                else:
                    current_pavement_feature["hole_nodes"].append(copy(current_node_string))
                current_node_string = []
            
            # case node row code 116
            elif (l.split(" ")[0] == "116") and (current_pavement_feature is not None):
                vals = unpack_nodes(l)
                current_node_string.append(BezierNodeTerminal(**vals, datum=self.airport_record.get_datum()))
                if len(current_pavement_feature["nodes"])==0:
                    current_pavement_feature["nodes"] = copy(current_node_string)
                else:
                    current_pavement_feature["hole_nodes"].append(copy(current_node_string))
                current_node_string = []
            
            # else:
            #     raise ValueError("Invalid geometry code.")

        
        return [PavementRecord(pf["name"], pf["nodes"], pf["hole_nodes"], pf["surface_type"]) for pf in pavement_features]

def load_preprocess_dat_file(filepath):
    with open(filepath, "r") as file:
        lines = file.readlines()
    
    cleaned_lines = []
    for l in lines:
        cleaned_lines.append(re.sub(r'\s+', ' ', l).rstrip())
    
    return cleaned_lines

def unpack_nodes(line):
    vals = line.split(" ")
    code = vals[0]
    
    if code in ["111", "113", "115"]:
        if len(vals) == 5:
            return {"lat": float(vals[1]), "lon": float(vals[2]), "marking":vals[3], "light": vals[4]}
        elif len(vals) == 4:
            if int(vals[3]) <= 100: # line markings
                return {"lat": float(vals[1]), "lon": float(vals[2]), "marking":vals[3]}
            else:   # lights
                return {"lat": float(vals[1]), "lon": float(vals[2]), "light":vals[3]}
        elif len(vals) == 3:
            return {"lat": float(vals[1]), "lon": float(vals[2])}
        else:
            raise ValueError
    
    elif code in ["112", "114", "116"]:
        if len(vals) == 7:
            return {"lat": float(vals[1]), "lon": float(vals[2]), "ctrl_lat": float(vals[3]), "ctrl_lon": float(vals[4]), "marking":vals[5], "light":vals[6]}
        elif len(vals) == 6:
            if int(vals[5]) <= 100:
                return {"lat": float(vals[1]), "lon": float(vals[2]), "ctrl_lat": float(vals[3]), "ctrl_lon": float(vals[4]), "marking":vals[5]}
            else:
                return {"lat": float(vals[1]), "lon": float(vals[2]), "ctrl_lat": float(vals[3]), "ctrl_lon": float(vals[4]), "light":vals[5]}
        elif len(vals) == 5:
            return {"lat": float(vals[1]), "lon": float(vals[2]), "ctrl_lat": float(vals[3]), "ctrl_lon": float(vals[4])}
        else:
            raise ValueError
        
