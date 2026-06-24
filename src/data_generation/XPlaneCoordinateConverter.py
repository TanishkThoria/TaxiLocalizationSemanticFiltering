import zmq

class XPlaneCoordinateConverter():
    def __init__(self):
        # ZeroMQ Setup (REQ - Request Mode)
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect("tcp://localhost:5588")  # Connect to X-Plane plugin

    def convert_geodetic2xyz(self,lat,lon,elev):
        # y will be the y_agl for given lat lon. The estimate is more precise if elev is close to the ground truth as X-plane searches along the y axis
        # send request
        self.socket.send_string(f"world2local,{lat},{lon},{elev}")
        # Receive response
        response = self.socket.recv_string()
        local_x, local_y, local_z = map(float, response.split(","))
        # print("converted a point")
        
        return local_x, local_y, local_z
    
    def convert_xyz2geodetic(self,x,y,z):
        self.socket.send_string(f"local2world,{x},{y},{z}")
        # Receive response
        response = self.socket.recv_string()
        lat, lon, elev = map(float, response.split(","))
        # print("converted a point")
        
        return lat, lon, elev

if __name__ == "__main__":
    import numpy as np
    from tqdm import tqdm
    
    lats = [39.215558683780486 + 0.001*np.random.randn() for _ in range(100)]
    lons = [-82.22088766811655 + 0.001*np.random.randn() for _ in range(100)]
    elevs = [233.15 for _ in range(100)]
    
    converter = XPlaneCoordinateConverter()

    [print(converter.convert_geodetic2xyz(lat,lon,elev)) for lat,lon,elev in zip(lats,lons,elevs)]
    
    
