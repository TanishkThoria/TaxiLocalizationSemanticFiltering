import zmq
import threading
import queue
from XPPython3 import xp

class PythonInterface:
    def XPluginStart(self):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind("tcp://*:5588")

        # Queues for inter-thread communication
        self.request_queue = queue.Queue()
        self.response_queue = queue.Queue()

        # Start ZeroMQ listener in background
        zmq_thread = threading.Thread(target=self.zmq_listener, daemon=True)
        zmq_thread.start()
        
        # create probe
        self.probeRef = xp.createProbe()

        # Register a timer in the main thread to process requests.
        xp.registerFlightLoopCallback(self.process_requests, -1, 0)
        # print("started ZMQ")
        return "XPLM_WorldToLocal", "xppython3.worldtolocal", "Convert Lat/Lon to Local X-Plane Coordinates"

    def zmq_listener(self):
        while True:
            try:
                # Blocking call to get a request
                message = self.socket.recv_string()
                # print("received message")
                # Put the message into a thread-safe queue
                self.request_queue.put(message)
                

                # Wait until the main thread processes and enqueues a response
                response = self.response_queue.get()  # This blocks until a response is available
                self.socket.send_string(response)
                # print("sent message")
            except Exception as e:
                # print(f"ZMQ Error: {e}")
                try:
                    self.socket.send_string("ERROR")
                except Exception:
                    pass

    def process_requests(self, elapsedMe, elapsedSim, counter, refcon):
        """This callback runs in the main thread and processes queued requests."""
        while not self.request_queue.empty():
            message = self.request_queue.get()
            try:
                fun, val1, val2, val3 = message.split(",")
                # Now that we are in the main thread, it is safe to call xp functions.
                
                if fun == "world2local":
                    local_x, local_y, local_z = xp.worldToLocal(*map(float,[val1, val2, val3]))
                    info = xp.probeTerrainXYZ(self.probeRef, local_x, local_y, local_z)
                    y_agl = info.locationY
                    response = f"{local_x},{y_agl},{local_z}"
                
                elif fun == "local2world":
                    lat,lon,elev = xp.localToWorld(*map(float,[val1, val2, val3]))
                    
                    response = f"{lat},{lon},{elev}"
                    
                # response = f"{local_x},{local_y},{local_z}"
            except Exception as e:
                # print(f"Processing error: {e}")
                response = "ERROR"
            self.response_queue.put(response)
        # Returning a float indicates when next to call this callback.
        return -1

    def XPluginStop(self):
        self.socket.close()
        self.context.term()
        xp.unregisterFlightLoopCallback(self.process_requests, 0)

    def XPluginEnable(self):
        return 1

    def XPluginDisable(self):
        pass


# import zmq
# import threading
# from XPPython3 import xp

# # ZeroMQ Setup (REP - Reply Mode)

# class PythonInterface:
#     def XPluginStart(self):
#         self.context = zmq.Context()
#         self.socket = self.context.socket(zmq.REP)
#         self.socket.bind("tcp://*:5588")  # Listens on port 5555

#         # Run ZeroMQ listener in a background thread
#         zmq_thread = threading.Thread(target=self.zmq_listener, daemon=True)
#         zmq_thread.start()
#         print("started ZMQ")
#         return "XPLM_WorldToLocal", "xppython3.worldtolocal", "Convert Lat/Lon to Local X-Plane Coordinates"

    
#     def zmq_listener(self,):
#             while True:
#                 try:
#                     # print("hello")
#                     # Receive request (latitude, longitude, altitude)
#                     message = self.socket.recv_string()
#                     print("received message")
#                     lat, lon, alt = map(float, message.split(","))
                    
#                     # Convert to local coordinates
#                     local_x, local_y, local_z = xp.worldToLocal(lat, lon, alt)
#                     print("converted")
#                     # Send response
#                     response = f"{local_x},{local_y},{local_z}"
#                     self.socket.send_string(response)
#                     print("sent message")
                
#                 except Exception as e:
#                     print(f"ZMQ Error: {e}")
#                     self.socket.send_string("ERROR")
                    
#     def XPluginStop(self):
#         self.socket.close()
#         self.context.term()

#     def XPluginEnable(self):
#         return 1

#     def XPluginDisable(self):
#         pass
