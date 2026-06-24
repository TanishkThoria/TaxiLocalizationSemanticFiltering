import numpy as np
import moderngl
# import mapbox_earcut as earcut
from pyrr import Matrix44
from PIL import Image
from .helpers import LINE_TYPE_WIDTH
import gmsh
from scipy.interpolate import griddata

import glcontext

import os
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
# import moderngl
# ctx = moderngl.create_context(standalone=True)

# def collinearity_measure(p1, p2, p3):
#     x1, y1 = p1
#     x2, y2 = p2
#     x3, y3 = p3

#     # Compute the triangle area
#     area = abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)) / 2.0

#     # Compute the perimeter
#     d12 = np.linalg.norm(np.array(p2) - np.array(p1))
#     d23 = np.linalg.norm(np.array(p3) - np.array(p2))
#     d13 = np.linalg.norm(np.array(p3) - np.array(p1))
#     perimeter = d12 + d23 + d13

#     # Avoid division by zero (when all points are identical)
#     if perimeter == 0:
#         return 0.0

#     # Normalized collinearity measure
#     return area / perimeter




   
    
        # Ensure only given points are used
    # gmsh.option.setNumber("Mesh.ElementOrder", 0)  # Linear elements (no extra points)
    # gmsh.option.setNumber("Mesh.Algorithm", 5)  # Delaunay (or try 8 for frontal)
    # gmsh.option.setNumber("Mesh.RecombineAll", 1)  # Recombine into quadrilaterals
    
        # node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    # nodes = np.array(node_coords).reshape(-1, 3) 
    # # Extract triangular elements (2D elements with type 2 are triangles)
    # element_types, element_tags, element_node_tags = gmsh.model.mesh.getElements(dim=2)
    # triangles = np.array(element_node_tags[0]).reshape(-1, 3) - 1 

    # # Save and visualize
    # gmsh.write("polygon_with_holes2.msh")


def gmsh_triangulate(nodes_xyz, holes_xyz):
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.model.add("polygon_with_holes")

    outer_points = [gmsh.model.geo.addPoint(p[0],0,p[2]) for i,p in enumerate(nodes_xyz)]
    outer_lines = [gmsh.model.geo.addLine(outer_points[i], outer_points[i+1]) for i in range(nodes_xyz.shape[0]-1)] + [gmsh.model.geo.addLine(outer_points[-1], outer_points[0])]
    outer_curve = gmsh.model.geo.addCurveLoop(outer_lines)
    
    hole_curves = []
    for h in holes_xyz:
        hole_points = [gmsh.model.geo.addPoint(p[0],0,p[2]) for i,p in enumerate(h)]
        hole_lines = [gmsh.model.geo.addLine(hole_points[i], hole_points[i+1]) for i in range(h.shape[0]-1)] + [gmsh.model.geo.addLine(hole_points[-1], hole_points[0])]
        hole_curves.append(gmsh.model.geo.addCurveLoop(hole_lines))
    

    # Define surface with hole
    surface = gmsh.model.geo.addPlaneSurface([outer_curve, *hole_curves])

    # Synchronize before meshing
    gmsh.model.geo.synchronize()
    # gmsh.option.setNumber("Mesh.Algorithm", 5)  # Delaunay (or try 8 for frontal)
    # gmsh.option.setNumber("Mesh.RecombineAll", 1)  # Recombine into quadrilaterals
    gmsh.option.setNumber("Mesh.ElementOrder", 1)  # Linear elements (no extra points)

    # Generate the mesh
    gmsh.model.mesh.generate(2)
    
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    nodes = np.array(node_coords).reshape(-1, 3) 
    # Extract triangular elements (2D elements with type 2 are triangles)
    element_types, element_tags, element_node_tags = gmsh.model.mesh.getElements(dim=2)
    triangles = np.array(element_node_tags[0]).reshape(-1, 3) - 1 
    
    
    all_points_xyz = np.concatenate([nodes_xyz, *holes_xyz], axis=0)
    
    nodes[:,1] = griddata(all_points_xyz[:,[0,2]], all_points_xyz[:,1], nodes[:,[0,2]], method='cubic')

    # gmsh.fltk.run()

    gmsh.finalize()
    
    return nodes.astype('f4').flatten(), triangles.flatten()

def render_pavement(pavement_records, view_matrix, projection_matrix, window_width, window_height):    
    ctx = moderngl.create_context(standalone=True, backend='egl')
    fbo = ctx.framebuffer(color_attachments=[ctx.texture((window_width, window_height), 4)])
    fbo.use()
    
    all_vertices3d = []
    all_indices = []
    offset = 0
    
    def print_triangles(points, triangles):
        import matplotlib.pyplot as plt
        points = points.reshape(-1,3)
        for i in range(0,triangles.shape[0]-2, 3):
            p1 = points[triangles[i]]
            p2 = points[triangles[i+1]]
            p3 = points[triangles[i+2]]
            
            plt.plot([p1[0], p2[0], p3[0], p1[0]], [p1[2], p2[2], p3[2], p1[2]], 'o-', color='k', markersize=5)
            
        # plt.savefig("test.png",dpi=600)
        plt.show()
        
    for pavement_record in pavement_records:
        if pavement_record.mesh is None:
            # nodes
            p_x, p_y, p_z = pavement_record.convert2lines(pavement_record.nodes, n_eval=50)    
            nodes_xz = np.stack([np.array(p_x),np.array(p_z)],axis=1)
            nodes_xyz = np.stack([np.array(p_x),np.array(p_y),np.array(p_z)],axis=1)
            
            # holes
            holes_xz = []
            holes_xyz = []
            for h in pavement_record.hole_nodes:
                p_x, p_y, p_z = pavement_record.convert2lines(h, n_eval=50)
                holes_xz.append(np.stack([np.array(p_x),np.array(p_z)],axis=1))
                holes_xyz.append(np.stack([np.array(p_x),np.array(p_y),np.array(p_z)],axis=1))

            # Concatenate all coordinates into a single array
            all_coords = np.concatenate([nodes_xz, *holes_xz], axis=0)
            all_coords_xyz = np.concatenate([nodes_xyz, *holes_xyz], axis=0)


            # Triangulate using Earcut
            # vertex_count = np.cumsum([nodes_xz.shape[0],*[h.shape[0] for h in holes_xz]])  # Indices for Earcut
            # triangles = earcut.triangulate_float32(all_coords, vertex_count)
            vertices_3d, triangles = gmsh_triangulate(nodes_xyz, holes_xyz)
            pavement_record.mesh = {"vertices_3d":vertices_3d, "triangles":triangles}
            # col = [collinearity_measure(all_coords[triangles[i]], all_coords[triangles[i+1]], all_coords[triangles[i+2]]) for i in range(0,len(triangles)-2, 3)]
            # triangles2 = triangulate([nodes_xz, holes_xz])
            # print_triangles(all_coords_xyz, triangles)
            # Convert 2D to 3D by adding Z=0
            # vertices_3d = np.column_stack((all_coords, np.zeros(len(all_coords)))).astype('f4').flatten()
            # vertices_3d = all_coords_xyz.astype('f4').flatten()

            # print_triangles(vertices_3d, triangles)
            # Offset indices and store data
        else:
            vertices_3d = pavement_record.mesh["vertices_3d"]
            triangles = pavement_record.mesh["triangles"]
            
        all_indices.append(triangles + offset)
        all_vertices3d.append(vertices_3d)

        offset += int(len(vertices_3d)/3)  # Update offset

    # Merge all shapes into one big buffer
    all_vertices3d = np.concatenate(all_vertices3d)
    all_indices = np.concatenate(all_indices)
    
    

    # Create Shaders
    prog = ctx.program(
        vertex_shader="""
        #version 330
        in vec3 in_pos;
        uniform mat4 model;
        uniform mat4 projection;
        void main() {
            gl_Position = projection * model * vec4(in_pos, 1.0);
        }
        """,
        fragment_shader="""
        #version 330
        out vec4 fragColor;
        void main() {
            fragColor = vec4(1.0, 1.0, 1.0, 1.0);  // White
        }
        """,
    )
    # Create VBO & IBO
    vbo = ctx.buffer(all_vertices3d.astype('f4').tobytes())
    ibo = ctx.buffer(all_indices.astype('i4').tobytes())

    # Create VAO
    vao = ctx.vertex_array(prog, [(vbo, "3f", "in_pos")], ibo)


    # Perspective Projection & Camera
    projection_matrix = Matrix44(projection_matrix)
    view_matrix = Matrix44(view_matrix)
    prog["projection"].write(projection_matrix.astype('f4').tobytes())
    prog["model"].write(view_matrix.astype('f4').tobytes())
    # Render
    ctx.clear(0,0,0)
    vao.render(moderngl.TRIANGLES)
    pixels = fbo.read(components=1, alignment=1)
    image = Image.frombytes("L", (window_width, window_height), pixels).transpose(Image.FLIP_TOP_BOTTOM)
    
    tensor_data = (np.array(image) > 0)
    
    ctx.release()   # close the opengl context

    return tensor_data
    
def render_runway(runway_records, view_matrix, projection_matrix, window_width, window_height):
    def triangulate_line(points):
        no_points = int(points.shape[0] / 2)
        no_segments = no_points - 1
        no_vertices = points.shape[0]
        
        triangles = []
        for i in range(no_segments):
            triangles.append([i, i+1, no_vertices-(i+1)])
            triangles.append([i+1, no_vertices - (i+2), no_vertices - (i+1)])
            
        triangles = np.concatenate(triangles).astype(np.uint32)
        
        return triangles
    
   
    ctx = moderngl.create_context(standalone=True, backend='egl')
    fbo = ctx.framebuffer(color_attachments=[ctx.texture((window_width, window_height), 4)])
    fbo.use()
    
    all_vertices3d = []
    all_indices = []
    offset = 0
    
    for runway_record in runway_records:
        if runway_record.mesh is None:
            # nodes
            p_x, p_y, p_z = runway_record.convert2lines(runway_record.nodes)    
            nodes_xz = np.stack([np.array(p_x),np.array(p_z)],axis=1)
            nodes_xyz = np.stack([np.array(p_x),np.array(p_y),np.array(p_z)],axis=1)
            

            # Concatenate all coordinates into a single array
            all_coords = nodes_xz
            all_coords_xyz = nodes_xyz


            # Triangulate using Earcut
            vertex_count = np.cumsum([nodes_xz.shape[0]])  # Indices for Earcut
            # triangles = earcut.triangulate_float32(all_coords, vertex_count)
            triangles = triangulate_line(nodes_xyz)

            # Convert 2D to 3D by adding Z=0
            # vertices_3d = np.column_stack((all_coords, np.zeros(len(all_coords)))).astype('f4').flatten()
            vertices_3d = all_coords_xyz.astype('f4').flatten()
            runway_record.mesh = {"vertices_3d":vertices_3d, "triangles":triangles}
        else:
            vertices_3d = runway_record.mesh["vertices_3d"]
            triangles = runway_record.mesh["triangles"]
            

        # Offset indices and store data
        all_indices.append(triangles + offset)
        all_vertices3d.append(vertices_3d)

        offset += int(len(vertices_3d)/3)  # Update offset

    # Merge all shapes into one big buffer
    all_vertices3d = np.concatenate(all_vertices3d)
    all_indices = np.concatenate(all_indices)

    # Create Shaders
    prog = ctx.program(
        vertex_shader="""
        #version 330
        in vec3 in_pos;
        uniform mat4 model;
        uniform mat4 projection;
        void main() {
            gl_Position = projection * model * vec4(in_pos, 1.0);
        }
        """,
        fragment_shader="""
        #version 330
        out vec4 fragColor;
        void main() {
            fragColor = vec4(1.0, 1.0, 1.0, 1.0);  // White
        }
        """,
    )
    # Create VBO & IBO
    vbo = ctx.buffer(all_vertices3d.astype('f4').tobytes())
    ibo = ctx.buffer(all_indices.astype('i4').tobytes())

    # Create VAO
    vao = ctx.vertex_array(prog, [(vbo, "3f", "in_pos")], ibo)


    # Perspective Projection & Camera
    projection_matrix = Matrix44(projection_matrix)
    view_matrix = Matrix44(view_matrix)
    prog["projection"].write(projection_matrix.astype('f4').tobytes())
    prog["model"].write(view_matrix.astype('f4').tobytes())
    # Render
    ctx.clear(0,0,0)
    vao.render(moderngl.TRIANGLES)
    pixels = fbo.read(components=1, alignment=1)
    image = Image.frombytes("L", (window_width, window_height), pixels).transpose(Image.FLIP_TOP_BOTTOM)
    
    tensor_data = (np.array(image) > 0)
    
    ctx.release()   # close the opengl context
    
    return tensor_data
    

def render_lines(line_records, line_types, view_matrix, projection_matrix, window_width, window_height):   
    def convertline2polygon(p_x,p_y,p_z,width=0.3):
        def get_corner_points(x1,y1,z1,x2,y2,z2,width):
            #CAREFUL: Open GL coordinate system has y-coordinate going upwards
            X1 = np.array([x1,z1])
            X2 = np.array([x2,z2])
            v = (X2-X1) / np.linalg.norm(X2-X1)
            r1 = X1 + width/2 * np.array([v[1],-v[0]])
            r1 = np.stack([r1[0],y1, r1[1]])
            l1 = X1 + width/2 * np.array([-v[1],v[0]])
            l1 = np.stack([l1[0],y1,l1[1]])
            r2 = X2 + width/2 * np.array([v[1],-v[0]])
            r2 = np.stack([r2[0],y2,r2[1]])
            l2 = X2 + width/2 * np.array([-v[1],v[0]])
            l2 = np.stack([l2[0],y2,l2[1]])
            
            return r1,l1,r2,l2
        
        def get_intersection(x1,z1,x2,z2,x3,z3,x4,z4,y_int):
            #CAREFUL: Open GL coordinate system has y-coordinate going upwards
            t = ((z3-z4)*(x3-x1)+(x4-x3)*(z3-z1))/((x2-x1)*(z3-z4)-(x3-x4)*(z2-z1))
            # u = ((y1-y2)*(x3-x1)+(x2-x1)*(y3-y1))/((x2-x1)*(y3-y4)-(x3-x4)*(y2-y1))
            x_int = x1 + t*(x2-x1)
            z_int = z1 + t*(z2-z1)
            
            return np.array([x_int,y_int,z_int])
            
        left_points = []
        right_points = []
        
        # iterate over all points in line
        if len(p_x) == 2:
            i = 0
            r1,l1,r2,l2 = get_corner_points(p_x[i],p_y[i],p_z[i],p_x[i+1],p_y[i+1],p_z[i+1],width=width)
            right_points.append(r1)
            right_points.append(r2)
            left_points.append(l1)
            left_points.append(l2)
            
        elif len(p_x) == 3:
            i = 0
            r1,l1,r2a,l2a = get_corner_points(p_x[i],p_y[i],p_z[i],p_x[i+1],p_y[i+1],p_z[i+1],width=width)
            r2b,l2b,r3,l3 = get_corner_points(p_x[i+1],p_y[i+1],p_z[i+1],p_x[i+2],p_y[i+2],p_z[i+2],width=width)
            right_points.append(r1)
            right_points.append(get_intersection(r1[0],r1[2],r2a[0],r2a[2],r2b[0],r2b[2],r3[0],r3[2],r2a[1]))
            right_points.append(r3)
            left_points.append(l1)
            left_points.append(get_intersection(l1[0],l1[2],l2a[0],l2a[2],l2b[0],l2b[2],l3[0],l3[2],l2a[1]))
            left_points.append(l3)
            
        elif len(p_x) >= 4:
            for i in range(len(p_x)-2): #there are n-1 segments
                # first segment
                if i ==0:
                    r1,l1,r2a,l2a = get_corner_points(p_x[i],p_y[i],p_z[i],p_x[i+1],p_y[i+1],p_z[i+1],width=width)
                    r2b,l2b,r3,l3 = get_corner_points(p_x[i+1],p_y[i+1],p_z[i+1],p_x[i+2],p_y[i+2],p_z[i+2],width=width)
                    right_points.append(r1)
                    right_points.append(get_intersection(r1[0],r1[2],r2a[0],r2a[2],r2b[0],r2b[2],r3[0],r3[2],r2a[1]))
                    left_points.append(l1)
                    left_points.append(get_intersection(l1[0],l1[2],l2a[0],l2a[2],l2b[0],l2b[2],l3[0],l3[2],l2a[1]))
                    
                # final segments
                elif i == (len(p_x)-3):
                    r1,l1,r2a,l2a = get_corner_points(p_x[i],p_y[i],p_z[i],p_x[i+1],p_y[i+1],p_z[i+1],width=width)
                    r2b,l2b,r3,l3 = get_corner_points(p_x[i+1],p_y[i+1],p_z[i+1],p_x[i+2],p_y[i+2],p_z[i+2],width=width)
                    right_points.append(get_intersection(r1[0],r1[2],r2a[0],r2a[2],r2b[0],r2b[2],r3[0],r3[2],r2a[1]))
                    right_points.append(r3)
                    left_points.append(get_intersection(l1[0],l1[2],l2a[0],l2a[2],l2b[0],l2b[2],l3[0],l3[2],l2a[1]))
                    left_points.append(l3)
                
                # middle segment
                else:
                    r1,l1,r2a,l2a = get_corner_points(p_x[i],p_y[i],p_z[i],p_x[i+1],p_y[i+1],p_z[i+1],width=width)
                    r2b,l2b,r3,l3 = get_corner_points(p_x[i+1],p_y[i+1],p_z[i+1],p_x[i+2],p_y[i+2],p_z[i+2],width=width)
                    right_points.append(get_intersection(r1[0],r1[2],r2a[0],r2a[2],r2b[0],r2b[2],r3[0],r3[2],r2a[1]))
                    left_points.append(get_intersection(l1[0],l1[2],l2a[0],l2a[2],l2b[0],l2b[2],l3[0],l3[2],l2a[1]))
        else:
            raise ValueError("Line segment must be at least two points long.")
        
        left_points = np.stack(left_points,axis=0)
        right_points = np.stack(right_points,axis=0)
        
        return np.concatenate([right_points,left_points[::-1]],axis=0)
        
    def triangulate_line(points):
        no_points = int(points.shape[0] / 2)
        no_segments = no_points - 1
        no_vertices = points.shape[0]
        
        triangles = []
        for i in range(no_segments):
            triangles.append([i, i+1, no_vertices-(i+1)])
            triangles.append([i+1, no_vertices - (i+2), no_vertices - (i+1)])
            
        triangles = np.concatenate(triangles).astype(np.uint32)
        
        return triangles
    
    ctx = moderngl.create_context(standalone=True, backend='egl')

    # ctx = moderngl.create_context(standalone=True)
    fbo = ctx.framebuffer(color_attachments=[ctx.texture((window_width, window_height), 4)])
    fbo.use()
    
    all_vertices3d = []
    all_indices = []
    offset = 0
    
    
    for li,line_record in enumerate(line_records):
        # filter by line type
        if line_record.line_type in line_types:   # 1 this is a yellow taxiway center line
            if line_record.mesh is None:
                # nodes
                p_x, p_y, p_z = line_record.convert2lines(line_record.nodes,n_eval=100)
                nodes_xyz = convertline2polygon(p_x,p_y,p_z, width=LINE_TYPE_WIDTH[line_record.line_type])
                nodes_xz = nodes_xyz[:,[0,2]]

                # Triangulate using Earcut
                vertex_count = np.cumsum([nodes_xz.shape[0]])  # Indices for Earcut
                # shift the nodes for the triangulation to avoid numerical issues.
                # triangles = earcut.triangulate_float32(nodes_xz - np.mean(nodes_xz,axis=0,keepdims=True) , vertex_count)
                triangles = triangulate_line(nodes_xyz)

                # Convert 2D to 3D by adding Z=0
                # vertices_3d = np.column_stack((all_coords, np.zeros(len(all_coords)))).astype('f4').flatten()
                vertices_3d = nodes_xyz.astype('f4').flatten()
                line_record.mesh = {"vertices_3d":vertices_3d, "triangles":triangles}
            else:
                vertices_3d = line_record.mesh["vertices_3d"]
                triangles = line_record.mesh["triangles"]

            # Offset indices and store data
            all_indices.append(triangles + offset)
            all_vertices3d.append(vertices_3d)

            offset += int(len(vertices_3d)/3)  # Update offset
            

    # Merge all shapes into one big buffer
    if len(all_vertices3d) == 0:
        ctx.release()
        return np.zeros((window_height, window_width), dtype=np.bool)   # in case there are no lines of the line type, return an empty mask
    
    all_vertices3d = np.concatenate(all_vertices3d)
    all_indices = np.concatenate(all_indices)

    # Create Shaders
    prog = ctx.program(
        vertex_shader="""
        #version 330
        in vec3 in_pos;
        uniform mat4 model;
        uniform mat4 projection;
        void main() {
            gl_Position = projection * model * vec4(in_pos, 1.0);
        }
        """,
        fragment_shader="""
        #version 330
        out vec4 fragColor;
        void main() {
            fragColor = vec4(1.0, 1.0, 1.0, 1.0);  // White
        }
        """,
    )
    # Create VBO & IBO
    vbo = ctx.buffer(all_vertices3d.astype('f4').tobytes())
    ibo = ctx.buffer(all_indices.astype('i4').tobytes())

    # Create VAO
    vao = ctx.vertex_array(prog, [(vbo, "3f", "in_pos")], ibo)


    # Perspective Projection & Camera
    projection_matrix = Matrix44(projection_matrix)
    view_matrix = Matrix44(view_matrix)
    prog["projection"].write(projection_matrix.astype('f4').tobytes())
    prog["model"].write(view_matrix.astype('f4').tobytes())
    # Render
    ctx.clear(0,0,0)
    vao.render(moderngl.TRIANGLES)
    pixels = fbo.read(components=1, alignment=1)
    image = Image.frombytes("L", (window_width, window_height), pixels).transpose(Image.FLIP_TOP_BOTTOM)
    
    tensor_data = (np.array(image) > 0)
    
    ctx.release()   # close the opengl context
    
    return tensor_data
