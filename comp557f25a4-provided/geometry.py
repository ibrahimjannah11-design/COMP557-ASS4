from helperclasses import Ray, Intersection, Material, changeRayFrame, getRayPoint, changeIntersectFrame

import taichi as ti
import taichi.math as tm

EPSILON = 10 ** (-5)

@ti.dataclass
class Sphere:
    material_id: int
    radius: float
    M: tm.mat4
    M_inv: tm.mat4
    velocity: tm.vec3 #for motionf blur

@ti.func
def intersectSphere(sphere: Sphere, ray: Ray, t_min: float, t_max: float) -> Intersection:
    ''' Ray-sphere intersection  
    Args:
        sphere (Sphere): sphere to intersect with
        ray (Ray): ray in world space
        t_min (float): minimum t value for valid intersection
        t_max (float): maximum t value for valid intersection
    Returns:
        Intersection: intersection data (is_hit, t, normal, point, material)
        
        Note, nominally the intersection will be computed with the sphere
        at the origin with the specified radius.  For a sphere away from 
        the origin, the M and M_inv members of the Sphere class must be used to 
        transform the ray into the sphere's local frame for intersection, and
        likewise used to transform the resulting intersection data back to world space
        (See Objective 4).
    '''

    # for motiojn  blur
    moved_ray = Ray(ray.origin - sphere.velocity * ray.time, ray.direction, ray.time)
    # Added for Objective 4
    ray = changeRayFrame(moved_ray, sphere.M)
    hit = Intersection() # default is no intersection (is_hit = False)

    # Objective 2: Implement ray-sphere intersection

    # To find intersection, solve
    dp = tm.dot(ray.direction, ray.origin)
    dd = tm.dot(ray.direction, ray.direction)
    pp = tm.dot(ray.origin, ray.origin)

    dis = dp*dp - dd*(pp - sphere.radius*sphere.radius)

    if dis >= 0.0:
        sq = tm.sqrt(dis)
        t = (-dp - sq) / dd          # nearer root
        if t < t_min or t > t_max:
            t = (-dp + sq) / dd      # farther root
        if t >= t_min and t <= t_max:
            hit.is_hit = True
            hit.t = t
            hit.position = getRayPoint(ray, t)
            hit.normal = tm.normalize(hit.position)
            hit.mat = sphere.material_id
    
    # Added for Objective 4
    hit = changeIntersectFrame(hit, sphere.M, sphere.M_inv)

    # for motion bnlur
    if hit.is_hit:
        hit.position += sphere.velocity * ray.time

    return hit



@ti.dataclass
class Plane:
    material_id: int    
    normal: tm.vec3         # only plane normal (goes through origin in local space)
    M: tm.mat4              # transformation matrix to world space  
    M_inv: tm.mat4          # inverse transformation matrix to local space  

@ti.func
def intersectPlane(plane: Plane, ray: Ray, t_min: float, t_max: float) -> Intersection:
    ''' Ray-plane intersection
    Args:
        plane (Plane): plane to intersect with
        ray (Ray): ray in world space
        t_min (float): minimum t value for valid intersection
        t_max (float): maximum t value for valid intersection
    Returns:
        Intersection: intersection data (is_hit, t, normal, point, material)
        
        Note, nominally the intersection will be computed with the plane
        at the origin with the specified normal.  For a plane away from 
        the origin, the M and M_inv members of the Plane class must be used to 
        transform the ray into the plane's local frame for intersection, and
        likewise used to transform the resulting intersection data back to world space.

        Note, the plane can have two materials (when two_materials is true) which
        are applied in a checkerboard pattern in the plane's local XZ plane.
    '''
    # Objective 5: Implement ray-plane intersection

    # Added for Objective 4
    ray = changeRayFrame(ray, plane.M)
    hit = Intersection() # default is no intersection (is_hit = False)
        
    if (tm.dot(ray.direction, plane.normal) != 0):    
        
        t = -tm.dot(ray.origin, plane.normal) / tm.dot(ray.direction, plane.normal)
    
        if (t_max>= t and t>=t_min):                    # i.e. intersetcion
            hit.is_hit = True

            hit.t = t
            hit.position = getRayPoint(ray, hit.t)
            hit.normal = plane.normal
            hit.mat = plane.material_id
            hit.texture_coords = tm.vec3(0.5 * hit.position.x, 0.5 * hit.position.z, 0)         # !! Scale the textures (check w TA?)

    # Added for Objective 4
    hit = changeIntersectFrame(hit, plane.M, plane.M_inv)

    return hit


@ti.dataclass
class AABox:
    material_id: int
    minpos: tm.vec3     # lower left corner
    maxpos: tm.vec3     # upper right corner
    M: tm.mat4
    M_inv: tm.mat4

@ti.func
def intersectAABox(aabox: AABox, ray: Ray, t_min: float, t_max: float) -> Intersection:
    # Objective 7: Implement ray-box intersection

    hit = Intersection() # default is no intersection (is_hit = False)
    # Added for Objective 4
    ray = changeRayFrame(ray, aabox.M)

    t_xmin = (aabox.minpos.x - ray.origin.x)/ray.direction.x
    t_ymin = (aabox.minpos.y - ray.origin.y)/ray.direction.y
    t_zmin = (aabox.minpos.z - ray.origin.z)/ray.direction.z


    t_xmax = (aabox.maxpos.x - ray.origin.x)/ray.direction.x
    t_ymax = (aabox.maxpos.y - ray.origin.y)/ray.direction.y
    t_zmax = (aabox.maxpos.z - ray.origin.z)/ray.direction.z

    t_xentry = tm.min(t_xmax, t_xmin)
    t_xexit = tm.max(t_xmax, t_xmin)

    t_yentry = tm.min(t_ymax, t_ymin)
    t_yexit = tm.max(t_ymax, t_ymin)

    t_zentry = tm.min(t_zmax, t_zmin)
    t_zexit = tm.max(t_zmax, t_zmin)

    t_entry = tm.max(t_xentry, t_yentry, t_zentry)
    t_exit = tm.min(t_xexit, t_yexit, t_zexit)

    if (t_exit >= t_entry and t_entry <= t_max and t_entry >= t_min):
        hit.is_hit = True
        hit.t = t_entry
        hit.position = getRayPoint(ray, hit.t)
        hit.mat = aabox.material_id
        if (t_entry == t_xentry):
            if (t_entry == t_xmin):
                hit.normal = tm.vec3(-1.0,0.0,0.0)
            else:
                hit.normal = tm.vec3(1.0,0.0,0.0)
        elif (t_entry == t_yentry):
            if (t_entry == t_ymin):
                hit.normal = tm.vec3(0.0,-1.0,0.0)
            else:
                hit.normal = tm.vec3(0.0,1.0,0.0)
        elif (t_entry == t_zentry):
            if (t_entry == t_zmin):
                hit.normal = tm.vec3(0.0,0.0,-1.0)
            else:
                hit.normal = tm.vec3(0.0,0.0,1.0)

    #added for textures for mirro  r frames
    if hit.is_hit:
        p = hit.position
        if ti.abs(hit.normal.x) > 0.5:
            hit.texture_coords = tm.vec3(p.z * 0.5, p.y * 0.5, 0.0)
        elif ti.abs(hit.normal.y) > 0.5:
            hit.texture_coords = tm.vec3(p.x * 0.5, p.z * 0.5, 0.0)
        else:
            hit.texture_coords = tm.vec3(p.x * 0.5, p.y * 0.5, 0.0)

    # Added for Objective 4
    hit = changeIntersectFrame(hit, aabox.M, aabox.M_inv)

        
            



    return hit


@ti.dataclass
class Mesh:
    material_id: int
    faces_ids_start: ti.i32  # index of the first face in the global face array
    faces_ids_count: ti.i32  # number of faces in this mesh
    bmin: tm.vec3            # for aabb (maybe other bounding stuff if  i have time)
    bmax: tm.vec3            # same comment as above
    M: tm.mat4
    M_inv: tm.mat4

@ti.func
def intersectMesh(mesh: Mesh,                  # data for this mesh (start face and number of faces, etc.)
                  meshes_verts: ti.template(), # all vertices (for all meshes)
                  meshes_faces: ti.template(), # all faces (for all meshes)
                  ray: Ray,
                  t_min: float,
                  t_max: float
) -> Intersection:
    
    out_intersect = Intersection() # default is no intersection (is_hit = False)
    ray = changeRayFrame(ray, mesh.M)

    # Added for AABB
    inv = 1/ray.direction
    bt0 = (mesh.bmin - ray.origin) * inv
    bt1 = (mesh.bmax - ray.origin) * inv
    tn = tm.max(tm.min(bt0,bt1).x,  tm.min(bt0, bt1).y, tm.min(bt0, bt1).z)
    tf = tm.min(tm.max(bt0, bt1).x, tm.max(bt0, bt1).y, tm.max(bt0, bt1).z)


    if tf >= tm.max(tn, t_min) and tn <= t_max:
        # Objective 8: Implement ray-mesh intersection
        ti.loop_config(serialize=True)

        mark = t_max
        for face in range(mesh.faces_ids_start, mesh.faces_ids_start + mesh.faces_ids_count) : 
            # lets first do one triangle

            a = meshes_verts[meshes_faces[face][0]]
            b = meshes_verts[meshes_faces[face][1]]
            c = meshes_verts[meshes_faces[face][2]]

            n = tm.cross((b-a), (c-a))

            if (tm.dot(ray.direction, n) != 0):    
                
                t = tm.dot(a - ray.origin, n) / tm.dot(ray.direction, n)
                x = getRayPoint(ray,t)

                t1 = tm.dot(tm.cross((b-a),(x-a)), n)
                t2 = tm.dot(tm.cross((c-b),(x-b)), n)
                t3 = tm.dot(tm.cross((a-c),(x-c)), n)

                if (t1 > 0 and t2 > 0 and t3 > 0 and t >= t_min and t<= mark):
                    out_intersect.is_hit = True
                    out_intersect.t = t
                    out_intersect.normal = tm.normalize(n)
                    out_intersect.position = x
                    out_intersect.mat = mesh.material_id
                    mark = t

    out_intersect = changeIntersectFrame(out_intersect, mesh.M, mesh.M_inv)
    return out_intersect


# QUadrics !! (make sure this works cuz zz pretty important for scene)

@ti.dataclass
class Quadric:
    material_id: int
    sq: tm.vec3     # coefs of squared coords
    lin: tm.vec3    # coefs of regular coords
    g: float
    ymin: float
    ymax: float
    velocity: tm.vec3
    M: tm.mat4
    M_inv: tm.mat4

@ti.func
def intersectQuadric(quadric: Quadric, ray: Ray, t_min: float, t_max: float) -> Intersection:
    # same logic as intersectSphere

    # for motiojn  blur
    moved_ray = Ray(ray.origin - quadric.velocity * ray.time, ray.direction, ray.time)
    # Added for Objective 4
    ray = changeRayFrame(moved_ray, quadric.M)
    hit = Intersection() # default is no intersection (is_hit = False)

    

    # To find intersection, solve
    dd = tm.dot(quadric.sq * ray.direction, ray.direction)
    dp = tm.dot(quadric.sq * ray.direction, ray.origin) + 0.5 * tm.dot(quadric.lin, ray.direction)
    pp = tm.dot(quadric.sq * ray.origin, ray.origin) + tm.dot(quadric.lin, ray.origin) + quadric.g

    ta = -1.0
    tb = -1.0

    ok = False

    if ti.abs(dd) < 1e-8: #aka  not actuasl quadratic
        if ti.abs(dp) > 1e-8:
            ta = -pp/(2*dp)
            tb = ta
            ok = True
    else:
        dis = dp*dp - dd*pp
        if dis >= 0.0:
            sq = tm.sqrt(dis)
            ta = (-dp - sq) / dd
            tb = (-dp + sq) / dd

            if ta > tb:
                temp = ta
                ta = tb
                tb = temp

            ok = True

    
    if ok == True:
        t = ta          # nearer root
        y = ray.origin.y + t * ray.direction.y 
        if t < t_min or t > t_max or y < quadric.ymin or y > quadric.ymax:
            t = tb     # farther root
            y = ray.origin.y + t * ray.direction.y
        if t >= t_min and t <= t_max and y >= quadric.ymin and y <= quadric.ymax:
            hit.is_hit = True
            hit.t = t
            hit.position = getRayPoint(ray, t)
            hit.normal = tm.normalize(2.0 * quadric.sq * hit.position + quadric.lin)
            hit.mat = quadric.material_id
    
    # Added for Objective 4
    hit = changeIntersectFrame(hit, quadric.M, quadric.M_inv)

    # for motion bnlur
    if hit.is_hit:
        hit.position += quadric.velocity * ray.time

    return hit


