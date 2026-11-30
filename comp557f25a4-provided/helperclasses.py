import taichi as ti
import taichi.math as tm

@ti.dataclass
class Ray:
    origin: tm.vec3
    direction: tm.vec3
    time: float     #for motiojn blur

@ti.func
def getRayDistance(ray: Ray, point: tm.vec3) -> float:
    return tm.length(point - ray.origin)

@ti.func
def getRayPoint(ray: Ray, t: float) -> tm.vec3:
    return ray.origin + ray.direction * t

@ti.func
def changeRayFrame(ray: Ray, M: tm.mat4) -> Ray:
    # Objective 4: Ray and Geometry Transformations

    origin = tm.inverse(M) @ tm.vec4(ray.origin,1.0)  
    direction = tm.inverse(M) @ tm.vec4(ray.direction,0.0)  

    ray = Ray(origin.xyz, direction.xyz, ray.time)
    



    return ray # change this placeholder to return a transformed ray


@ti.dataclass
class Material:
    texture_id: int     # texture ID, -1 if no texture
    diffuse: tm.vec3    # kd diffuse coefficient, modulates texture if texture present
    specular: tm.vec3    # ks specular coefficient
    shininess: float    # specular exponent
    reflectivity: float # this is for the mirror reflection 
    transparency: float  #for refraction
    ior: float           # index of refraction
    bump_scale: float    # for perlin  noise
    bump_freq: float     # for perlin noise also



@ti.dataclass
class Light:
    ltype: int       # type is either 0 for "directional" or 1 for "point" or 2 for "area"
    colour: tm.vec3   # colour and intensity of the light
    vector: tm.vec3    # position, or normalized direction towards light, depending on the light type
    attenuation: tm.vec3   # attenuation coeffs [quadratic, linear, constant] for point lights
    radius: float          # for area light

@ti.dataclass 
class Intersection: # All fields will be set to zero on creation, otherwise specified in this order on construction
    is_hit: bool
    t: float
    normal: tm.vec3
    position: tm.vec3
    mat: int
    texture_coords: tm.vec3  # could be 2D (first 2 coords) or 3d texture coordinates 

@ti.func
def changeIntersectFrame(intersect: Intersection, M: tm.mat4, M_inv: tm.mat4) -> Intersection:

    # Objective 4: Ray and Geometry Transformations
    if (intersect.is_hit == True):

        intersect.normal = tm.normalize((M_inv.transpose() @ tm.vec4(intersect.normal, 0.0)).xyz)
        intersect.position = (M @ tm.vec4(intersect.position, 1.0)).xyz

        



    return intersect # change this placeholder to return a transformed intersectionObjective


@ti.func
def perlinNoise(p: tm.vec3) -> float:
    # ty youtube for explaining thislol

    # First, get grid cell
    i = tm.floor(p)
    f = p-i

    # Next, smooth curve

    sx = quintic(f.x)
    sy = quintic(f.y)
    sz = quintic(f.z)

    #Random gradeints w hashing
    #woiw get ready for alot of lines of copypasted cuntions
    offset = tm.vec3(1.0, 0.0, 0.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n100 = tm.dot(grad, dist)

    offset = tm.vec3(1.0, 1.0, 0.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n110 = tm.dot(grad, dist)

    offset = tm.vec3(1.0, 0.0, 1.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n101 = tm.dot(grad, dist)

    offset = tm.vec3(0.0, 0.0, 0.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n000 = tm.dot(grad, dist)

    offset = tm.vec3(0.0, 1.0, 0.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n010 = tm.dot(grad, dist)

    offset = tm.vec3(0.0, 0.0, 1.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n001 = tm.dot(grad, dist)

    offset = tm.vec3(0.0, 1.0, 1.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n011 = tm.dot(grad, dist)

    offset = tm.vec3(1.0, 1.0, 1.0)
    grad = myhash(i + offset)       
    dist = f - offset               
    n111 = tm.dot(grad, dist)


    # now blending!
    x00 = tm.mix(n000, n100, sx)
    x01 = tm.mix(n001, n101, sx)
    x10 = tm.mix(n010, n110, sx)
    x11 = tm.mix(n011, n111, sx)

    y0 = tm.mix(x00, x10, sy)
    y1 = tm.mix(x01, x11, sy)

    return tm.mix(y0,y1,sz)
    
@ti.func
def noiseGradient(p:tm.vec3) -> tm.vec3:
    
    ex = perlinNoise(p + tm.vec3(0.01 , 0 , 0)) - perlinNoise(p - tm.vec3(0.01 , 0 , 0))
    ey = perlinNoise(p + tm.vec3(0, 0.01 , 0)) - perlinNoise(p - tm.vec3(0 , 0.01, 0))
    ez = perlinNoise(p + tm.vec3(0, 0, 0.01)) - perlinNoise(p - tm.vec3(0 , 0 , 0.01))

    return tm.vec3(ex,ey,ez) / 0.02


@ti.func
def quintic(t: float) -> float:
    return 6*tm.pow(t,5) - 15*tm.pow(t,4) + 10*tm.pow(t,3)

@ti.func
def myhash(c:tm.vec3)->tm.vec3:
    # i dont wanna do the trig version cuz i lowk dont get it
    #ill just use 3 large primes  (courtesy of bigprimes.org)

    vx = ti.cast(c.x, ti.i32)
    vy = ti.cast(c.y, ti.i32)
    vz = ti.cast(c.z, ti.i32)

    n = (vx*55889) ^ (vy * 45061) ^ (vz * 72797)

    nx = scramble(n)
    ny = scramble(n+1)
    nz = scramble(n+2)


    return tm.normalize(tm.vec3(nx,ny,nz) + 1e-6) #to avoid 0 vectores

@ti.func 
def scramble(n:int) -> float:
    # bitwise shift and xor to scarmble
    n = (n<<13) ^ n 
    n = (n * (n * n * 26053 + 76777) + 71821) & 0x7fffffff

    #scale back to -1 1
    return  1.0 - ti.cast(n, ti.f32)/1073741824.0
    




