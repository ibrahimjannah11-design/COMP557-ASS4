import geometry as geom
from helperclasses import Ray, Intersection, Light, Material, noiseGradient
from camera import Camera

import numpy as np

import taichi as ti
import taichi.math as tm

shadow_epsilon = 10**(-2)


MAX_BOUNCES = 6         #defined for mirror reflection (may change value)

@ti.data_oriented
class Scene:
    def __init__( self ):
        ## Allocate empty fields with default sizes    
        # Taichi does not accept a zero-length field, so we create a field of size at least one if the list is empty.
        # Moreover, different sized fields will cause recompilation when used in kernels, so minimums are set to try
        # to ensure kernel reuse.  Finally, the count fields to track the number of objects must be put into fields
        # to hide the value from the hash used for compilation caching. 
        
        self.nb_spheres = ti.field(dtype=int, shape=())        
        self.spheres = geom.Sphere.field(shape=(10))
        self.nb_quadrics = ti.field(dtype=int, shape=())        
        self.quadrics = geom.Quadric.field(shape=(10))
        self.nb_planes = ti.field(dtype=int, shape=())
        self.planes = geom.Plane.field(shape=(1))
        self.nb_aaboxes = ti.field(dtype=int, shape=())
        self.aaboxes = geom.AABox.field(shape=(30))
        self.nb_meshes = ti.field(dtype=int, shape=())
        self.meshes = geom.Mesh.field(shape=(5))
        self.nb_lights = ti.field(dtype=int, shape=())
        self.lights = Light.field(shape=(5))
        self.meshes_verts = ti.Vector.field(3, shape=(10000), dtype=float)
        self.meshes_faces = ti.Vector.field(3, shape=(10000), dtype=int)

        self.iter_counter = ti.field(dtype=float, shape=())

        # Sizes ideally should match exactly the numpy stuff we plan to load in.
        self.texture_data = ti.Vector.field(3, dtype=ti.f32, shape=(1,256,256))
        self.texture_sizes = ti.field(ti.i32, shape=(1,2)) # could be a vector field instead

        self.env_data = ti.Vector.field(3, dtype=ti.f32, shape=(1,256,256))
        self.env_sizes = ti.field(ti.i32, shape=(1,2)) # could be a vector field instead
        self.env_id = ti.field(dtype=int, shape=())
    
        
        self.material_field = Material.field(shape=(20))

        self.image = ti.Vector.field( n=3, dtype=float, shape=(512, 700) )



    def load(
            self,
            camera: Camera,
            ambient: tm.vec3,
            texture_data: np.array, # NxWxHx3
            texture_sizes: np.array,
            env_data: np.array,
            env_sizes: np.array,
            env_id: int,
            materials,
            objects,
            lights,
            meshes_verts: np.array,
            meshes_faces: np.array,
    ):
        self.camera = camera
        self.ambient = ambient  # ambient lighting
        self.env_id[None] = env_id
        
        print("Texture data shape:", texture_data.shape, "field shape:", self.texture_data.shape)

        if self.texture_data.shape[2] != texture_data.shape[2] or self.texture_data.shape[1] != texture_data.shape[1] or self.texture_data.shape[0] < texture_data.shape[0]:
            print("Warning: reallocating texture_data field to match loaded textures")
            self.texture_data = ti.Vector.field(3, dtype=ti.f32, shape=(texture_data.shape[0], texture_data.shape[1], texture_data.shape[2]))
        print("Texture data shape:", texture_data.shape, "field shape:", self.texture_data.shape)
        self.texture_data.from_numpy(texture_data)

        print("now doing texture sizes")
        if self.texture_sizes.shape[0] != texture_sizes.shape[0]:
            print("Warning: reallocating texture_sizes field to match loaded number of textures")
            self.texture_sizes = ti.field(ti.i32, shape=texture_sizes.shape)
        self.texture_sizes.from_numpy(texture_sizes)

        print("Env data shape:", env_data.shape, "field shape:", self.env_data.shape)

        if self.env_data.shape[2] != env_data.shape[2] or self.env_data.shape[1] != env_data.shape[1] or self.env_data.shape[0] < env_data.shape[0]:
            print("Warning: reallocating env_data field to match loaded environments")
            self.env_data = ti.Vector.field(3, dtype=ti.f32, shape=(env_data.shape[0], env_data.shape[1], env_data.shape[2]))
        print("Environemnt data shape:", env_data.shape, "field shape:", self.env_data.shape)
        self.env_data.from_numpy(env_data)

        print("now doing env sizes")
        if self.env_sizes.shape[0] != env_sizes.shape[0]:
            print("Warning: reallocating env_sizes field to match loaded number of environments")
            self.env_sizes = ti.field(ti.i32, shape=env_sizes.shape)
        self.env_sizes.from_numpy(env_sizes)

        print("Doing materials")
        if len(materials) > self.material_field.shape[0]:
            print("Warning: reallocating material_field to larger size")
            self.material_field = Material.field(shape=(len(materials)))
        for i,m in enumerate(materials): self.material_field[i] = m

        self.nb_spheres[None] = len(objects["sphere"])        
        if self.nb_spheres[None] > self.spheres.shape[0]:
            print("Warning: reallocating spheres field to larger size")
            self.spheres = geom.Sphere.field(shape=(self.nb_spheres[None]))
        for i,s in enumerate(objects["sphere"]): self.spheres[i] = s

        self.nb_quadrics[None] = len(objects["quadric"])        
        if self.nb_quadrics[None] > self.quadrics.shape[0]:
            print("Warning: reallocating quadrics field to larger size")
            self.quadrics = geom.Quadric.field(shape=(self.nb_quadrics[None]))
        for i,s in enumerate(objects["quadric"]): self.quadrics[i] = s
        
        self.nb_planes[None] = len(objects["plane"])
        if self.nb_planes[None] > self.planes.shape[0]:
            print("Warning: reallocating planes field to larger size")
            self.planes = geom.Plane.field(shape=(self.nb_planes[None]))
        for i,p in enumerate(objects["plane"]): self.planes[i] = p

        self.nb_aaboxes[None] = len(objects["box"])
        if self.nb_aaboxes[None] > self.aaboxes.shape[0]:
            print("Warning: reallocating aaboxes field to larger size")
            self.aaboxes = geom.AABox.field(shape=(self.nb_aaboxes[None]))
        for i,a in enumerate(objects["box"]): self.aaboxes[i] = a

        self.nb_meshes[None] = len(objects["mesh"])
        if self.nb_meshes[None] > self.meshes.shape[0]:
            print("Warning: reallocating meshes field to larger size")
            self.meshes = geom.Mesh.field(shape=(self.nb_meshes[None]))
        for i,m in enumerate(objects["mesh"]): self.meshes[i] = m

        print("done with geometry")     

        self.nb_lights[None] = len(lights)
        self.lights = Light.field(shape=max(5, self.nb_lights[None]))
        if self.nb_lights[None] > self.lights.shape[0]:
            print("Warning: reallocating lights field to larger size")
            self.lights = Light.field(shape=(self.nb_lights[None]))
        # TODO: Does this work?  it seems preferable to the for enumerate loop
        #self.lights.copy_from(lights)
        for i,l in enumerate(lights): self.lights[i] = l

        print("done with lights")

        # TODO: should check that the fields are actually big enough!
        if (self.meshes_verts.shape[0] != meshes_verts.shape[0]) and meshes_verts.shape[0] > 0:
            print("Warning: reallocating meshes_verts field to larger size")
            self.meshes_verts = ti.Vector.field(3, shape=(meshes_verts.shape[0]), dtype=float)
        if (self.meshes_faces.shape[0] != meshes_faces.shape[0]) and meshes_faces.shape[0] > 0:
            print("Warning: reallocating meshes_faces field to larger size")
            self.meshes_faces = ti.Vector.field(3, shape=(meshes_faces.shape[0]), dtype=int)
        if meshes_verts.shape[0] > 0: # only copy if there actually are meshes!
            self.meshes_verts.from_numpy(meshes_verts)
            self.meshes_faces.from_numpy(meshes_faces)

        if self.image.shape[0] != self.camera.width or self.image.shape[1] != self.camera.height:
            print("Warning: reallocating image field to match camera dimensions")
            self.image = ti.Vector.field( n=3, dtype=float, shape=(self.camera.width, self.camera.height) )

        self.iter_counter[None] = 0.0

        print("Scene loaded into Scene object.")

    @ti.kernel
    def render( self ):         
        self.iter_counter[None] += 1.0
        for x,y in ti.ndrange(self.camera.width, self.camera.height):
            if (y == x) and x%10 == 0: print(".",end='')
            ray = self.camera.create_ray( x, y )
            intersect = self.intersect_scene(ray, 0, float('inf'))
            sample_colour = tm.vec3(0, 0, 0) 
    
            if self.env_id[None] >= 0:
                sample_colour = self.getEnvColour(self.env_id[None], ray.direction) # background colour
            if intersect.is_hit:
                sample_colour = self.compute_shading(intersect, ray)
                # Objectivbe 2
                #sample_colour = tm.vec3(1,1,1) #white
            self.image[x,y] += (sample_colour - self.image[x,y]) / self.iter_counter[None] 
        print() # end of line after one dot per 10 rows


    @ti.func
    def intersect_scene(self, ray: Ray, t_min: float, t_max: float) -> Intersection:
        best = Intersection() # default is no intersection (is_hit = False)        
        ti.loop_config(serialize=True) 
        for i in range(self.nb_spheres[None]):
            hit = geom.intersectSphere(self.spheres[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t # keep best hit only
        ti.loop_config(serialize=True) 
        for i in range(self.nb_quadrics[None]):
            hit = geom.intersectQuadric(self.quadrics[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t # keep best hit only
        ti.loop_config(serialize=True) 
        for i in range(self.nb_planes[None]):
            hit = geom.intersectPlane(self.planes[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t                
        ti.loop_config(serialize=True) 
        for i in range(self.nb_aaboxes[None]):
            hit = geom.intersectAABox(self.aaboxes[i], ray, t_min, t_max )
            if hit.is_hit: best = hit; t_max = hit.t
        ti.loop_config(serialize=True) 
        for i in range(self.nb_meshes[None]):
            hit = geom.intersectMesh(self.meshes[i], self.meshes_verts, self.meshes_faces, ray, t_min, t_max)
            if hit.is_hit: best = hit; t_max = hit.t
        return best


    # @ti.func        # Objective 9: Reworked to include mirror reflection
    # def compute_shading(self, intersect: Intersection, ray: Ray) -> tm.vec3:
    #     sample_colour = tm.vec3(0, 0, 0)

    #     material = self.material_field[intersect.mat]

    #     kd = material.diffuse
    #     if material.texture_id != -1:
    #         u = intersect.texture_coords.x
    #         v = intersect.texture_coords.y
    #         kd *= self.getTextureColour( material.texture_id, u, v )

    #     # Ambient shading
    #     sample_colour += self.ambient * kd

    #     intersect.normal = tm.normalize(intersect.normal)

    #     ti.loop_config(serialize=True) 
    #     for l in range(self.nb_lights[None]):
            
    #         # Objective 3: Implement diffuse and specular shading
    #         # and
    #         # Objective 6: Implement shadow rays
    #         I = tm.vec3(0.0)
    #         L = tm.vec3(0.0)
    #         t_max = -tm.inf

    #         # Firstm, lets distinguish point lights from directional:
    #         light = self.lights[l]

            

    #         if (light.ltype == 0):       # Aka directional
    #             L = light.vector
    #             I = self.lights[l].colour
    #             t_max = tm.inf
    #         else:                       # Aka point
    #             L = tm.normalize(light.vector - intersect.position)
    #             a = light.attenuation.x
    #             b = light.attenuation.y
    #             c = light.attenuation.z

    #             dist = light.vector - intersect.position
    #             d = tm.length(dist)

    #             I = self.lights[l].colour / (a*d*d + b*d + c)
    #             t_max = d
    #         # Lambertian and blinn-phong

    #         # Lambertain diffuse shading

    #         shadow = Ray(intersect.position, L)

    #         #I = self.lights[l].colour
    #         n = intersect.normal

    #         # Just to keep w same notation as slides

    #         if (self.intersect_scene(shadow, shadow_epsilon, t_max).is_hit == False):
    #             Ld = kd * I * tm.max(0.0, tm.dot(n, L))
    #             sample_colour += Ld

    #             # Blinn Phong specular shading
    #             if (tm.dot(n, L) > 0.0):          # To make sure surface is facing light
    #                 V = tm.normalize(-ray.direction)
    #                 h = tm.normalize(V + L)
    #                 ks = material.specular
    #                 p = material.shininess
    #                 Ls = ks * I * tm.max(0.0, tm.dot(n,h))**p
    #                 sample_colour += Ls

    #     # Mirror reflection
    #     weight = 0

    #     if material.reflectivity != 0:
    #         km = material.reflectivity
    #         V = tm.normalize(-ray.direction)
    #         r = 2*tm.dot(n,V) * n - V
    #         reflect_ray = Ray(intersect.position, r)
    #         intersect_mirror = self.intersect_scene(reflect_ray, shadow_epsilon, tm.inf)
    #         if intersect_mirror.is_hit == True:        # t_min != 0, otherwise it would intersect with its own surface
    #             colour = self.compute_shading(intersect_mirror,reflect_ray)
    #             Lm = colour * km
    #             weight*=km
    #             sample_colour+= Lm
    

    #     return sample_colour

    @ti.func        # Objective 9: Reworked to include mirror reflection
    def compute_shading(self, intersect: Intersection, ray: Ray) -> tm.vec3:
        
        # Mirror reflection
        sample_colour= tm.vec3(0, 0, 0)
        weight = 1.0
        reflect_ray = ray
        intersect_mirror = intersect
        eta = 1.0
        k = 0.0
        d = tm.vec3(0,0,0)
        t = tm.vec3(0,0,0)
        V = tm.vec3(0,0,0)
        factor =  1.0


        for b in range(MAX_BOUNCES):
            
            if weight > 0.0:
                intersect_mirror = self.applyBump(intersect_mirror)
                material = self.material_field[intersect_mirror.mat]

                n = tm.normalize(intersect_mirror.normal)
                shade_hit = intersect_mirror    #used only here (hence shallow cpoy)
                if (tm.dot(reflect_ray.direction, n) > 0):
                    shade_hit.normal = -n
                local = self.local_shading(shade_hit, reflect_ray)

                if (material.transparency != 0):
                    local *= (1-material.transparency)

                sample_colour += local * weight

                # refraction
                
                if (material.transparency != 0):
                    

                    # since im using ref
                    if (tm.dot(reflect_ray.direction, n) > 0):
                        eta = material.ior
                        n = -n
                    else:
                        eta = 1/material.ior

                    d = tm.normalize(reflect_ray.direction)
                    cosi = tm.max(-tm.dot(n,d),0.0)
                    k = 1 - eta * eta * (1- cosi*cosi)

                    # Fresnel !! (for glass)
                    R0 = tm.pow((1 - material.ior) / (1+material.ior), 2)
                    

                    R = R0 + (1-R0)*tm.pow((1-cosi), 5)
                    
                
                    if (k>=  0):
                        t = eta * d + ( eta * cosi - tm.sqrt(k)) * n 
                        factor = material.transparency
                        

                    else: 
                        V = -d
                        t = 2 * (tm.dot(n,V)) * n - V
                        factor = 1.0

                    reflect_ray = Ray(intersect_mirror.position, t, ray.time)

                    intersect_mirror = self.intersect_scene(reflect_ray, shadow_epsilon, tm.inf)
                    
                    weight*=factor 
                    if intersect_mirror.is_hit == False:        
                         
                        if self.env_id[None] >= 0:           
                            sky_color = self.getEnvColour(self.env_id[None], reflect_ray.direction)
                            sample_colour+= sky_color*weight
                        weight = 0.0
    
                    
                    


                elif material.reflectivity != 0:
                    n = tm.normalize(intersect_mirror.normal)
                    V = tm.normalize(-reflect_ray.direction)
                    r = 2*tm.dot(n,V) * n - V


                    d = tm.normalize(reflect_ray.direction)

                    if (tm.dot(reflect_ray.direction, n) > 0):
                        n = -n
                   
                    cosi = -tm.dot(n,d)

                    # Fresnel !! (for mirror)
                    km = material.reflectivity 

                    R = km + (1-km)*tm.pow((1-cosi), 5)

                    reflect_ray = Ray(intersect_mirror.position, r, ray.time)
                
                    intersect_mirror = self.intersect_scene(reflect_ray, shadow_epsilon, tm.inf)



                    weight*=R  #if looks weird, try w 1-km !!
                    if intersect_mirror.is_hit == False:        
                        if self.env_id[None] >= 0:
                            sky_color = self.getEnvColour(self.env_id[None], reflect_ray.direction)
                            sample_colour+= sky_color*weight
                        weight = 0.0

                    
                else:               #case if no relfection
                    weight = 0.0

                
    

        return sample_colour
    

    # Helper funct for mirror
    @ti.func
    def local_shading(self, intersect: Intersection, ray: Ray) -> tm.vec3:
        sample_colour = tm.vec3(0, 0, 0)

        material = self.material_field[intersect.mat]

        kd = material.diffuse
        if material.texture_id != -1:
            u = intersect.texture_coords.x
            v = intersect.texture_coords.y
            kd *= self.getTextureColour( material.texture_id, u, v )

        # Ambient shading
        sample_colour += self.ambient * kd

        intersect.normal = tm.normalize(intersect.normal)

        ti.loop_config(serialize=True) 
        for l in range(self.nb_lights[None]):
            
            # Objective 3: Implement diffuse and specular shading
            # and
            # Objective 6: Implement shadow rays
            I = tm.vec3(0.0)
            L = tm.vec3(0.0)
            t_max = -tm.inf

            # Firstm, lets distinguish point lights from directional:
            light = self.lights[l]

            

            if (light.ltype == 0):       # Aka directional
                L = light.vector
                I = self.lights[l].colour
                t_max = tm.inf
            elif (light.ltype == 1):                       # Aka point
                L = tm.normalize(light.vector - intersect.position)
                a = light.attenuation.x
                b = light.attenuation.y
                c = light.attenuation.z

                dist = light.vector - intersect.position
                d = tm.length(dist)

                I = self.lights[l].colour / (a*d*d + b*d + c)
                t_max = d

            elif (light.ltype == 2):                        # akak area
                offset = tm.vec3(ti.random(), ti.random(), ti.random())
                offset = 2*offset - 1
                offset *= light.radius
                while (tm.length(offset) > light.radius):
                    offset = tm.vec3(ti.random(), ti.random(), ti.random())
                    offset = 2*offset - 1
                    offset *= light.radius

                pl = offset + light.vector

                L = tm.normalize(pl - intersect.position)
                a = light.attenuation.x
                b = light.attenuation.y
                c = light.attenuation.z

                dist = pl - intersect.position
                d = tm.length(dist)

                I = self.lights[l].colour / (a*d*d + b*d + c)
                t_max = d

            # Lambertian and blinn-phong

            # Lambertain diffuse shading

            shadow = Ray(intersect.position, L, ray.time)

            #I = self.lights[l].colour
            n = intersect.normal

            # Just to keep w same notation as slides

            if (self.intersect_scene(shadow, shadow_epsilon, t_max).is_hit == False):
                Ld = kd * I * tm.max(0.0, tm.dot(n, L))
                sample_colour += Ld

                # Blinn Phong specular shading
                if (tm.dot(n, L) > 0.0):          # To make sure surface is facing light
                    V = tm.normalize(-ray.direction)
                    h = tm.normalize(V + L)
                    ks = material.specular
                    p = material.shininess
                    Ls = ks * I * tm.max(0.0, tm.dot(n,h))**p
                    sample_colour += Ls

        
        return sample_colour
    

    @ti.func
    def getTextureColour( self, texture_id: int, u: float, v: float ) -> tm.vec3:
        tex_width = self.texture_sizes[texture_id, 0]
        tex_height = self.texture_sizes[texture_id, 1]
        u = u - tm.floor(u) # wrap!
        v = v - tm.floor(v)
        x = ti.cast(u * tex_width, ti.i32) % tex_width
        y = ti.cast(v * tex_height, ti.i32) % tex_height
        return self.texture_data[texture_id,y,x] # or is it x,y?  
    

    @ti.func
    def getEnvColour( self, env_id: int, dir: tm.vec3) -> tm.vec3:
        env_width = self.env_sizes[env_id, 0]
        env_height = self.env_sizes[env_id, 1]
       
        dir = tm.normalize(dir)
    
        phi = tm.atan2(dir.z, dir.x)
        theta = tm.asin(dir.y)

        u = (phi + tm.pi)/ (2*tm.pi)
        v = (theta + tm.pi/2)/tm.pi

        #if texture is upside down, do 
        # it was!!
        v = 1- v
       
        x = ti.cast(u * env_width, ti.i32) % env_width
        y = ti.cast(v * env_height, ti.i32) % env_height

        return self.env_data[env_id,y,x] # or is it x,y?  
    
    @ti.func
    def applyBump(self, intersection: Intersection) -> Intersection:
        if intersection.is_hit:
            m = self.material_field[intersection.mat]
            if m.bump_scale != 0.0:
                n = tm.normalize(intersection.normal)
                g = noiseGradient(intersection.position * m.bump_freq)
                g = g - tm.dot(g, n) * n
                intersection.normal = tm.normalize(n - m.bump_scale * g)

        return intersection
    