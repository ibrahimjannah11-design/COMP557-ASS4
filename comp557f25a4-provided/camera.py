
from helperclasses import Ray
import taichi as ti
from pyglm import glm
import taichi.math as tm

import math

@ti.data_oriented
class Camera:
	def __init__(self, width, height, eye_position:glm.vec3, lookat:glm.vec3, up:glm.vec3, fovy, jitter:bool=False, samples:int=1, focus_dist=None, aperture=0.0) -> None:
		'''	Initialize the camera with given parameters.
		Args:
			width (int): width of the image in pixels
			height (int): height of the image in pixels
			eye_position (glm.vec3): position of the camera in world space
			lookat (glm.vec3): point the camera is looking at
			up (glm.vec3): up direction for the camera
			fovy (float): vertical field of view in degrees
			jitter (bool): whether to apply jittering within the pixel for anti-aliasing
			samples (int): number of samples per pixel for anti-aliasing
			focus_dist (float): focus distance of the camera
			aperture (float): lens radius
		Returns:
			None

			Note that while glm types are provided to construct the class, the 
			member variables must be of taich tm.vec3 types so that they used 
			in the create_ray Taichi function.  
		'''
		self.width = width
		self.height = height		
		self.distance_to_plane = 1.0
		self.jitter = jitter
		self.samples = samples

		# Added for dof

		if focus_dist is None:
			focus_dist = glm.length(lookat - eye_position)
		self.focus_dist = focus_dist
		self.aperture = aperture

		# Added these for ,motin blur

		self.t0 = ti.field(dtype=float, shape=())
		self.shutter = ti.field(dtype=float, shape=())
		self.t0[None] = 0.0
		self.shutter[None] = 1.0  

		# Objective 1: Compute camera frame basis vectors, and top bottom left right for ray generation
		

		# Compute proper values below!

		# Camera frame (look down -w)
		w = glm.normalize(eye_position - lookat)
		u = glm.normalize(glm.cross(up, w))
		v = glm.cross(w,u)

		aspect = width / height
		self.top = self.distance_to_plane * math.tan(math.radians(fovy) / 2.0)
		self.bottom = - self.top
		self.left = - (self.top * aspect)
		self.right = - self.left
		self.u = tm.vec3(u.x,u.y,u.z)			
		self.v = tm.vec3(v.x,v.y,v.z)
		self.w = tm.vec3(w.x,w.y,w.z)
		self.eye_position = tm.vec3(eye_position.x, eye_position.y, eye_position.z)



	@ti.func
	def create_ray(self, x, y) -> Ray:
		''' Create a ray going through pixel (x,y) in image space 
		Args:
			x (int): pixel x coordinate
			y (int): pixel y coordinate
		Returns:
			Ray: generated ray from camera through pixel

			If jitter is True, the ray should not go through the exact center of the
			pixel, but instead be through a random point (uniform) inthe pixel area.
		'''

		
		# Objective 1: Generate ray from camera through pixel (col, row) with jittering

		# If no jittering, set to 0.5
		dx = 0.5
		dy = 0.5

		if (self.jitter):
			dx = ti.random()
			dy = ti.random()
		
		
		# get px py using pixel-to-plane mapping
		px = self.left + (self.right - self.left) * (x + dx) / self.width
		py = self.bottom + (self.top - self.bottom) * (y + dy) / self.height

		dir = tm.normalize((px * self.u) + (py * self.v) + (-1 * self.w))	#since we look down w


		focal= self.eye_position + dir * (self.focus_dist / tm.dot(dir, -self.w))
		
		# wow throwback to a2
		origin = self.eye_position
		if (self.aperture > 0.0):
			t_focus = self.focus_dist / tm.dot(dir, -self.w)
			focal_point = self.eye_position + dir * t_focus

			r = self.aperture * tm.sqrt(ti.random())
			theta = 2.0 * tm.pi * ti.random()
			origin = self.eye_position + self.u * (r * tm.cos(theta)) + self.v * (r * tm.sin(theta))

			dir = tm.normalize(focal_point - origin)



		time = self.t0[None] + self.shutter[None] * ti.random()
		return Ray(origin, dir, time )  
