"""Prepare the Blender 4.5 AgX LUT using OpenColorIO."""
import numpy as np, response
N=97
coord=np.exp2(np.linspace(-15,8,N,dtype='f4'))
b,g,r=np.meshgrid(coord,coord,coord,indexing='ij')
c=np.stack((r,g,b),axis=3)
response.agx('AgX - Medium High Contrast').applyRGB(c.reshape(-1,3))
rgba=np.ones((N,N,N,4),'f4')
rgba[:,:,:,:3]=c
rgba.astype('f2').tofile('assets/AgX.bin')
