from PIL import Image, ImageEnhance, ImageOps
import cv2
import random
import numpy as np

from skimage.util import random_noise

class Poisson(object):
    def __call__(self, x, y, magnitude):
    
        im_arr = np.asarray(x)
        noise_img = random_noise(im_arr, mode="poisson", clip=True)
        
        return noise_img, y
        

class Equality(object):
    def __call__(self, x, y, magnitude):
        return x, y
        

class Gradient(object):
    def __call__(self, x, y, magnitude):
        kernel = np.ones((5,5),np.uint8)
        
        img_blur = cv2.medianBlur(x,magnitude)
        grad = cv2.morphologyEx(img_blur, cv2.MORPH_GRADIENT, kernel)
        
        return grad, y
        
class Blur(object):
    def __call__(self, x, y, magnitude):
        #mag : 0
  
        blur = cv2.blur(x,(15,15))
        return blur, y

class GaussianBlur(object):
    def __call__(self, x, y, magnitude):
        
        gaussian_blur = cv2.GaussianBlur(x, (3,3), 0) 
        
        return gaussian_blur, y
        
class Median_blur(object):
    def __call__(self, x, y, magnitude):
        # (1 à 5)
        median_blur = cv2.medianBlur(x,magnitude)
        
        return median_blur, y
        
class Opening(object):
    def __call__(self, x, y, magnitude):
    	#mag : 0
        kernel = np.ones((15,15),np.uint8)
        opening = cv2.morphologyEx(x, cv2.MORPH_OPEN, kernel)
                
        return opening, y
        
class Closing(object):
    def __call__(self, x, y, magnitude):
    	#mag : 0
        kernel = np.ones((5,5),np.uint8)
        closing = cv2.morphologyEx(x, cv2.MORPH_CLOSE, kernel)
        
        return closing, y
        
class Laplacian(object):
    def __call__(self, x, y, magnitude):
    	#mag : 0
    	# erreur car image lu avec plt
    	#pas utile et bruite trop les images on remplace par bruit de poisson
    	gaussian = cv2.GaussianBlur(x, (3,3), 0) 
    	laplacian = cv2.Laplacian(gaussian,cv2.CV_64F)
    	return laplacian, y      
             
        
class Erosion(object):
    def __call__(self, x, y, magnitude):
    	#mag : 0
        kernel = np.ones((5,5),np.uint8)
        erosion1 = cv2.erode(x, kernel, iterations = 1)
        
        return erosion1, y 
        
class Dilatation(object):
    def __call__(self, x, y, magnitude):
    	#mag : 0
        kernel = np.ones((5,5),np.uint8)
        dilation1 = cv2.dilate(x, kernel, iterations = 1)
        
        return dilation1, y 

class Dst(object): #smooth
    def __call__(self, x, y, magnitude):
    	#mag : 0
        #kernel2D = 1.5*np.ones((5,5),np.float32)/25
        kernel2D = 1*np.ones((5,5),np.float32)/25
        dst = cv2.filter2D(x,-1,kernel2D)
        return dst, y
