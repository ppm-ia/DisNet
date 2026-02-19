from PIL import Image, ImageEnhance, ImageOps
import random
import cv2
import numpy as np

class Equality(object): # it's working !
    def __call__(self, x, y, magnitude):
        return x, y
    
class Rescale(object): # it's working !
    def __call__(self, x, y, magnitude):
  
        scale = magnitude
        s = x.shape
        scale *= 0.25
        
        y_crop = y.pad(top = int(scale * s[0]), right = int(s[0] * (1 - scale)), bottom = int(scale * s[1]), left=int(s[1] * (1 - scale)))
        crop_y = y_crop.resize((s[0],s[1]), interpolation='nearest')   
             
        crop_x = x[int(scale * s[0]):int(s[0] * (1 - scale)), int(scale * s[1]): int(s[1] * (1 - scale))]
        
        return cv2.resize(crop_x, (s[0],s[1]), interpolation = cv2.INTER_CUBIC), crop_y 

    
class Cutout(object): # it's working !

    def __call__(self, x, y, magnitude=0.5):
        """Apply cutout to pil_img at the specified magnitude."""
        size_x = x.shape[0]
        size = 1 + int(magnitude * size_x * 0.499)
        img_height, img_width = x.shape[0], x.shape[1]
        height_loc = np.random.randint(low=img_height // 2, high=img_height)
        width_loc = np.random.randint(low=img_height // 2, high=img_width)
        upper_coord = (max(0, height_loc - size // 2), max(0, width_loc - size // 2))
        lower_coord = (
		min(img_height, height_loc + size // 2),
		min(img_width, width_loc + size // 2),
	    )
        for i in range(upper_coord[0], lower_coord[0]):  # for every col:
                for j in range(upper_coord[1], lower_coord[1]):  # For every row
                        x[i, j,0], x[i, j,2], x[i, j,1] =  0, 0 , 0  # set the color accordingly
        return x, y


class Contrast(object): # it's working !
    def __call__(self, x, y, magnitude):
        alpha = 1.5 # Contrast control
        beta = 10 # Brightness control
        # call convertScaleAbs function  
        return cv2.convertScaleAbs(x, alpha=alpha, beta=beta), y

class Brightness(object): # it's working !
    def __call__(self, x, y, magnitude):
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v = cv2.add(v,magnitude)
        v[v > 255] = 255
        v[v < 0] = 0
        final_hsv = cv2.merge((h, s, v))
        return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR), y


class Equalize(object): # it's working !
    def __call__(self, x, y, magnitude):
    	x = np.uint8(x)
    	
    	img_transf = cv2.cvtColor(x, cv2.COLOR_BGR2YUV)
    	img_transf[:,:,0] = cv2.equalizeHist(img_transf[:,:,0])
    	img_equalize = cv2.cvtColor(img_transf, cv2.COLOR_YUV2BGR)
	
    	return img_equalize , y

class Invert(object):  # it's working !	
    def __call__(self, x, y, magnitude):
        x = cv2.bitwise_not(x) # ~x not supported
        return x, y
        
        
# on ne garde pas Sharpeness equivalent à laplacien et bruite trop l image on le retire.
