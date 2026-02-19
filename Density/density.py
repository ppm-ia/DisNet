import numpy as np
from PIL import Image
import cv2
from matplotlib import pyplot as plt
import os
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")
plt.rcParams['text.usetex'] = True

im0=Image.open('DO217-190-30m_07_350mm_72k_DF.png').convert('L')
im=Image.open('test_magali7.png_pred_bin.png').convert('L')
im=np.array(im)


#grad=cv2.Sobel(src=im, ddepth=cv2.CV_8U, dx=1, dy=0, ksize=3) #
kernel = np.ones((2,2),np.uint8)
#grad_m=cv2.morphologyEx(im, cv2.MORPH_GRADIENT, kernel)
grad_l=cv2.Laplacian(im,cv2.CV_8U)/255
im=im/255
gradx=np.diff(im,axis=1)
gradx=cv2.convertScaleAbs(gradx)
grady=np.diff(im,axis=0)
grady=cv2.convertScaleAbs(grady)

print(np.sum(gradx),np.sum(grady),np.sum(grad_l))

#### Underwood: Lv=4La/pi t La length per unit area in projection plane; 

px_nm=33e-10*2 #1024x1024 px=0.0033 micron; 2 fois plus en 512x512
N=(np.sum(gradx)+np.sum(grady))/2/2 #Nombre intersections = nombre pixels/2
#N=np.sum(grad_l)/2
L=im.shape[0]*im.shape[1]*px_nm #longueur grille
PL=N/L
Lv=2*PL/320e-9/1e13

grad=(gradx[:511,:511]+grady[:511,:511])/2
grad[grad>0]=1

print('Densité: ', Lv)
print(Lv/3.87)
#fig, (ax, ax2,ax3,ax4) = plt.subplots(1, 4, figsize=[4, 1],dpi=200)
fig, (ax0,ax, ax1,ax2) = plt.subplots(1, 4, figsize=[4,1.2])

ax0.imshow(im0,cmap='gray')
ax0.set_title('Image', fontsize = 6)
ax0.axis('off')
ax.imshow(im,cmap='gray')
ax.set_title('S', fontsize = 6)
ax.axis('off')
ax1.imshow(gradx,cmap='gray')
ax1.set_title(r'$\nabla_xS$', fontsize = 6)
ax1.axis('off')
ax2.imshow(grady,cmap='gray')
ax2.set_title(r'$\nabla_yS$', fontsize = 6)
ax2.axis('off')

#ax3.imshow(grad,cmap='gray')
#ax3.axis('off')
#ax4.imshow(grad_l,cmap='gray')
#plt.axis('off')
plt.subplots_adjust(wspace=0.02, hspace=0.05, left=0.01, bottom=0.05, right=0.99, top=0.8)

plt.savefig('density.png',dpi=600)
plt.show()
