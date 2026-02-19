import numpy as np
import cv2
import glob
import shutil
import random
import os
from PIL import Image
from skimage import morphology
from skimage.morphology import footprint_rectangle

# Take images and masks generated. Take backgrounds. Open backgrounds, resize. Open masks, resize, threshold and dilate, save as binary 224x224. Open every image, resize and add a random background by seamless cloning. Save image and for every couple image+background, duplicate mask


def create_dir(dir):
    if os.path.exists(dir):
        shutil.rmtree(dir)
    os.makedirs(dir)
    
def mask_process(org_i,org_m,dir_b,c):
    for i in org_i:
        nim=i.split('/')[-1].split('.')[0].split('_')[1:4]
        for j in org_m:
                if j.split('/')[-1].split('.')[0].split('-')[-1].split('_')[0:2] == nim[0:2]:
                    img = Image.open(j).convert('L').resize((224,224))
                    threshold = 0
                    img_np = np.array(img)
                    img_np = np.where(img_np > threshold, 255, 0)
                    img_np=morphology.dilation(img_np, footprint_rectangle((2,2)))
                    img.putdata(img_np.flatten())
                    name=str(c)+'_'+nim[0]+'_'+nim[1]+'_'+nim[2]
                    img.save(dir_b+'/'+name+'.png')

def image_back(org_i,org_b,org_f,dir_i_f,dir_comp,c):
    contrast=0.4
    brightness=0
    threshold = 0
    for i,j in zip(org_i,org_b):
        L=224
        dislo = cv2.imread(i)
        dislo=cv2.resize(dislo, (L,L), interpolation= cv2.INTER_CUBIC) 
        mask=cv2.imread(j)
        mask=cv2.resize(mask, (L,L), interpolation= cv2.INTER_CUBIC) 
        image_name=i.split('.')[0].split('/')[-1].split('_')[1:4]
        mask_name=j.split('.')[0].split('/')[-1].split('_')[1:4]
        
        sam = random.sample(org_f, 5)

        for j in sam:
            fond = cv2.imread(j)
            fond = cv2.resize(fond,(224,224), interpolation= cv2.INTER_CUBIC) 
            if random.random()<0.5:
                fond = cv2.rotate(fond, cv2.ROTATE_90_CLOCKWISE)
            
            dislo_r=dislo

            dst2 = cv2.seamlessClone(dislo_r, fond,np.ones(dislo_r.shape,dislo_r.dtype)*255
, (112,112),cv2.MIXED_CLONE)
            dst2 = dst2[:,:,0]

            fond_name=j.split('.')[0].split('/')[-1].split('_')[-1]
            cv2.imwrite(dir_i_f+'/'+str(c)+'_'+image_name[0]+'_'+image_name[1]+'_'+image_name[2]+'_'+fond_name+".png",dst2)
            cv2.imwrite(dir_comp+'/'+str(c)+'_'+image_name[0]+'_'+image_name[1]+'_'+image_name[2]+'_'+fond_name+".png",mask)


dir="/home/mompiou/Bureau/disloc_turpan_v1"
set_dir= [name for name in os.listdir(dir) if os.path.isdir(os.path.join(dir, name))]
set_dir=sorted(set_dir)[1:]
set_dir=['set11']
#set_dir=['set06','set09','set10','set11']

def process(set_dir):
    c=1
    dir_fond=dir+'/background3'
    
    org_f=glob.glob(dir_fond+'/*.png')
    
    for sets in set_dir:
        print(sets)
        dir_images= sets+'/images'
        org_i=sorted(glob.glob(dir_images+'/*.png'))
        dir_i_f=sets+'/images_background'
        create_dir(dir_i_f)
        dir_masks= sets+'/masks'
        org_m=sorted(glob.glob(dir_masks+'/*.png'))
        dir_b=sets+'/binary_masks'
        create_dir(dir_b)
        mask_process(org_i,org_m,dir_b,c)
        org_b=sorted(glob.glob(dir_b+'/*.png'))
        dir_comp = sets+'/mask_complete/'
        create_dir(dir_comp)
        image_back(org_i,org_b,org_f,dir_i_f,dir_comp,c)
        c=c+1


def overlay(set_dir):
    for sets in set_dir:
        imag = sorted(glob.glob(sets+'/images_background'+'/*.png'))
        mask =sorted(glob.glob(sets+'/mask_complete'+'/*.png'))
        dir_ov=sets+'/overlay'
        create_dir(dir_ov)
        for i,j in zip(imag,mask):
            im=cv2.imread(i,cv2.IMREAD_GRAYSCALE)
            ma=cv2.imread(j,cv2.IMREAD_GRAYSCALE)
            dst2 = cv2.addWeighted(im, 0.7, ma, 0.3, 0)
            cv2.imwrite(dir_ov+'/'+i.split('/')[-1]+".png",dst2)

def copy(set_dir,dir):
    dir_copy_m=dir+'/virtual_db/masks'
    create_dir(dir_copy_m)
    dir_copy_i=dir+'/virtual_db/images'
    create_dir(dir_copy_i)
    for sets in set_dir:
            print(sets)
            imag = sorted(glob.glob(sets+'/images_background'+'/*.png'))
            mask =sorted(glob.glob(sets+'/mask_complete'+'/*.png'))
            for i,j in zip(imag,mask):
                shutil.copyfile(i, dir_copy_i+'/'+i.split('/')[-1])
                shutil.copyfile(j, dir_copy_m+'/'+j.split('/')[-1])
 
process(set_dir)
overlay(set_dir)
copy(set_dir,dir)               

