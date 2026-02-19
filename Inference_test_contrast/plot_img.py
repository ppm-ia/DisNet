import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
import glob
plt.rcParams['text.usetex'] = True

pre='/home/mompiou/Bureau/Results/'

################FSL
#dirs=["FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real","FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_raw", "FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new", "FullSup_Disloc_ResUNet_Elasticloss_Affine_Initial_real_raw_finetune","FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real_finetune"]
#dirs=[pre+s+"/pred_test/" for s in dirs]
#title=' '
#titles=['Images','gt','FSL','FSL synth. raw', 'FSL synth. large', 'FSL finetune raw','FSL finetune large']

###############FSL
dirs=["FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real","FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new", "FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real_finetune"]
dirs=[pre+s+"/pred_test/" for s in dirs]
title=' '
titles=['Images','gt','FSL', 'FSL synth.', 'FSL finetune synth.']




gt=["/home/mompiou/Bureau/test-contraste/img224_0/","/home/mompiou/Bureau/test-contraste/masks224_0/"]
#name=['1a)','1b)', '1c)', '1d)', '2a)', '2b)','2c)','2d)','2e)','2f)', '2g)','3a)','3b)','3c)']
#name=['a)','b)', 'c)','d)','e)','f)','g)','h)','i)','j)','k)']
#name=["g200_224", "g200","g-313","g-113","g313_40-2", "g1-3-5_5-1-1","g1-1-3","g3-1-1_335_5-1-1","g022", "g111","g111s"]
name=[r'$\vec{g}: 200,224$', r'$\vec{g}:200$',r'$\vec{g}:\bar{3}13$',r'$\vec{g}:\bar{1}13$', r'$\vec{g}:\bar{1}35,\bar{5}11$',r'$\vec{g}:111$']

dirs = gt +dirs
n=len(dirs)

#t=14
t=len(name)

#select=["img0","img3","img8","img14","img17","img+4","img+10", "img-7", "img-17-2", "img-28-60k","img-28s"]
select=["img0","img3","img8","img14","img+4","img-28s"]

f, axarr = plt.subplots(t, n, figsize=(n,t))
#plt.subplots_adjust(wspace=0.1, hspace=0.1, left=0.05, bottom=0.01, right=0.97, top=0.94)
#plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.08, bottom=0.01, right=0.98, top=0.9)
plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.12, bottom=0.01, right=0.98, top=0.95)

for i,row in enumerate(axarr):
    for j,col in enumerate(row):
        if j<2:
            im=[dirs[j]+s+"_pred_bin.png" for s in select]
        else:
            im=[dirs[j]+s+".png_pred_bin.png" for s in select]
            
        im=np.array(im)#[[0,6,13]]
        images=Image.open(im[i]).convert('L')
        images = np.array(images)
        col.imshow(images,cmap="gray")
        
        if i==0:
            col.set_title(titles[j],fontdict={'fontsize': 6, 'fontweight': 'medium'})
        if j==0:
            col.set_ylabel(name[i], fontsize=6,rotation='horizontal',labelpad=20)

           
        col.yaxis.set_major_locator(plt.NullLocator())
        col.xaxis.set_major_locator(plt.NullLocator())

        #col.axis("off")
        
#f.tight_layout()
#f.suptitle(title, fontsize=8)
plt.savefig('test.png', dpi = 300)
#plt.show()

