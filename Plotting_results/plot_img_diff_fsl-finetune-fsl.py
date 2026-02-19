import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
import glob



##############FullSup Disloc
dirs_fsl=["FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real","FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real","FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real"]
dirs_fsl=[s+"/pred/" for s in dirs_fsl]
#title='Fully Supervised - Real images'
#titles=['Images','gt','UNet Dice','UNet Elastic', 'ResUNet Dice', 'ResUNet Elastic']

##############FullSup Synth finetune
dirs_fsl_finetune=['FullSup_Disloc_ResUNet_Elasticloss_Affine_Initial_real_raw_finetune','FullSup_Disloc_Ours_UNet_Diceloss_Affine_Initial_real_finetune','FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real_finetune']
#dirs=['FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_large_new','FullSup_Simul_Ours_UNet_Elasticloss_Affine_Initial_large_new','FullSup_Simul_ResUNet_Diceloss_Affine_Initial_large_new','FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new']
#dirs=['FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_raw','FullSup_Simul_Ours_UNet_Elasticloss_Affine_Initial_raw','FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_large_new','FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new']
dirs_fsl_finetune=[s+"/pred/" for s in dirs_fsl_finetune]
title='Fully Supervised - Raw Synthetic images'
titles=['Images','gt','UNet Dice','UNet Elastic', 'ResUNet Dice', 'ResUNet Elastic']


###############SSL
#dirs_ssl=["MeanTeacher_Disloc_Ours_UNet_Dice+ConsistMSE_loss_Affine_Initial_real","MeanTeacher_Disloc_Ours_UNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_real","MeanTeacher_Disloc_ResUNet_Dice+ConsistMSE_loss_Affine_Initial_real","MeanTeacher_Disloc_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real"]
#dirs_ssl=[s+"/pred/" for s in dirs_ssl]
##title='Semi Supervised'
#titles=['Images','gt','UNet Dice-MSE','UNet Elastic-MSE', 'ResUNet Dice-MSE', 'ResUNet Elastic+N-Pair']




gt=["/home/mompiou/Bureau/Results/img_inference/","/home/mompiou/Bureau/Results/gt_inference/"]
#name=['1a)','1b)', '1c)', '1d)', '2a)', '2b)','2c)','2d)','2e)','2f)', '2g)','3a)','3b)','3c)']
#name=['a)-FSL)','b)-FSL)', 'c)-FSL)']
#dirs_ssl = gt +dirs_ssl
#dirs_fsl = gt +dirs_fsl
#n=len(dirs_ssl)

name=['a)-FSL)','b)-FSL)', 'c)-FSL)']
dirs_fsl = gt +dirs_fsl
dirs_fsl_finetune = gt +dirs_fsl_finetune
n=len(dirs_fsl_finetune)

#t=14
t=3
f, axarr = plt.subplots(t, n, figsize=(n,t))
#plt.subplots_adjust(wspace=0.1, hspace=0.1, left=0.05, bottom=0.01, right=0.97, top=0.94)
plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.03, bottom=0.01, right=0.98, top=0.9)

for i,row in enumerate(axarr):
    for j,col in enumerate(row):
        im_fsl=sorted(glob.glob(dirs_fsl[j]+"*_pred_bin.png"))
        im_fsl=np.array(im_fsl)[[0,6,13]]
        images_f=Image.open(im_fsl[i]).convert('L')
        images_fsl = np.array(images_f)
        
        im_fsl_finetune=sorted(glob.glob(dirs_fsl_finetune[j]+"*_pred_bin.png"))
        im_fsl_finetune=np.array(im_fsl_finetune)[[0,6,13]]
        images_s=Image.open(im_fsl_finetune[i]).convert('L')
        images_fsl_finetune = np.array(images_s)
        
        images=np.clip(0.5*images_fsl_finetune+0.5*(255-images_fsl),0,255)
        
        if j>1:
            col.imshow(images,cmap="gray")
        else:
            col.axis('off')
        
#        if i==0 and j>1:
#            col.set_title(titles[j],fontdict={'fontsize': 6, 'fontweight': 'medium'})
        if j==2:
              col.set_ylabel(name[i], fontsize=6,rotation='horizontal',labelpad=12)
         
        col.yaxis.set_major_locator(plt.NullLocator())
        col.xaxis.set_major_locator(plt.NullLocator())

        #col.axis("off")
        
#f.tight_layout()
#f.suptitle(title, fontsize=8)
plt.savefig('test.png', dpi = 300)
#plt.show()

