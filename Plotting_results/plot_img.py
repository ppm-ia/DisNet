import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
import glob



################FullSup Disloc
#dirs=["FullSup_Disloc_Ours_UNet_Diceloss_Affine_Initial_real", "FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real","FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real","FullSup_Disloc_ResUNet_Elasticloss_Affine_Initial_real"]
#dirs=[s+"/pred/" for s in dirs]
#title='Fully Supervised - Real images'
#titles=['Images','gt','UNet Dice','UNet Elastic', 'ResUNet Dice', 'ResUNet Elastic']

###############SSL
dirs=["MeanTeacher_Disloc_Ours_UNet_Dice+ConsistMSE_loss_Affine_Initial_real","MeanTeacher_Disloc_Ours_UNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_real","MeanTeacher_Disloc_ResUNet_Dice+ConsistMSE_loss_Affine_Initial_real","MeanTeacher_Disloc_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real"]
dirs=[s+"/pred/" for s in dirs]
title='Semi Supervised Learning'
titles=['Images','gt','UNet Dice-MSE','UNet Elastic-MSE', 'ResUNet Dice-MSE', 'ResUNet Elastic+N-Pair']


###############FullSup Synth tested on real
##dirs=['FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_raw','FullSup_Simul_Ours_UNet_Elasticloss_Affine_Initial_raw','FullSup_Simul_ResUNet_Diceloss_Affine_Initial_raw','FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_raw']
##dirs=['FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_large_new','FullSup_Simul_Ours_UNet_Elasticloss_Affine_Initial_large_new','FullSup_Simul_ResUNet_Diceloss_Affine_Initial_large_new','FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new']
#dirs=['FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_raw','FullSup_Simul_Ours_UNet_Elasticloss_Affine_Initial_raw','FullSup_Simul_Ours_UNet_Diceloss_Affine_Initial_large_new','FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new']
#dirs=[s+"/pred_real_new/" for s in dirs]
#title='Fully Supervised - Raw Synthetic images'
#titles=['Images','gt','UNet Dice','UNet Elastic', 'ResUNet Dice', 'ResUNet Elastic']

###############FullSup Synth finetune
##dirs=['FullSup_Disloc_Ours_UNet_Diceloss_Affine_Initial_real_raw_finetune','FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real_raw_finetune','FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real_raw_finetune','FullSup_Disloc_ResUNet_Elasticloss_Affine_Initial_real_raw_finetune']
##dirs=['FullSup_Disloc_Ours_UNet_Diceloss_Affine_Initial_real_finetune','FullSup_Disloc_Ours_UNet_Elasticloss_Affine_Initial_real_finetune','FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real_finetune','FullSup_Disloc_ResUNet_Elasticloss_Affine_Initial_real_finetune']
#dirs=['FullSup_Disloc_ResUNet_Elasticloss_Affine_Initial_real_raw_finetune','FullSup_Disloc_Ours_UNet_Diceloss_Affine_Initial_real_finetune','FullSup_Disloc_ResUNet_Diceloss_Affine_Initial_real_finetune']
#dirs=[s+"/pred/" for s in dirs]
#title='Fully Supervised - Raw Synthetic images'
#titles=['Images','gt','ResUNet Elastic raw','UNet Dice large', 'ResUNet Dice large']


##############UDA
#dirs=['MeanTeacher_Simul_Ours_UNet_Dice+ConsistMSE_loss_Affine_Initial_real_raw_long','MeanTeacher_Simul_Ours_UNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_real_raw','MeanTeacher_Simul_Ours_UNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_raw', 'MeanTeacher_Simul_ResUNet_Dice+ConsistMSE_loss_Affine_Initial_raw','MeanTeacher_Simul_ResUNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_raw','MeanTeacher_Simul_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_raw']

#dirs=['MeanTeacher_Simul_Ours_UNet_Dice+ConsistMSE_loss_Affine_Initial_real_raw_long', 'MeanTeacher_Simul_Ours_UNet_Dice+CosineContrastiveNoExp_loss_Affine_Initial_real_raw', 'MeanTeacher_Simul_Ours_UNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_real_raw', 'MeanTeacher_Simul_Ours_UNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_raw', 'MeanTeacher_Simul_ResUNet_Dice+ConsistMSE_loss_Affine_Initial_raw', 'MeanTeacher_Simul_ResUNet_Dice+CosineContrastiveNoExp_loss_Affine_Initial_raw', 'MeanTeacher_Simul_ResUNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_raw', 'MeanTeacher_Simul_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_raw']




#dirs=['MeanTeacher_Simul_Ours_UNet_Dice+ConsistMSE_loss_Affine_Initial_real_large_new', 'MeanTeacher_Simul_Ours_UNet_Dice+CosineContrastiveNoExp_loss_Affine_Initial_real_large_new', 'MeanTeacher_Simul_Ours_UNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_real_large_new_bs32_pre', 'MeanTeacher_Simul_Ours_UNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_large_new_bs32_pre', 'MeanTeacher_Simul_ResUNet_Dice+ConsistMSE_loss_Affine_Initial_real_large_new', 'MeanTeacher_Simul_ResUNet_Dice+CosineContrastiveNoExp_loss_Affine_Initial_real_large_new', 'MeanTeacher_Simul_ResUNet_Elastic+ConsistMSE_loss_0.75_Affine_Initial_real_large_new', 'MeanTeacher_Simul_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_large_new']


#dirs=['MeanTeacher_Simul_Ours_UNet_Dice+CosineContrastiveNoExp_loss_Affine_Initial_real_raw',  'MeanTeacher_Simul_Ours_UNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_raw',  'MeanTeacher_Simul_ResUNet_Dice+CosineContrastiveNoExp_loss_Affine_Initial_real_large_new', 'MeanTeacher_Simul_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_large_new']


#dirs=[s+"/pred/" for s in dirs]
#title='Fully Supervised - Raw Synthetic images'
#titles=['Images','gt','UNet Dice MSE' , 'UNet Dice NPair','UNet Elastic MSE','UNet Elastic NPair','ResNet Dice MSE' , 'ResNet Dice NPair','ResNet Elastic MSE','ResNet Elastic NPair' ]

#dirs=['MeanTeacher_Simul_ResUNet_Elastic+CosineContrastiveNoExp_loss_0.75_Affine_Initial_real_large_new/pred/','FullSup_Simul_ResUNet_Elasticloss_Affine_Initial_large_new/pred_real_new/']
#titles=['Images','gt','UDA ResUNet Elastic NPair Large' , 'FSL ResUNet Elastic Large' ]


gt=["/home/mompiou/Bureau/Results/img_inference/","/home/mompiou/Bureau/Results/gt_inference/"]
name=['1a)','1b)', '1c)', '1d)', '2a)', '2b)','2c)','2d)','2e)','2f)', '2g)','3a)','3b)','3c)']
#name=['a)','b)', 'c)']
dirs = gt +dirs

n=len(dirs)
#t=14
t=14
f, axarr = plt.subplots(t, n, figsize=(n,t))
plt.subplots_adjust(wspace=0.1, hspace=0.1, left=0.05, bottom=0.01, right=0.97, top=0.94)
#plt.subplots_adjust(wspace=0.05, hspace=0.05, left=0.03, bottom=0.01, right=0.98, top=0.9)

for i,row in enumerate(axarr):
    for j,col in enumerate(row):
        im=sorted(glob.glob(dirs[j]+"*_pred_bin.png"))
        print(dirs[j])
        im=np.array(im)#[[0,6,13]]
        images=Image.open(im[i]).convert('L')
        images = np.array(images)
        col.imshow(images,cmap="gray")
        
        if i==0:
            col.set_title(titles[j],fontdict={'fontsize': 4, 'fontweight': 'medium'})
        if j==0:
            col.set_ylabel(name[i], fontsize=6,rotation='horizontal',labelpad=5)

           
        col.yaxis.set_major_locator(plt.NullLocator())
        col.xaxis.set_major_locator(plt.NullLocator())

        #col.axis("off")
        
#f.tight_layout()
f.suptitle(title, fontsize=8)
plt.savefig('test.png', dpi = 300)
#plt.show()

