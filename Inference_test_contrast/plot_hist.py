import os
from PIL import Image
from matplotlib.pyplot import imshow

from sklearn.metrics import roc_auc_score, jaccard_score, precision_score, f1_score
from sklearn.metrics import confusion_matrix
import numpy as np

import glob
from matplotlib import pyplot as plt
from skimage.morphology import disk, dilation, skeletonize
from scipy.spatial.distance import directed_hausdorff
import argparse as arg
import cv2
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")

plt.rcParams['text.usetex'] = True

def process(dir,select,name):
    data=np.genfromtxt(dir, delimiter='%',dtype='str')
    n=[]
    for i in range(0, data.shape[0]):
        j=np.argwhere(np.array(select)==data[i,2])
        
        if len(j)==0:
            data[i,2]='nan'
        else:
            data[i,2]=name[j[0][0]]   
            n.append(j[0][0])
    data=data[data[:,2]!='nan']

    return data,n
    
select=["img0","img3","img8","img14","img17","img+4","img+10", "img-7", "img-17-2", "img-28-60k","img-28s"]
#select=["img0","img3","img8","img14","img+4","img-28s"]

name=["g200_224", "g200","g-313","g-113","g313_40-2", "g1-3-5_5-1-1","g1-1-3","g3-1-1_335_5-1-1","g022", "g111","g111s"]
#name=[r'$\vec{g}:200,224$', r'$\vec{g}:200$',r'$\vec{g}:\bar{3}13$',r'$\vec{g}:\bar{1}13$', r'$\vec{g}:\bar{1}35,\bar{5}11$',r'$\vec{g}=111$']
#name0=["g200_224", "g200","g-313","g-113", "g1-3-5_5-1-1","g111"]
name0=name
#data=process('result_iou_pred_SSL.txt', select, name)
#data_s=process('result_iou_pred_finetune_raw_pred.txt', select, name)
#data_sl=process('result_iou_pred_finetune_large_pred.txt',select, name)

data,r=process('result_iou_pred_FSL_pred.txt', select, name0)
data_s,_=process('result_iou_pred_large_pred.txt', select, name0)
data_sl,_=process('result_iou_pred_finetune_large_pred.txt',select, name0)



#x,w=0.3, np.arange(len(data[:,2]))
#fig, ax = plt.subplots()
#ax.bar(x-w, iou, width=w, label='pred')
#ax.bar(x, iou_s, width=w, label='pred_simul')
#ax.bar(x + w, iou_sl, width=w, label='pred_simul_large')

#ax.set_xticks(x)
#ax.tick_params("x", rotation=90)
#ax.set_xticklabels(data[:,2])
#ax.set_ylabel('IoU')
#ax.legend()

iou_s=data_s[:,0].astype(float)
iou_sl=data_sl[:,0].astype(float)
iou=data[:,0].astype(float)

cal_sl=data_sl[:,1].astype(float)
cal=data[:,1].astype(float)
cal_s=data_s[:,1].astype(float)

print(iou_s-iou,iou_sl-iou)
print(cal_s-cal,cal_sl-cal)

fig = plt.figure()
ax = fig.add_subplot()
colors=["royalblue","cornflowerblue","firebrick"]
label=["FSL-synth","FSL-real-finetune-synth","FSL-real"]
for x, ha, hb, hc in zip(data[:,2], iou_s, iou_sl, iou):
    for i, (h, c) in enumerate(sorted(zip([ha, hb, hc], colors))):
        ax.bar(x, h, color=c, zorder=-i)

for k in range(0,len(label)):
    ax.bar(x, np.zeros(len(x)), color=colors[k], label=label[k])
ax.set_xticks(range(len(name)))

ax.set_xticklabels(np.array(name)[r],rotation=90, fontsize=8)
plt.legend()   
plt.ylabel("IoU")
plt.xlabel("images")
plt.subplots_adjust(bottom=0.2)
plt.savefig('hist_iou.png', dpi = 300)
plt.show()


fig = plt.figure()
ax = fig.add_subplot()
nameb=[]
colors=["royalblue","cornflowerblue","firebrick"]
label=["FSL-synth","FSL-real-finetune-synth","FSL-real"]
for x, ha, hb, hc in zip(data[:,2], cal_s, cal_sl, cal):
    for i, (h, c) in enumerate(sorted(zip([ha, hb, hc], colors))):
        plt.bar(x, h, color=c, zorder=-i)


for k in range(0,len(label)):
    plt.bar(x, np.zeros(len(x)), color=colors[k], label=label[k])

plt.legend()   
ax.set_xticks(range(len(name)))

ax.set_xticklabels(np.array(name)[r],rotation=90, fontsize=8)
plt.ylabel("CAL")
plt.xlabel("images")
plt.legend()
plt.subplots_adjust(bottom=0.2)
plt.savefig('hist_cal.png', dpi = 300)
plt.show()



