from PIL import Image, ImageOps
import numpy as np
import glob
from matplotlib import pyplot as plt
import os
#from tensorflow import keras
from skimage.morphology import disk, dilation, skeletonize
from scipy.spatial.distance import directed_hausdorff
from matplotlib import cm
import cv2
import os
import itertools
plt.rcParams['text.usetex'] = True

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")

def get_masks(filelist):
    img_files = glob.glob(filelist + "/*.png")
    names = [os.path.basename(x) for x in img_files]
    names = sorted(names)
    return [filelist + "/" + s for s in names]


def process(im):

    img=cv2.imread(im,cv2.IMREAD_GRAYSCALE)
    img=cv2.resize(img, (224,224), interpolation= cv2.INTER_AREA) 
    #img = np.where(img > 0, 255, 0)
    _,img =  cv2.threshold(img,0,255,cv2.THRESH_BINARY) #np.where(img > 0, 255, 0)
    img = img/255 

    return img

def process_im(im):

    img=cv2.imread(im,cv2.IMREAD_GRAYSCALE)
    img=cv2.resize(img, (224,224), interpolation= cv2.INTER_AREA) 
    img = img/255 
    return img


def iou(y_true, y_pred, smooth=1.):
    y_true_f = np.ravel(y_true)
    y_pred_f = np.ravel(y_pred)
    intersection = np.sum(y_true_f * y_pred_f)
    return (intersection + smooth) / (np.sum(y_true_f) + np.sum(y_pred_f) - intersection + smooth)

# Alternative def of IoU

# def iou1(y_true, y_pred, smooth=1.):
#    intersection = np.sum(np.logical_and(y_true, y_pred))
#    return (intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) - intersection + smooth)

# def iou2(image1,image2):
#	tp = keras.metrics.TruePositives()
#	fp =keras.metrics.FalsePositives()
#	fn = keras.metrics.FalseNegatives()
#	tp.update_state(image1,image2)
#	fn.update_state(image1,image2)
#	fp.update_state(image1,image2)
#	return tp.result().numpy() / (tp.result().numpy() + fp.result().numpy() + fn.result().numpy())
########################


def sensitivity(image1, image2):
    tp = keras.metrics.TruePositives()
    tn = keras.metrics.TrueNegatives()
    fn = keras.metrics.FalseNegatives()
    tp.update_state(image1, image2)
    tn.update_state(image1, image2)
    fn.update_state(image1, image2)
    return tp.result().numpy() / (tp.result().numpy() + fn.result().numpy())


def specificity(image1, image2):
    tp = keras.metrics.TruePositives()
    tn = keras.metrics.TrueNegatives()
    fp = keras.metrics.FalsePositives()
    tp.update_state(image1, image2)
    tn.update_state(image1, image2)
    fp.update_state(image1, image2)
    return tp.result().numpy() / (tp.result().numpy() + fp.result().numpy())


def F1(image1, image2):
    tp = keras.metrics.TruePositives()
    fp = keras.metrics.FalsePositives()
    fn = keras.metrics.FalseNegatives()
    tp.update_state(image1, image2)
    fp.update_state(image1, image2)
    fn.update_state(image1, image2)
    return tp.result().numpy() / (tp.result().numpy() + 0.5 * fp.result().numpy() + 0.5 * fn.result().numpy())


def CAL(image1, image2, alpha, beta):
    d = disk(alpha)
    image_1d = dilation(image1, d)
    image_2d = dilation(image2, d)
    overlap_d = np.logical_or(np.logical_and(image1, image_2d), np.logical_and(image2, image_1d))
    overlap = np.logical_or(image1, image2)
    A = np.sum(overlap_d) / np.sum(overlap)
# Equivalent
#	im1d = np.ravel(dilation(image1, d))
#	im2d = np.ravel(dilation(image2, d))
#	im1 = np.ravel(image1)
#	im2 = np.ravel(image2)
#	union = im1+im2
#	union = np.where(union>0,1,union)
#	union_d = im1*im2d+im2*im1d
#	union_d = np.where(union_d>0,1,union_d)
#	A = np.sum(union_d)/np.sum(union)

    image1_t = skeletonize(image1)
    image2_t = skeletonize(image2)
    dt = disk(beta)
    image1_dt = dilation(image1, dt)
    image2_dt = dilation(image2, dt)
    overlap_dt = np.logical_or(np.logical_and(image1_t, image2_dt), np.logical_and(image2_t, image1_dt))
    overlap_t = np.logical_or(image1_t, image2_t)
    L = np.sum(overlap_dt) / np.sum(overlap_t)

    return A * L


def haus(img1, img2):
    # Need to get coordinates of white pixels in the images
    ind1 = np.where(img1 == 1)
    img1 = np.array([ind1[0], ind1[1]]).T
    ind2 = np.where(img2 == 1)
    img2 = np.array([ind2[0], ind2[1]]).T
    h1 = directed_hausdorff(img1, img2)[0]
    h2 = directed_hausdorff(img2, img1)[0]
    return np.maximum(h1, h2)

###################################################
#
# Inputs : directories with the masks
# Outputs : metrics and bar plots / image plots
#
#
###############################################


dir = ["mask-pred", "mask-marc","mask-joel","mask-jp","mask-kris"]
name_u = ["pred", "$H_1$","$H_2$","$H_3$","$H_4$"]

dir_org = ["images"]

img_files_1=[]
img_files_2=[]
img_files_3=[]
ln=[]


for i,j in zip(dir,name_u):
    m = get_masks(i)
    img_files_1.append(m[0])
    img_files_2.append(m[1])
    img_files_3.append(m[2])
    ln.append(j)
    #ln.append(i.split('-')[1])
l=itertools.combinations(ln,2)
l_list=list(l)



org = get_masks(dir_org[0])

I = []
#A = []
#F = []
#S = []
#Sp = []
#F = []
AL = []
H = []

im_1=itertools.combinations(img_files_1,2)
im_2=itertools.combinations(img_files_2,2)
im_3=itertools.combinations(img_files_3,2)
im_t=[im_1,im_2,im_3]

for i in range(0,3):
    for im in im_t[i]:
        img_1 = process(im[0])
        img_2 = process(im[1])
        I = np.append(I, iou(img_1, img_2))
        AL = np.append(AL, CAL(img_1, img_2, 4, 4))
        H = np.append(H, haus(img_1, img_2))


I = I.reshape((-1,len(l_list)))
AL = AL.reshape((-1,len(l_list)))
H = H.reshape((-1,len(l_list)))

metrics=AL

import random
colors = ["#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)])
             for i in range(len(l_list))]

#print( img_files_1)
#labels=[i.split('/')[1].split('.')[0] for i in [img_files_1[0],img_files_2[0],img_files_3[0]]]
labels0=["level 1", "level 2", "level 3"]
labels1 =[l_list[i][0]+'/'+l_list[i][1] for i in range(0,len(l_list))]

lb0 =[l_list[i][0]+'/'+l_list[i][1] for i in range(0,len(l_list))]
lb1= labels0

for x, l in zip(labels1, metrics.T):
    for i, (h, c) in enumerate(sorted(zip(l, colors))):
        plt.bar(x, h, color=c, zorder=-i)


for k in range(0,len(lb1)):
    plt.bar(x, np.zeros(len(x)), color=colors[k], label=lb1[k])

plt.legend()   
print(labels1[0:4],metrics[:,0:4], metrics[:,4:], labels0,np.mean(metrics[:,0:4],axis=1), np.mean(metrics[:,4:],axis=1), np.mean(metrics.flatten()))

plt.plot(labels1[0:4], np.mean(metrics[:,0:4],axis=1)[0]*np.ones(4), color=colors[0],  linewidth = 2, linestyle='dashed',gapcolor='white')
plt.plot(labels1[4:], np.mean(metrics[:,4:],axis=1)[0]*np.ones(len(labels1)-4), color=colors[0],  linewidth = 2, linestyle='dashed',gapcolor='white')
plt.plot(labels1[0:4], np.mean(metrics[:,0:4],axis=1)[2]*np.ones(4), color=colors[2],  linewidth = 2, linestyle='dashed',gapcolor='white')
plt.plot(labels1[4:], np.mean(metrics[:,4:],axis=1)[2]*np.ones(len(labels1)-4), color=colors[2],  linewidth = 2, linestyle='dashed',gapcolor='white')
plt.plot(labels1[0:4], np.mean(metrics[:,0:4],axis=1)[1]*np.ones(4), color=colors[1],  linewidth = 2, linestyle='dashed',gapcolor='white')
plt.plot(labels1[4:], np.mean(metrics[:,4:],axis=1)[1]*np.ones(len(labels1)-4), color=colors[1],  linewidth = 2, linestyle='dashed',gapcolor='white')


plt.xticks(rotation=90)
plt.ylabel("IoU")
plt.xlabel("images")

plt.show()




#	m = keras.metrics.Accuracy()
#	m.update_state(img_1, img_2)
#	acc = m.result().numpy()
#	A = np.append(A,acc)

#	S = np.append(S, sensitivity(img_1,img_2))
#	Sp = np.append(Sp, specificity(img_1,img_2))
#	F = np.append(F, F1(img_1,img_2))

#######################################
#
#	Plot images
#
#	fig = plt.figure(figsize=(15,5))
#	gs = fig.add_gridspec(1, 3, hspace=0, wspace=0)
#	ax =  gs.subplots(sharex='col', sharey='row')
#	ax[0].imshow(img_1)
#	ax[1].imshow(img_2)
#	ax[2].imshow(img_1-img_2)
#	fig.suptitle("cross iou: "+str(np.around(I[i],decimals=3))+", "+str(img_files_1[i].split("/")[1]))
#	fig.tight_layout()

#########################
#
# Console outputs
#
#######################

#print("Cross iou:", I)
#print("Mean cross iou:", I.mean())
#print("==============")
#print("CAL:", AL)
#print("Mean CAL:", AL.mean())
#print("==============")
#print("Hausdorff distance:", H)
#print("Mean Hausdorff distance:", H.mean())

#print("==============")
#print ("Sensitivity:", S)
#print("Mean sensitivity:", S.mean())
#print("==============")
#print ("Specificity:", Sp)
#print("Mean specificity:", Sp.mean())
#print("==============")
#print ("F1 score:", F)
#print("Mean F1 score:", F.mean())
#print("==============")
#print ("Cross accuracy:", A)
#print("Mean cross accuracy:", A.mean())
#print("==============")


###############################
#
# Mean per classes console outputs and Bar plots
#
################################

#fig_2 = plt.figure()
#for i in range(0,len(img_files_1)):
#    img_1 = process(img_files_1[i])
#    img_2 = process(img_files_2[i])
#    img_3 = process(img_files_3[i])
#    ori = process(org[i])
#    I = np.mean([iou(img_1, img_2),iou(img_1, img_3),iou(img_2, img_3)])
#    AL = [CAL(img_1, img_2, 4, 4),CAL(img_1, img_3, 4, 4),CAL(img_2, img_3, 4, 4)]
#    H =[haus(img_1, img_2),haus(img_1, img_3),haus(img_2, img_3)]
#    if np.max(AL)<0.8 or np.min(H)>50:
#	    nu = 2
#	    fig, axs = plt.subplots(1, nu)
#	    fig.set_figheight(int(img_1.shape[0]/100))
#	    fig.set_figwidth(int(nu*img_1.shape[1]/100))
#	    axs[0].imshow(ori,cmap="gray")
#	    #axs[1].imshow(img_1,cmap="gray")
#	    #axs[2].imshow(img_2,cmap="gray")
#	    #axs[3].imshow(img_3,cmap="gray")
#	    axs[1].imshow(process(img_files_1[i],mode="blue")+process(img_files_2[i],mode="red",spec=1)+process(img_files_3[i],mode="green"))
#	    axs[0].axis("off")
#	    axs[0].set_title("image")
#	    #axs[1].axis("off")
#	    #axs[1].set_title(str(img_files_1[i].split('/')[0].split('-')[1]))
#	    #axs[2].axis("off")
#	    #axs[2].set_title(str(img_files_2[i].split('/')[0].split('-')[1]))
#	    #axs[3].axis("off")
#	    #axs[3].set_title(str(img_files_3[i].split('/')[0].split('-')[1]))
#	    axs[1].axis("off")
#	    axs[1].set_title("blue: "+str(img_files_1[i].split('/')[0].split('-')[1])+', red: '+str(img_files_2[i].split('/')[0].split('-')[1])+', green: '+str(img_files_3[i].split('/')[0].split('-')[1]))
#	    
#	    
#	     
#	    fig.suptitle(str(org[i].split('/')[1].split('.')[0])+' F/C,F/M,M/C: '', CAL ' + str(np.around(AL,decimals=3))+', H ' + str(np.around(H,decimals=3)))
#	    plt.tight_layout()
#	    plt.axis('off')
#	    #plt.show()
#	    #plt.savefig('fred-chris-marc-problem/'+str(str(org[i].split('/')[1].split('.')[0])))
#	    n =str(img_files_1[i].split('/')[1])
#	    print("--------------------------------")
#	    print("Cross iou for image", n, ":", I)
#	    print("CAL for image", n, ":", AL)
#	    print("H for image", n, ":", H)

#	    #plt.bar(i+1, np.mean(I[3*i:3*(i+1)]),yerr=np.std(I[3*i:3*(i+1)]),color=(0.2, 0.4, 0.6, 0.6),ecolor=(0.4, 0.2, 0.1, 0.6))
#	#	plt.ylabel("IoU")
#	#    plt.bar(img_files_1[i].split('/')[1].split('.')[0], AL, color=(0.2, 0.4, 0.6, 0.6), ecolor=(0.4, 0.2, 0.1, 0.6))
#	#    plt.xticks(rotation=90)
#	#	plt.bar(i+1, np.mean(H[3*i:3*(i+1)]),yerr=np.std(H[3*i:3*(i+1)]),color=(0.2, 0.4, 0.6, 0.6),ecolor=(0.4, 0.2, 0.1, 0.6))
#	#	plt.ylabel("cross IoU")
#	#    plt.ylabel("CAL")
#	#	plt.ylabel("H")
#	#    plt.xlabel("classes")


