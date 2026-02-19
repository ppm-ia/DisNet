from PIL import Image
import numpy as np
import glob
from matplotlib import pyplot as plt
import os
#from tensorflow import keras
from skimage.morphology import disk, dilation, skeletonize
from scipy.spatial.distance import directed_hausdorff
import cv2
import os
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH")

def get_masks(filelist):
    img_files = glob.glob(filelist + "/*.png")
    names = [os.path.basename(x) for x in img_files]
    names = sorted(names)
    return [filelist + "/" + s for s in names]


def process(im):

    img=cv2.imread(im,cv2.IMREAD_GRAYSCALE)
    img=cv2.resize(img, (224,224), interpolation= cv2.INTER_AREA) 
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
 
users=['kris','marc']
dir = ["mask-"+users[0], "mask-"+users[1]]

dir_org = ["images"]
img_files_1 = get_masks(dir[0])
img_files_2 = get_masks(dir[1])
org = get_masks(dir_org[0])

I = []
#A = []
#F = []
#S = []
#Sp = []
#F = []
AL = []
H = []

for (im_1, im_2) in zip(img_files_1, img_files_2):
    img_1 = process(im_1)
    img_2 = process(im_2)
    #img_2 = dilation(img_2, disk(1))
    I = np.append(I, iou(img_1, img_2))
    AL = np.append(AL, CAL(img_1, img_2, 4, 4))
    H = np.append(H, haus(img_1, img_2))

labels = [i.split('/')[1].split('.')[0] for i in img_files_1]
plt.bar(labels, AL, color=(0.2, 0.4, 0.6, 0.6), ecolor=(0.4, 0.2, 0.1, 0.6))
plt.xticks(rotation=90)
plt.ylabel("CAL")
plt.xlabel("images")
plt.show()

plt.bar(labels, H, color=(0.2, 0.4, 0.6, 0.6), ecolor=(0.4, 0.2, 0.1, 0.6))
plt.xticks(rotation=90)
plt.ylabel("H")
plt.xlabel("images")
plt.show()

plt.bar(labels, I, color=(0.2, 0.4, 0.6, 0.6), ecolor=(0.4, 0.2, 0.1, 0.6))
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

print("Cross iou:", I)
print("Mean cross iou:", I.mean())
print("==============")
print("CAL:", AL)
print("Mean CAL:", AL.mean())
print("==============")
print("Hausdorff distance:", H)
print("Mean Hausdorff distance:", H.mean())

# print("==============")
#print ("Sensitivity:", S)
#print("Mean sensitivity:", S.mean())
# print("==============")
#print ("Specificity:", Sp)
#print("Mean specificity:", Sp.mean())
# print("==============")
#print ("F1 score:", F)
#print("Mean F1 score:", F.mean())
# print("==============")
#print ("Cross accuracy:", A)
#print("Mean cross accuracy:", A.mean())
# print("==============")


###############################
#
# Mean per classes console outputs and Bar plots
#
################################

fig_2 = plt.figure()
c=1
for i in range(0,len(img_files_1)):
    img_1 = process(img_files_1[i])
    img_2 = process(img_files_2[i])
    #img_2 = dilation(img_2, disk(1))
    ori = process_im(org[i])
    I = iou(img_1, img_2)
    AL = CAL(img_1, img_2, 4, 4)
    H = haus(img_1, img_2)
    nu = 4
    fig, axs = plt.subplots(1, nu)
    fig.set_figheight(int(2*img_1.shape[0]/100))
    fig.set_figwidth(int(2*nu*img_1.shape[1]/100))
    axs[0].imshow(ori,cmap="gray")
    axs[1].imshow(img_1,cmap="gray")
    axs[2].imshow(img_2,cmap="gray")
    axs[3].imshow(img_1-img_2,cmap="gray")
    axs[0].axis("off")
    axs[0].set_title("image")
    axs[1].axis("off")
    axs[1].set_title(str(img_files_1[i].split('/')[0]))
    axs[2].axis("off")
    axs[2].set_title(str(img_files_2[i].split('/')[0]))
    axs[3].axis("off")
    axs[3].set_title("Diff.")
    
    
     
    #fig.suptitle(str(org[i].split('/')[1].split('.')[0])+', CAL: ' + str(np.around(AL,decimals=3))+', IoU: ' + str(np.around(I,decimals=3)))
    fig.suptitle('Level: '+ str(c) +', CAL: ' + str(np.around(AL,decimals=3))+', IoU: ' + str(np.around(I,decimals=3)))
    c=c+1 
    plt.tight_layout()
    plt.axis('off')
    #plt.show()
    plt.savefig(users[0]+'-'+users[1]+'/'+str(str(org[i].split('/')[1].split('.')[0])))
    n =str(img_files_1[i].split('/')[1])
    print("--------------------------------")
    print("Cross iou for image", n, ":", I)
    print("CAL for image", n, ":", AL)
    print("H for image", n, ":", H)

    #plt.bar(i+1, np.mean(I[3*i:3*(i+1)]),yerr=np.std(I[3*i:3*(i+1)]),color=(0.2, 0.4, 0.6, 0.6),ecolor=(0.4, 0.2, 0.1, 0.6))
#	plt.ylabel("IoU")
#    plt.bar(img_files_1[i].split('/')[1].split('.')[0], AL, color=(0.2, 0.4, 0.6, 0.6), ecolor=(0.4, 0.2, 0.1, 0.6))
#    plt.xticks(rotation=90)
#	plt.bar(i+1, np.mean(H[3*i:3*(i+1)]),yerr=np.std(H[3*i:3*(i+1)]),color=(0.2, 0.4, 0.6, 0.6),ecolor=(0.4, 0.2, 0.1, 0.6))
#	plt.ylabel("cross IoU")
#    plt.ylabel("CAL")
#	plt.ylabel("H")
#    plt.xlabel("classes")


