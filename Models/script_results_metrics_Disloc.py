import os
from PIL import Image
from matplotlib.pyplot import imshow
from math import *
from sklearn.metrics import roc_auc_score, jaccard_score, precision_score, f1_score
from sklearn.metrics import confusion_matrix
import numpy as np

import glob
from matplotlib import pyplot as plt
from skimage.morphology import disk, dilation, skeletonize
from scipy.spatial.distance import directed_hausdorff
import argparse as arg

parser = arg.ArgumentParser(description='Take parameters')
parser.add_argument('--folder','-f', type=str,default='None')
args = parser.parse_args()

name_dos_gt = "/users/p22063/mompiou/semicurv/Dataset/Disloc/Cropped224/test/gt/"
GT = dict()
for image in os.listdir(name_dos_gt):
    
    im = Image.open(name_dos_gt + image).convert('L')
    pixels = list(im.getdata())

    width, height = im.size
    pixels = [pixels[i * width:(i + 1) * width] for i in range(height)]
    
    idx = image.split("/")[-1].split(".")[0]
    GT[idx] = pixels

def dice_coef(y_true, y_pred, smooth=1):

    intersection = np.sum(y_true * y_pred)
    return (2.0 * intersection + smooth) / (
        np.sum(y_true) + np.sum(y_pred) + smooth
    )

def specificity_score(conf):
    tn, fp, fn, tp = conf.ravel()
    return tp/(tp+fn)

def sensitive_score(conf):
    tn, fp, fn, tp = conf.ravel()
    return tn/(tn+fp)

def haus(img1, img2):
    # Need to get coordinates of white pixels in the images
    ind1 = np.where(img1 == 1)
    img1 = np.array([ind1[0], ind1[1]]).T
    
    
    ind2 = np.where(img2 == 1)
    img2 = np.array([ind2[0], ind2[1]]).T
    
    h1 = directed_hausdorff(img1, img2)[0]
    h2 = directed_hausdorff(img2, img1)[0]
    
    return np.maximum(h1, h2)

def CAL(image1, image2, alpha, beta):
    d = disk(alpha)
    image_1d = dilation(image1, d)
    image_2d = dilation(image2, d)
    overlap_d = np.logical_or(np.logical_and(image1, image_2d), np.logical_and(image2, image_1d))
    overlap = np.logical_or(image1, image2)
    A = np.sum(overlap_d) / np.sum(overlap)

    image1_t = skeletonize(image1)
    image2_t = skeletonize(image2)
    dt = disk(beta)
    
    image1_dt = dilation(image1, dt)
    image2_dt = dilation(image2, dt)
    overlap_dt = np.logical_or(np.logical_and(image1_t, image2_dt), np.logical_and(image2_t, image1_dt))
    overlap_t = np.logical_or(image1_t, image2_t)
    L = np.sum(overlap_dt) / np.sum(overlap_t)

    return A * L

def metriques(dico_preds):
    
    dices = 0
    accuracy = 0
    jaccards = 0
    
    specs = 0
    sensi = 0
    f1_scs = 0
    precs = 0
    
    Hauss = 0
    Cals = 0
    
    Hauss_resultats = dict()
    for idx in GT.keys():
        
        gt = np.array(GT[idx]) > 0.5
        pred = np.array(dico_preds[idx]) > 0.5

        dice = dice_coef(gt, pred)
        acc = roc_auc_score(gt.flatten(), pred.flatten())
        jc = jaccard_score(gt.flatten(), pred.flatten())
        
        dices += dice
        accuracy += acc
        jaccards += jc
        
        conf = confusion_matrix(gt.flatten(), pred.flatten())
        
        specificity = specificity_score(conf)
        sensitive = sensitive_score(conf)
        f1_sc = f1_score(gt, pred, average='weighted')
        prec = precision_score(gt, pred, average='weighted')
        
        H = haus(gt, pred)
        Hauss_resultats[idx] = H
        
        cal = CAL(gt, pred, 2, 2)
        
        specs += specificity
        sensi += sensitive
        f1_scs += f1_sc
        precs += prec
        
        Hauss += H
        Cals += cal
                
    nb_tests = len(GT.keys())
    
    dice_res = (dices/nb_tests)*100
    auc_res = (accuracy/nb_tests)*100
    jc_res = (jaccards/nb_tests)*100
    
    specs_res = (specs/nb_tests)*100 
    sensi_res = (sensi/nb_tests)*100
    f1_res = (f1_scs/nb_tests)*100
    prec_res = (precs/nb_tests)*100
    
    Hauss_res = Hauss/nb_tests
    Cal_res = (Cals/nb_tests)*100
    
    return str(round(dice_res,2))+"%", str(round(auc_res,2))+"%", str(round(jc_res,2))+"%", str(round(specs_res,2))+"%", str(round(sensi_res,2))+"%", str(round(f1_res,2))+"%", str(round(prec_res,2))+"%",  str(round(Hauss_res,2)), str(round(Cal_res,2))+"%", Hauss_resultats


name_dos_SC = args.folder
f=open(args.folder+'result.txt','w')
SC = dict()
org = glob.glob(name_dos_SC+'*_pred_bin.png')

for image in org:
    
    im = Image.open(image).convert('L')
    pixels = list(im.getdata())

    width, height = im.size
    pixels = [pixels[i * width:(i + 1) * width] for i in range(height)]
    
    idx = image.split("/")[-1].split(".")[0]
    SC[idx] = pixels


dice_SC, auc_SC, jc_SC, spec_SC, sensi_SC, f1_SC, prec_SC, hauss_SC, cal_SC, Hauss_SC = metriques(SC)


f.write("jc : "+ jc_SC+'\n'+ "acc : "+ auc_SC+'\n'+"dice : "+ dice_SC+'\n'+"specificity : "+ spec_SC+'\n'+"sensitivity : "+ sensi_SC+'\n'+"f1_score : "+ f1_SC+'\n'+"precision : "+ prec_SC+'\n'+"haussedorf : "+ hauss_SC+'\n'+"cal : "+ cal_SC+'\n')

GT1 = dict()
GT2 = dict()
GT3 = dict()

for image in os.listdir(name_dos_gt):
    
    im = Image.open(name_dos_gt + image).convert('L')
    pixels = list(im.getdata())

    width, height = im.size
    pixels = [pixels[i * width:(i + 1) * width] for i in range(height)]
    
    idx = image.split("/")[-1].split(".")[0]
    
    if idx in ["Diff1_fred_19", "Diff1_marc_13", "Diff1_fred_20", "Diff1_marc_14"] :
        GT1[idx] = pixels
        
    elif idx in ["Diff1_marc_13", "Diff2_fred_25", "Diff2_marc_17", "Diff2_fred_24", "Diff2_fred_23", "Diff2_marc_15", "Diff2_marc_14", "Diff2_marc_16"] :
        GT2[idx] = pixels
        
    elif idx in ["Diff3_fred_23", "Diff3_fred_24", "Diff3_fred_25"] :
        GT3[idx] = pixels
        
    else : 
        print("pas de niveau associé")

def metriques_niv(dico_preds, dico_gt):
    
    dices = 0
    accuracy = 0
    jaccards = 0
    
    specs = 0
    sensi = 0
    f1_scs = 0
    precs = 0
    
    Hauss = 0
    Cals = 0
    
    Hauss_resultats = dict()
    for idx in dico_gt.keys():
        
        gt = np.array(dico_gt[idx]) > 0.5
        pred = np.array(dico_preds[idx]) > 0.5

        dice = dice_coef(gt, pred)
        acc = roc_auc_score(gt.flatten(), pred.flatten())
        jc = jaccard_score(gt.flatten(), pred.flatten())
        
        dices += dice
        accuracy += acc
        jaccards += jc
        
        conf = confusion_matrix(gt.flatten(), pred.flatten())
        
        specificity = specificity_score(conf)
        sensitive = sensitive_score(conf)
        f1_sc = f1_score(gt, pred, average='weighted')
        prec = precision_score(gt, pred, average='weighted')
        
        H = haus(gt, pred)
        Hauss_resultats[idx] = H
        
        cal = CAL(gt, pred, 2, 2)
        
        specs += specificity
        sensi += sensitive
        f1_scs += f1_sc
        precs += prec
        
        Hauss += H
        Cals += cal
                
    nb_tests = len(dico_gt.keys())
    
    dice_res = (dices/nb_tests)*100
    auc_res = (accuracy/nb_tests)*100
    jc_res = (jaccards/nb_tests)*100
    
    specs_res = (specs/nb_tests)*100 
    sensi_res = (sensi/nb_tests)*100
    f1_res = (f1_scs/nb_tests)*100
    prec_res = (precs/nb_tests)*100
    
    Hauss_res = Hauss/nb_tests
    Cal_res = (Cals/nb_tests)*100
    
    return str(round(jc_res,2))+"%", str(round(auc_res,2))+"%", str(round(dice_res,2))+"%", str(round(specs_res,2))+"%", str(round(sensi_res,2))+"%", str(round(f1_res,2))+"%", str(round(prec_res,2))+"%",  str(round(Hauss_res,2)), str(round(Cal_res,2))+"%", Hauss_resultats



SC1 = dict()
SC2 = dict()
SC3 = dict()
org = glob.glob(name_dos_SC+'*_pred_bin.png')
for image in org:
    
    im = Image.open(image).convert('L')
    pixels = list(im.getdata())

    width, height = im.size
    pixels = [pixels[i * width:(i + 1) * width] for i in range(height)]
    
    idx = image.split("/")[-1].split(".")[0]
    
    if idx in ["Diff1_fred_19", "Diff1_marc_13", "Diff1_fred_20", "Diff1_marc_14"] :
        SC1[idx] = pixels 
        
    elif idx in ["Diff1_marc_13", "Diff2_fred_25", "Diff2_marc_17", "Diff2_fred_24", "Diff2_fred_23", "Diff2_marc_15", "Diff2_marc_14", "Diff2_marc_16"] :
        SC2[idx] = pixels 
        
    elif idx in ["Diff3_fred_23", "Diff3_fred_24", "Diff3_fred_25"] :
        SC3[idx] = pixels 
        
    else : 
        print("pas de niveau associé")

res_niv1 = metriques_niv(SC1, GT1)
f.write('Niveau 1 ==========================='+'\n')
f.write("jc : "+ res_niv1[0]+'\n'+ "acc : "+ res_niv1[1]+'\n'+"dice : "+res_niv1[2]+'\n'+"specificity : "+ res_niv1[3]+'\n'+"sensitivity : "+ res_niv1[4]+'\n'+"f1_score : "+ res_niv1[5]+'\n'+"precision : "+ res_niv1[6]+'\n'+"haussedorf : "+ res_niv1[7]+'\n'+"cal : "+ res_niv1[8]+'\n')


res_niv2 = metriques_niv(SC2, GT2)
f.write('Niveau 2 ==========================='+'\n')
f.write("jc : "+ res_niv2[0]+'\n'+ "acc : "+ res_niv2[1]+'\n'+"dice : "+res_niv2[2]+'\n'+"specificity : "+ res_niv2[3]+'\n'+"sensitivity : "+ res_niv2[4]+'\n'+"f1_score : "+ res_niv2[5]+'\n'+"precision : "+ res_niv2[6]+'\n'+"haussedorf : "+ res_niv2[7]+'\n'+"cal : "+ res_niv2[8]+'\n')


res_niv3 = metriques_niv(SC3,GT3)

f.write('Niveau 3 ==========================='+'\n')
f.write("jc : "+ res_niv3[0]+'\n'+ "acc : "+ res_niv3[1]+'\n'+"dice : "+res_niv3[2]+'\n'+"specificity : "+ res_niv3[3]+'\n'+"sensitivity : "+ res_niv3[4]+'\n'+"f1_score : "+ res_niv3[5]+'\n'+"precision : "+ res_niv3[6]+'\n'+"haussedorf : "+ res_niv3[7]+'\n'+"cal : "+ res_niv3[8]+'\n')



