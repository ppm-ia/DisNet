#!/bin/bash
#SBATCH -J contrastive
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --mem=20000

module load cuda
module load conda
conda activate semicurv
Epoch=1
lr=1e-3
bs=32
ssl=FullSup
Dataset=Simul

# FullSup Disloc test sur disloc 
# Training : 3 networks (Unet++, Resunet, UnetSinLoc) with 2 loss (Diceloss, Elastic))

#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_raw /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference


#######################################################
#net=Ours_UNet
#loss=Diceloss
#Augment=Affine
#imglevel=Initial
#RunName=raw
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real/

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


########################################################
#net=ResUNet
#loss=Elasticloss
#Augment=Affine
#imglevel=Initial
#RunName=raw
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real/

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference



#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224 /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_raw

#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_bg /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference

########################################################
#net=Ours_UNet
#loss=Diceloss
#Augment=Affine
#imglevel=Initial
#RunName=bg
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real/

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


########################################################
#net=ResUNet
#loss=Elasticloss
#Augment=Affine
#imglevel=Initial
#RunName=bg
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real/

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224 /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_bg

#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_bgz /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference

########################################################
#net=Ours_UNet
#loss=Diceloss
#Augment=Affine
#imglevel=Initial
#RunName=bgz
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real/

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


########################################################
#net=ResUNet
#loss=Elasticloss
#Augment=Affine
#imglevel=Initial
#RunName=bgz
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real/

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference

#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224 /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_bgz

#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_large /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference

#######################################################
net=Ours_UNet
loss=Diceloss
Augment=Affine
imglevel=Initial
RunName=raw
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real_new/

python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_Disloc.py --folder $path_inference


#######################################################
net=Ours_UNet
loss=Elasticloss
Augment=Affine
imglevel=Initial
RunName=raw
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real_new/

python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_Disloc.py --folder $path_inference


#######################################################
net=ResUNet
loss=Elasticloss
Augment=Affine
imglevel=Initial
RunName=raw
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real_new/

python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_Disloc.py --folder $path_inference

#######################################################
net=ResUNet
loss=Diceloss
Augment=Affine
imglevel=Initial
RunName=raw
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_real_new/

python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_Disloc.py --folder $path_inference

#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference
#mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224 /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_large

