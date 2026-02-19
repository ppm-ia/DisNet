#!/bin/bash
#SBATCH -J contrastive
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --mem=20000

module load cuda
module load conda
conda activate semicurv
Epoch=1
lr=1e-3
bs=1

ssl=MeanTeacher
Dataset=Disloc


#######################################################
#net=UNet_SinusoidLocation
#loss=Elastic+CosineContrastiveNoExp_loss_0.75
#Augment=ALL
#imglevel=ALL
#RunName=real512_fusion
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_test_1024/

##python main.py --Mode inference_noGt --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial

#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial




ssl=FullSup
Dataset=Disloc


#######################################################
net=Ours_UNet
loss=Elasticloss
Augment=Affine
imglevel=Initial
RunName=real
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_test/

python main.py --Mode inference_noGt --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial



#ssl=FullSup
#Dataset=Simul


########################################################
#net=ResUNet
#loss=Elasticloss
#Augment=Affine
#imglevel=Initial
#RunName=large_new
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_test/

#python main.py --Mode inference_noGt --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial



########################################################
#net=Ours_UNet
#loss=Diceloss
#Augment=Affine
#imglevel=Initial
#RunName=large_new
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_test/

#python main.py --Mode inference_noGt --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial


#######################################################
#net=ResUNet
#loss=Diceloss
#Augment=Affine
#imglevel=Initial
#RunName=large_new
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred_test/

#python main.py --Mode inference_noGt --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial


##mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_real
##mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/gt_inference
##mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_real
##mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference_simul /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224/img_inference
##mv /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224 /users/p22063/mompiou/semicurv/Dataset/Simul/Cropped224_large

