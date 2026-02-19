#!/bin/bash
#SBATCH -J contrastive
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=30:00:00
#SBATCH --mem=20000

module load cuda
module load conda
conda activate semicurv
Epoch=600
lr=1e-3
bs=32
ssl=MeanTeacher
AddUnlab=Disloc
Dataset=Simul
#Dataset_transfer=Simul 
RunName=real_raw2
#RunName_ini=raw_new2
RampupEpoch=200
# Semicruv Disloc 
# Training : networks (Unet++, Resunet, UnetSinLoc), loss: Elastic+ConsistMSE_loss_0.75, Elastic+CosineContrastiveNoExp_loss_0.75, Dice+ConsistMSE_loss, Dice+CosineContrastiveNoExp_loss, Augment: Affine, CTA, ALL


#######################################################
#net=Ours_UNet
#loss=Dice+ConsistMSE_loss
#Augment=Affine
#imglevel=Initial
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference

########################################################
net=Ours_UNet
loss=Dice+CosineContrastiveNoExp_loss
loss_ini=Diceloss
Augment=Affine
imglevel=Initial
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/
path_ckpt_train=/tmpdir/mompiou/semicurv/Results/"FullSup"_"$Dataset"_"$net"_"$loss_ini"_"$Augment"_"$imglevel"_"$RunName_ini"/ckpt/

python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_"$Dataset".py --folder $path_inference


########################################################
#net=Ours_UNet
#loss=Elastic+ConsistMSE_loss_0.75
#Augment=Affine
#imglevel=Initial
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_Disloc.py --folder $path_inference

#######################################################
#net=Ours_UNet
#loss=Elastic+CosineContrastiveNoExp_loss_0.75
#Augment=Affine
#imglevel=Initial
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_Disloc.py --folder $path_inference


#########################
###########################

#######################################################
#net=Ours_UNet
#loss=Dice+ConsistMSE_loss
#Augment=CTA
#imglevel=CTA
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_Disloc.py --folder $path_inference

########################################################
#net=Ours_UNet
#loss=Dice+CosineContrastiveNoExp_loss
#Augment=CTA
#imglevel=CTA
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference

#######################################################
#net=Ours_UNet
#loss=Elastic+ConsistMSE_loss_0.75
#Augment=CTA
#imglevel=CTA
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


#######################################################
#net=Ours_UNet
#loss=Elastic+CosineContrastiveNoExp_loss_0.75
#Augment=CTA
#imglevel=CTA
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference

##########################
###########################

########################################################
#net=Ours_UNet
#loss=Dice+ConsistMSE_loss
#Augment=ALL
#imglevel=ALL
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference

#######################################################
#net=Ours_UNet
#loss=Dice+CosineContrastiveNoExp_loss
#Augment=ALL
#imglevel=ALL
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


#######################################################
#net=Ours_UNet
#loss=Elastic+ConsistMSE_loss_0.75
#Augment=ALL
#imglevel=ALL
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference


#######################################################
#net=Ours_UNet
#loss=Elastic+CosineContrastiveNoExp_loss_0.75
#Augment=ALL
#imglevel=ALL
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --RampupEpoch $RampupEpoch --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference



