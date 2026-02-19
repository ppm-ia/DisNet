H -J contrastive
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --time=5:00:00
#SBATCH --mem=20000

module load cuda
module load conda
conda activate semicurv
Epoch=800
lr=1e-3
bs=48
ssl=FullSup
Dataset=Disloc
Dataset_transfer=Simul 
RunName=real_raw_finetune
RunName_ini=raw
# FullSup Disloc test sur disloc 
# Training : 3 networks (Unet++, Resunet, UnetSinLoc) with 2 loss (Diceloss, Elastic))


#######################################################
net=Ours_UNet
loss=Diceloss
Augment=Affine
imglevel=Initial
path_ckpt_train=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset_transfer"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName_ini"/ckpt/
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName --Ckpt $path_ckpt_train
python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_"$Dataset".py --folder $path_inference


#######################################################
net=Ours_UNet
loss=Elasticloss
Augment=Affine
imglevel=Initial
path_ckpt_train=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset_transfer"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName_ini"/ckpt/
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName --Ckpt $path_ckpt_train
python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_"$Dataset".py --folder $path_inference



#######################################################
net=ResUNet
loss=Diceloss
Augment=Affine
imglevel=Initial
path_ckpt_train=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset_transfer"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName_ini"/ckpt/
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName --Ckpt $path_ckpt_train
python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_"$Dataset".py --folder $path_inference


#######################################################
net=ResUNet
loss=Elasticloss
Augment=Affine
imglevel=Initial
path_ckpt_train=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset_transfer"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName_ini"/ckpt/
path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName --Ckpt $path_ckpt_train
python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
python script_results_metrics_"$Dataset".py --folder $path_inference

#######################################################
#net=UNet_SinusoidLocation
#loss=Diceloss
#Augment=Affine
#imglevel=Initial
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference
#nce

#######################################################
#net=UNet_SinusoidLocation
#loss=Elasticloss
#Augment=Affine
#imglevel=Initial
#path_ckpt=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/ckpt/
#path_inference=/tmpdir/mompiou/semicurv/Results/"$ssl"_"$Dataset"_"$net"_"$loss"_"$Augment"_"$imglevel"_"$RunName"/pred/

#python main.py --Mode train -lr $lr -ep $Epoch -bs $bs --ssl $ssl  --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --RunName $RunName
#python main.py --Mode inference --TargetData $Dataset --net $net --loss $loss  --Augment $Augment --image_level $imglevel --path_inference $path_inference  --Ckpt $path_ckpt --type_img initial
#python script_results_metrics_"$Dataset".py --folder $path_inference




