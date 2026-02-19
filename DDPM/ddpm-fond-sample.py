import torch
from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer
import os
from PIL import Image
import numpy as np

assert torch.cuda.is_available(), "CUDA is not available. Check your environment or SLURM script."

device = torch.device("cuda")

model = Unet(
    dim = 64,
    dim_mults = (1, 2, 4, 8),
    channels = 1,
    flash_attn = True
).to(device)  # move model to GPU

diffusion = GaussianDiffusion(
    model,
    image_size = 256,
    timesteps = 500,
    sampling_timesteps = 500
)

trainer = Trainer(
    diffusion,
    'data/image',
    results_folder = '/tmpdir/m25040mmpf/results-fond',
    train_batch_size = 8,
    train_lr = 8e-5,
    train_num_steps = 1000000,
    gradient_accumulate_every = 2,
    ema_decay = 0.995,
    amp = True,
    save_best_and_latest_only = False,
    save_and_sample_every = 200,
    num_fid_samples = 20,
    calculate_fid = False
)

trainer.load("382")

sampled_images = diffusion.sample(batch_size=100)
samples_root = r"./samples"
os.makedirs(samples_root , exist_ok=True)
len_samples = len(os.listdir(samples_root))
print(sampled_images.shape)
for i in range(sampled_images.size(0)):

	current_image_tensor = sampled_images [i].cpu()
	current_image = np.transpose(current_image_tensor.numpy(),(1,2,0))
	file_name = f"output__image_{i + len_samples}.png"
	im = Image.fromarray((current_image.squeeze() * 255).astype(np.uint8))
	im.save(os.path.join(os.getcwd(),"samples/" + file_name))

print("all samples are save in folder")

