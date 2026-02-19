import torch
from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer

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
    results_folder = '...',
    train_batch_size = 30,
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

trainer.load("377")
trainer.train()


