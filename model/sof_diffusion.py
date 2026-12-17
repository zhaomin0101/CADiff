from .diffusion_dit_moe import GaussianDiffusion
from .model import model as FusionModel


def build_sar_model():
    return GaussianDiffusion(
        model=FusionModel(
            depth=5,
            input_size=128,
            hidden_size=256,
            patch_size=4,
            in_channels=6,
            num_heads=4,
            cond_in_channels=10,
            sar_channels=2,
            pretrained_raft_path=None,
        ),
        image_size=128,
        timesteps=1000,
        sampling_timesteps=1,
        objective='pred_x0',
        ddim_sampling_eta=0.0,
        lambda_distill=0.01,
        lambda_flow=0.05,
    )
