import math
from random import random
from functools import partial
from collections import namedtuple
from torch import nn
import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from tqdm.auto import tqdm

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def identity(t, *args, **kwargs):
    return t

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)

def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model,
        *,
        image_size,
        timesteps=1000,
        sampling_timesteps=None,
        loss_type='l1',
        objective='pred_noise',
        beta_schedule='cosine',
        p2_loss_weight_gamma=0.0,  
        p2_loss_weight_k=1,
        ddim_sampling_eta=1.0,
        lambda_distill=0.01,
        lambda_flow=0.05,
    ):
        super().__init__()
        self.model = model
        self.channels = 6
        self.self_condition = False
        self.image_size = image_size

        self.objective = objective
        self.lambda_distill = lambda_distill
        self.lambda_flow = lambda_flow

        betas = (
            linear_beta_schedule(timesteps)
            if beta_schedule == 'linear'
            else cosine_beta_schedule(timesteps)
        )

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        (timesteps,) = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        # sampling related parameters

        self.sampling_timesteps = default(
            sampling_timesteps, timesteps
        )  

        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        register_buffer = lambda name, val: self.register_buffer(
            name, val.to(torch.float32)
        )

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer(
            'sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod)
        )
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1.0 - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        register_buffer(
            'sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1)
        )


        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )


        register_buffer('posterior_variance', posterior_variance)

        register_buffer(
            'posterior_log_variance_clipped',
            torch.log(posterior_variance.clamp(min=1e-20)),
        )
        register_buffer(
            'posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        register_buffer(
            'posterior_mean_coef2',
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )


        register_buffer(
            'p2_loss_weight',
            (p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod))
            ** -p2_loss_weight_gamma,
        )

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0
        ) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _call_model(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        t,
        cloudy_img_02=None,
    ):
        if cloudy_img_02 is None:
            return self.model(
                coarse_img_01, coarse_img_02, fine_img_01, noisy_fine_img_02, t
            )
        return self.model(
            coarse_img_01, coarse_img_02, fine_img_01, cloudy_img_02, noisy_fine_img_02, t
        )

    def model_predictions(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        t,
        x_self_cond=None,
        clip_x_start=False,
        cloudy_img_02=None,
    ):
        model_output, _, _ = self._call_model(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            noisy_fine_img_02,
            t,
            cloudy_img_02=cloudy_img_02,
        )
        maybe_clip = (
            partial(torch.clamp, min=-1.0, max=1.0) if clip_x_start else identity
        )

        if self.objective == 'pred_noise':
            pred_noise = model_output
            x_start = self.predict_start_from_noise(noisy_fine_img_02, t, pred_noise)
            x_start = maybe_clip(x_start)

        elif self.objective == 'pred_x0':
            x_start = model_output
            x_start = maybe_clip(x_start)
            pred_noise = self.predict_noise_from_start(noisy_fine_img_02, t, x_start)

        return ModelPrediction(pred_noise, x_start)

    def p_mean_variance(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        t,
        x_self_cond=None,
        clip_denoised=True,
        cloudy_img_02=None,
    ):
        preds = self.model_predictions(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            noisy_fine_img_02,
            t,
            x_self_cond,
            cloudy_img_02=cloudy_img_02,
        )
        x_start = preds.pred_x_start

        if clip_denoised:
            x_start.clamp_(-1.0, 1.0)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
            x_start=x_start, x_t=noisy_fine_img_02, t=t
        )
        return model_mean, posterior_variance, posterior_log_variance, x_start

    @torch.no_grad()
    def p_sample(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        t: int,
        x_self_cond=None,
        clip_denoised=True,
        cloudy_img_02=None,
    ):
        b, *_, device = *noisy_fine_img_02.shape, noisy_fine_img_02.device
        batched_times = torch.full(
            (noisy_fine_img_02.shape[0],),
            t,
            device=noisy_fine_img_02.device,
            dtype=torch.long,
        )
        model_mean, _, model_log_variance, x_start = self.p_mean_variance(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            noisy_fine_img_02,
            t=batched_times,
            x_self_cond=x_self_cond,
            clip_denoised=clip_denoised,
            cloudy_img_02=cloudy_img_02,
        )
        noise = (
            torch.randn_like(noisy_fine_img_02) if t > 0 else 0.0
        )  
        pred_img = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_img, x_start

    @torch.no_grad()
    def p_sample_loop(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        cloudy_img_02=None,
    ):
       

        x_start = None

        for t in tqdm(
            reversed(range(0, self.num_timesteps)),
            desc='sampling loop time step',
            total=self.num_timesteps,
        ):
            self_cond = x_start if self.self_condition else None
            noisy_fine_img_02, x_start = self.p_sample(
                coarse_img_01,
                coarse_img_02,
                fine_img_01,
                noisy_fine_img_02,
                t,
                self_cond,
                cloudy_img_02=cloudy_img_02,
            )

        return noisy_fine_img_02

    @torch.no_grad()
    def ddim_sample(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        noisy_fine_img_02,
        clip_denoised=True,
        cloudy_img_02=None,
    ):
        batch, device, total_timesteps, sampling_timesteps, eta, objective = (
            noisy_fine_img_02.shape[0],
            self.betas.device,
            self.num_timesteps,
            self.sampling_timesteps,
            self.ddim_sampling_eta,
            self.objective,
        )

        times = torch.linspace(
            -1, total_timesteps - 1, steps=sampling_timesteps + 1
        )  
        times = list(reversed(times.int().tolist()))
        time_pairs = list(
            zip(times[:-1], times[1:])
        )  

        x_start = None

        for time, time_next in tqdm(time_pairs, desc='sampling loop time step'):
            time_cond = torch.full((batch,), time, device=device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None
            pred_noise, x_start, *_ = self.model_predictions(
                coarse_img_01,
                coarse_img_02,
                fine_img_01,
                noisy_fine_img_02,
                time_cond,
                self_cond,
                clip_x_start=clip_denoised,
                cloudy_img_02=cloudy_img_02,
            )

            if time_next < 0:
                noisy_fine_img_02 = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]

            sigma = (
                eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            )
            c = (1 - alpha_next - sigma**2).sqrt()

            noise = torch.randn_like(noisy_fine_img_02)

            noisy_fine_img_02 = (
                x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise
            )

        return noisy_fine_img_02

    @torch.no_grad()
    def sample(self, coarse_img_01, coarse_img_02, fine_img_01, cloudy_img_02=None):
        noisy_fine_img_02 = torch.randn_like(fine_img_01)
        sample_fn = (
            self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        )
        return sample_fn(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            noisy_fine_img_02,
            cloudy_img_02=cloudy_img_02,
        )

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    @property
    def loss_fn(self):
        return F.l1_loss if self.loss_type == 'l1' else F.mse_loss

    def compute_alignment_loss(self, predictions, target, t=None, gamma=0.8):
        """Compare each CSGM output with the target."""
        preds = torch.stack(predictions, dim=0)
        target_expanded = target.unsqueeze(0).expand_as(preds)
        loss_per_batch = self.loss_fn(preds, target_expanded, reduction='none').mean(dim=(2, 3, 4))
        if t is not None:
            p2_weight = extract(self.p2_loss_weight, t, target.shape).flatten()
            loss_per_batch = loss_per_batch * p2_weight.unsqueeze(0)

        indices = torch.arange(len(predictions) - 1, -1, -1, device=preds.device, dtype=preds.dtype)
        gamma_weights = (gamma ** indices).view(-1, 1)
        gamma_weights = gamma_weights / gamma_weights.sum()
        return (loss_per_batch * gamma_weights).mean(dim=1).sum()

    def p_losses(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        fine_img_02,
        t,
        noise=None,
        distill_criterion=None,
        cloudy_img_02=None,
    ):
        b, c, h, w = fine_img_02.shape
        noise = default(noise, lambda: torch.randn_like(fine_img_02))


        noisy_fine_img_02 = self.q_sample(x_start=fine_img_02, t=t, noise=noise)

        model_out, zs_tilde, flow_out = self._call_model(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            noisy_fine_img_02,
            t,
            cloudy_img_02=cloudy_img_02,
        )
        
        target = noise if self.objective == 'pred_noise' else fine_img_02

        diffusion_loss = self.loss_fn(model_out, target, reduction='none')
        diffusion_loss = reduce(diffusion_loss, 'b ... -> b (...)', 'mean')
        diffusion_loss = diffusion_loss * extract(self.p2_loss_weight, t, diffusion_loss.shape)
        diffusion_loss = diffusion_loss.mean()

        flow_loss = self.lambda_flow * self.compute_alignment_loss(flow_out, fine_img_02)

        if distill_criterion is not None:
            w_t = 0.2 + 0.8 * (1.0 - t.float() / self.num_timesteps)
            distill_loss = self.lambda_distill * distill_criterion(zs_tilde, fine_img_02, w_t=w_t)
        else:
            distill_loss = torch.zeros((), device=fine_img_02.device, dtype=diffusion_loss.dtype)

        return diffusion_loss, distill_loss, flow_loss

    def forward(
        self,
        coarse_img_01,
        coarse_img_02,
        fine_img_01,
        *rest,
        distill_criterion=None,
    ):
        cloudy_img_02, fine_img_02 = (None, rest[0]) if len(rest) == 1 else rest
        b = coarse_img_01.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=coarse_img_01.device).long()

        return self.p_losses(
            coarse_img_01,
            coarse_img_02,
            fine_img_01,
            fine_img_02,
            t,
            distill_criterion=distill_criterion,
            cloudy_img_02=cloudy_img_02,
        )
