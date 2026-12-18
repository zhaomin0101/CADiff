import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
from timm.layers import DropPath
from einops import rearrange
import torch.nn.functional as F
from .CSGM import CSGM

class MoEGate(nn.Module):
    def __init__(self, embed_dim, num_experts=16, num_experts_per_tok=2, aux_loss_alpha=0.01):
        super().__init__()
        self.top_k = num_experts_per_tok
        self.n_routed_experts = num_experts
        self.alpha = aux_loss_alpha
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, embed_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        scores = F.linear(hidden_states, self.weight, None).softmax(dim=-1)

        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        aux_loss = None
        if self.training and self.alpha > 0.0:
            mask_ce = F.one_hot(topk_idx.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)
            pi = scores.mean(0)
            aux_loss = (pi * ce * self.n_routed_experts).sum() * self.alpha
        return topk_idx, topk_weight, aux_loss

class AddAuxiliaryLoss(torch.autograd.Function):
    """
    The trick function of adding auxiliary (aux) loss, 
    which includes the gradient of the aux loss during backpropagation.
    """
    @staticmethod
    def forward(ctx, x, loss):
        assert loss.numel() == 1
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = None
        if ctx.required_aux_loss:
            grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
        return grad_output, grad_loss

from typing import Optional, Type, Union

class MoeMLP(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            act_layer: Type[nn.Module] = nn.GELU,
            drop: float = 0.,
            norm_layer: Optional[Type[nn.Module]] = None,
            bias: bool = True,
            device=None,
            dtype=None,
    ):
        super().__init__()
        dd = {'device': device, 'dtype': dtype}
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=bias, **dd)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(intermediate_size, **dd) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=bias, **dd)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

class SparseMoeBlock(nn.Module):
    """
    A mixed expert module containing shared experts.
    """
    def __init__(self, embed_dim, mlp_ratio=4, num_experts=16, num_experts_per_tok=2, pretraining_tp=2):
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        #self.experts = nn.ModuleList([MoeMLP(hidden_size = embed_dim, intermediate_size = int(mlp_ratio * embed_dim), pretraining_tp=pretraining_tp) for i in range(num_experts)])
        self.experts = nn.ModuleList([MoeMLP(
                hidden_size=embed_dim//2, 
                intermediate_size=int(mlp_ratio * embed_dim//2), 
            ) for i in range(num_experts)])
        self.gate = MoEGate(embed_dim=embed_dim//2, num_experts=num_experts, num_experts_per_tok=num_experts_per_tok)
        self.n_shared_experts = 2
        self.register_buffer('expert_counts', torch.full((num_experts,), 1.0 / num_experts))
        self.register_buffer('aux_loss_value', torch.zeros(1))
        self.shared_norm = nn.LayerNorm(embed_dim // 2)
        self.shared_experts = MoeMLP(
            hidden_size=embed_dim // 2,
            intermediate_size=int(mlp_ratio * embed_dim // 2),
        )
        self.norm_fusion = nn.LayerNorm(embed_dim)
        self.proj_fusion = nn.Linear(embed_dim, embed_dim)

    def get_monitoring_stats(self):
        return {
            'aux_loss': self.aux_loss_value.item(),
            'expert_usage_dist': self.expert_counts.detach().cpu().tolist(),
        }

    def _dispatch_experts(self, flat_x, flat_expert_indices, flat_expert_weights, counts_gpu):
        order = flat_expert_indices.argsort()
        token_idxs = order // self.num_experts_per_tok
        sorted_tokens = flat_x[token_idxs]
        sorted_weights = flat_expert_weights[order].unsqueeze(-1)

        counts = counts_gpu.tolist()
        chunks = torch.split(sorted_tokens, counts, dim=0)

        expert_outs = []
        for count, expert, chunk in zip(counts, self.experts, chunks):
            if count == 0:
                continue
            expert_outs.append(expert(chunk))

        sorted_out = torch.cat(expert_outs, dim=0)
        sorted_out = sorted_out * sorted_weights.to(sorted_out.dtype)
        expert_cache = torch.zeros_like(flat_x, dtype=sorted_out.dtype)
        expert_cache.index_add_(0, token_idxs, sorted_out)
        return expert_cache.to(flat_x.dtype)

    def forward(self, hidden_states):
        bsz, seq_len, _ = hidden_states.shape

        hidden_spa, hidden_sha = torch.chunk(hidden_states, 2, dim=-1)

        topk_idx, topk_weight, aux_loss = self.gate(hidden_spa)

        flat_hidden_spa = hidden_spa.reshape(-1, hidden_spa.shape[-1])
        flat_topk_idx = topk_idx.reshape(-1)
        flat_topk_weight = topk_weight.reshape(-1)

        counts_gpu = torch.bincount(flat_topk_idx, minlength=self.num_experts)

        if self.training:
            with torch.no_grad():
                usage = counts_gpu.float() / counts_gpu.sum()
                self.expert_counts.mul_(0.9).add_(usage, alpha=0.1)
                self.aux_loss_value.copy_(aux_loss.detach().reshape_as(self.aux_loss_value))

        y_spa = self._dispatch_experts(
            flat_hidden_spa, flat_topk_idx, flat_topk_weight, counts_gpu
        ).view(bsz, seq_len, -1)
        if self.training:
            y_spa = AddAuxiliaryLoss.apply(y_spa, aux_loss)

        y_sha = self.shared_experts(hidden_sha)
        y_sha = self.shared_norm(y_sha)

        out = torch.cat([y_spa, y_sha], dim=-1)
        out = self.norm_fusion(out)
        out = self.proj_fusion(out)
        return out


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
    
class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=True),
            nn.Sigmoid()
        )
        self.process = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1)
        )
    def forward(self, x):
        res = self.process(x)
        y = self.avg_pool(res)
        z = self.conv_du(y)
        return z * res + x

class Refine(nn.Module):
    def __init__(self, n_feat, out_channel):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, 3, padding=1),
            ChannelAttention(n_feat),
            nn.Conv2d(n_feat, out_channel, 3, padding=1)
        )

    def forward(self, x):
        return self.main(x)

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class SpatialACor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=32, num_channels=dim)
        self.affine_gen = nn.Conv2d(dim, dim * 2, kernel_size=1) # 改为1x1效率更高
        nn.init.constant_(self.affine_gen.weight, 0)
        nn.init.constant_(self.affine_gen.bias, 0)

    def forward(self, x, cond):
        B, N, C = x.shape
        h = w = int(math.sqrt(N))
        to_2d = lambda feat: rearrange(feat, 'b (h w) c -> b c h w', h=h, w=w)
        
        x_2d = to_2d(x)
        cond_2d = to_2d(cond)
        gamma, beta = self.affine_gen(cond_2d).chunk(2, dim=1)
        out = gamma * self.gn(x_2d) + beta + x_2d
        
        return rearrange(out, 'b c h w -> b (h w) c')

class CrossAttention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            attn_drop=0.,
            proj_drop=0.,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, SAR=None):
        B, N, C = x.shape
        # BNC -> BNH(C/H) -> BHN(C/H)
        q = self.wq(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # BNC -> BNH(C/H) -> BHN(C/H)
        k = self.wk(SAR).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # BNC -> BNH(C/H) -> BHN(C/H)
        v = self.wv(SAR).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # BHN(C/H) @ BH(C/H)N -> BHNN
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # (BHNN @ BHN(C/H)) -> BHN(C/H) -> BNH(C/H) -> BNC
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    
class CrossAttentionBlock(nn.Module):
    def __init__(
            self,
            hidden_size,
            num_heads,
            proj_drop=0.,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.norm_x = norm_layer(hidden_size)
        self.norm_SAR = norm_layer(hidden_size)
        self.spatial_attn = CrossAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.spatial_acor = SpatialACor(hidden_size)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.acor_scale = nn.Sequential(nn.SiLU(),nn.Linear(hidden_size, 1))

    def forward(self, x, c, SAR):
        shift_ca, scale_ca, gate_ca = self.adaLN_modulation(c).chunk(3, dim=1)
        B, N, M = x.shape

        x_ln = modulate(self.norm_x(x), shift_ca, scale_ca)
        SAR = self.norm_SAR(SAR)

        # cross attention on spatial dimension
        res_cross = self.drop_path(self.spatial_attn(x_ln, SAR))
        res_cross = self.spatial_acor(res_cross, SAR)
        scale = torch.sigmoid(self.acor_scale(c))  # (B, 1)
        res_cross = scale.unsqueeze(1) * res_cross

        res_cross = gate_ca.unsqueeze(1) * res_cross
        x = x + res_cross
        return x

class SpatialBlock(nn.Module):
    """
    A SpatialBlock with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa = self.adaLN_modulation(c).chunk(3, dim=1)
        B, N, M = x.shape
        attn = self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        attn = gate_msa.unsqueeze(1) * attn
        x = x + attn
        return x
    
class ConditionTS_Block(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, if_cross_attention=True, num_experts=8, num_experts_per_tok=2,
        pretraining_tp=2):
        super().__init__()
        self.ifCrossAttention = if_cross_attention
        if if_cross_attention:
            self.cross_attn = CrossAttentionBlock(hidden_size, num_heads)
        self.SpatialBlock = SpatialBlock(hidden_size, num_heads)
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        #self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.moe = SparseMoeBlock(hidden_size, mlp_ratio, num_experts = num_experts, 
                                  num_experts_per_tok = num_experts_per_tok, pretraining_tp = pretraining_tp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )

    def forward(self, x, c, SAR):
        if self.ifCrossAttention:
            x = self.cross_attn(x, c, SAR)
        x = self.SpatialBlock(x, c)
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(3, dim=1)
        x = x + gate_mlp.unsqueeze(1) * self.moe(modulate(self.norm(x), shift_mlp, scale_mlp))
        return x

class FinalLayer(nn.Module):
    """
    The final layer of the fusion model.
    """
    def __init__(self, hidden_size, patch_size):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * 32, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x
    
class model(nn.Module):
    def __init__(self, input_size=128, patch_size=4, in_channels=6, cond_in_channels=18, 
                 hidden_size=256, depth=3, num_heads=4, mlp_ratio=0.5, 
                 learned_sinusoidal_cond=False, self_condition=False, pretrained_raft_path=None,
                 sar_channels=6):
        super().__init__()
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.learned_sinusoidal_cond = learned_sinusoidal_cond
        # Embedders
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels*2, hidden_size)
        self.cond_embedder = PatchEmbed(input_size, patch_size, cond_in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.time_embed = nn.Parameter(torch.zeros(1, hidden_size), requires_grad=False)
        self.time_drop = nn.Dropout(p=0)
        self.raft_aligner = CSGM(sar_channels=sar_channels, opt_channels=in_channels)
        #self._load_pretrained_raft(pretrained_raft_path)
        # Positional Embeddings (fixed)
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
        
        # Blocks
        self.blocks = nn.ModuleList([
            ConditionTS_Block(hidden_size, num_heads, mlp_ratio) for _ in range(depth)
        ])
        
        # Output
        self.refine = Refine(32, in_channels)
        self.final_layer = FinalLayer(hidden_size, patch_size)
        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.hidden_size, int(self.x_embedder.num_patches**0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.SpatialBlock.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.SpatialBlock.adaLN_modulation[-1].bias, 0)
            if block.ifCrossAttention:
                nn.init.constant_(block.cross_attn.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.cross_attn.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        p = self.patch_size
        h = w = int(x.shape[1]**.5)
        # (B, L, P*P*C) -> (B, C, H, W)
        x = rearrange(x, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', h=h, w=w, p1=p, p2=p)
        return x

    def forward(self, C0, C1, F0, cloudy_or_x, x_or_t, t=None):
        if t is None:
            cloudy = None
            x = cloudy_or_x
            t = x_or_t
        else:
            cloudy = cloudy_or_x
            x = x_or_t

        # 1. Input Embedding
        B, C, H, W = x.shape
        F0_aligned_all = self.raft_aligner(C0, C1, F0) #L1
        F0_aligned = F0_aligned_all[-1]
        if cloudy is None:
            base = C1
            x = torch.cat([x, F0_aligned], dim=1)
        else:
            mask = (cloudy < -0.9999)
            cloudy = torch.where(mask, F0_aligned, cloudy)
            base = cloudy
            x = torch.cat([x, cloudy], dim=1)
        x = self.x_embedder(x) + self.pos_embed
        
        # timestep embedding
        t = t.to(x.device)  
        t = self.t_embedder(t)  # (B, M)
        c = t
        x = rearrange(x, 'b n m -> (b n) m', b=B)
        x = x + self.time_embed
        x = self.time_drop(x)
        x = rearrange(x, '(b n) m -> b n m', b=B)
        cond = torch.cat([C0, F0, C1], dim=1) 
        
        cond = self.cond_embedder(cond) + self.pos_embed  # ((B T), N, M), where N = H * W / patch_size ** 2
        cond = rearrange(cond, 'b n m -> (b n) m', b=B)
        cond = cond + self.time_embed
        cond = self.time_drop(cond)
        cond = rearrange(cond, '(b n) m -> b n m', b=B)

        for i, block in enumerate(self.blocks):
            x = block(x, c, cond)
            if i == 1:
                align_block_feat = x  # 第 2 层 DiT block 特征用于大模型蒸馏对齐
        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        x = self.refine(x) + base
        return x, align_block_feat, F0_aligned_all

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb



__all__ = ['model']
