import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.optical_flow as optical_flow
from torchvision.ops import Conv2dNormActivation
from torch import Tensor


class CorrBlock(nn.Module):
    def __init__(self, num_levels: int = 4, radius: int = 4):
        super().__init__()
        self.num_levels = num_levels
        self.radius = radius
        self.out_channels = num_levels * (2 * radius + 1) ** 2

    def _compute_corr_volume(self, fmap1, fmap2):
        batch_size, num_channels, h, w = fmap1.shape
        fmap1_flat = fmap1.view(batch_size, num_channels, h * w)
        fmap2_flat = fmap2.view(batch_size, num_channels, h * w)
        corr_volume = torch.matmul(fmap1_flat.transpose(1, 2), fmap2_flat)
        corr_volume = corr_volume.view(batch_size, h, w, 1, h, w)
        return corr_volume / math.sqrt(num_channels)

    def build_pyramid(self, fmap1, fmap2):
        corr_volume = self._compute_corr_volume(fmap1, fmap2)
        batch_size, h, w, num_channels, _, _ = corr_volume.shape
        corr_volume = corr_volume.reshape(batch_size * h * w, num_channels, h, w)
        corr_pyramid = [corr_volume]
        for _ in range(self.num_levels - 1):
            corr_volume = F.avg_pool2d(corr_volume, kernel_size=2, stride=2)
            corr_pyramid.append(corr_volume)
        return corr_pyramid

    def index_pyramid(self, corr_pyramid, centroids_coords):
        neighborhood_side_len = 2 * self.radius + 1
        di = torch.linspace(-self.radius, self.radius, neighborhood_side_len, device=centroids_coords.device, dtype=centroids_coords.dtype)
        dj = torch.linspace(-self.radius, self.radius, neighborhood_side_len, device=centroids_coords.device, dtype=centroids_coords.dtype)
        delta = torch.stack(torch.meshgrid(di, dj, indexing="ij"), dim=-1)
        delta = delta.view(1, neighborhood_side_len, neighborhood_side_len, 2)
        batch_size, _, h, w = centroids_coords.shape
        centroids_coords = centroids_coords.permute(0, 2, 3, 1).reshape(batch_size * h * w, 1, 1, 2)
        indexed_pyramid = []
        for corr_volume in corr_pyramid:
            sampling_coords = centroids_coords + delta
            w_lvl, h_lvl = corr_volume.shape[-1], corr_volume.shape[-2]
            x_norm = 2.0 * sampling_coords[..., 0] / max(w_lvl - 1, 1) - 1.0
            y_norm = 2.0 * sampling_coords[..., 1] / max(h_lvl - 1, 1) - 1.0
            sampling_coords_norm = torch.stack([x_norm, y_norm], dim=-1)
            indexed_corr_volume = F.grid_sample(corr_volume, sampling_coords_norm, align_corners=True, mode="bilinear")
            indexed_pyramid.append(indexed_corr_volume.view(batch_size, h, w, -1))
            centroids_coords = centroids_coords / 2
        return torch.cat(indexed_pyramid, dim=-1).permute(0, 3, 1, 2).contiguous()

def coords_grid(
    batch: int,
    ht: int,
    wd: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    y, x = torch.meshgrid(
        torch.arange(ht, device=device, dtype=dtype),
        torch.arange(wd, device=device, dtype=dtype),
        indexing="ij",
    )
    coords = torch.stack([x, y], dim=0)
    return coords.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()


class SemanticMotionEncoder(nn.Module):
    """重写的 MotionEncoder，动态支持 opt_channels"""
    def __init__(self, in_channels_corr, opt_channels, corr_layers=(256, 192), flow_layers=(128, 64), out_channels=128):
        super().__init__()
        self.convcorr1 = Conv2dNormActivation(in_channels_corr, corr_layers[0], norm_layer=None, kernel_size=1)
        self.convcorr2 = Conv2dNormActivation(corr_layers[0], corr_layers[1], norm_layer=None, kernel_size=3)
        self.convflow1 = Conv2dNormActivation(opt_channels, flow_layers[0], norm_layer=None, kernel_size=7)
        self.convflow2 = Conv2dNormActivation(flow_layers[0], flow_layers[1], norm_layer=None, kernel_size=3)
        self.conv = Conv2dNormActivation(
            corr_layers[-1] + flow_layers[-1], out_channels - opt_channels, norm_layer=None, kernel_size=3
        )
        self.out_channels = out_channels

    def forward(self, flow, corr_features):
        corr = self.convcorr2(self.convcorr1(corr_features))
        flow_orig = flow
        flow = self.convflow2(self.convflow1(flow))
        corr_flow = self.conv(torch.cat([corr, flow], dim=1))
        return torch.cat([corr_flow, flow_orig], dim=1)

class SemanticFlowHead(nn.Module):
    def __init__(self, in_channels, hidden_size, opt_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_size, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_size, opt_channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x)))

class QuarterMaskPredictor(nn.Module):
    def __init__(self, in_channels, hidden_size, multiplier=0.25):
        super().__init__()
        self.convrelu = Conv2dNormActivation(in_channels, hidden_size, norm_layer=None, kernel_size=3)
        self.conv = nn.Conv2d(hidden_size, 4 * 4 * 9, 1, padding=0)
        self.multiplier = multiplier

    def forward(self, x):
        return self.multiplier * self.conv(self.convrelu(x))

class CSGM(nn.Module):
    def __init__(self, sar_channels=2, opt_channels=6):
        super().__init__()
        self.base_raft = optical_flow.raft_large(weights=None, progress=False)
        self.sar_projection = nn.Conv2d(sar_channels, 3, kernel_size=1)
        
        self.corr_block = CorrBlock(num_levels=4, radius=4)
        
        self.base_raft.update_block.motion_encoder = SemanticMotionEncoder(
            in_channels_corr=self.corr_block.out_channels,  # 324
            opt_channels=opt_channels,                      # 6
            corr_layers=(256, 192),
            flow_layers=(128, 64),
            out_channels=128
        )
        
        self.base_raft.update_block.flow_head = SemanticFlowHead(
            in_channels=128, 
            hidden_size=256, 
            opt_channels=opt_channels
        )
        
        self.base_raft.mask_predictor = QuarterMaskPredictor(
            in_channels=128, 
            hidden_size=256
        )
        
        for m in self.base_raft.feature_encoder.layer3.modules():
            if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                m.stride = (1, 1)
        for m in self.base_raft.context_encoder.layer3.modules():
            if isinstance(m, nn.Conv2d) and m.stride == (2, 2):
                m.stride = (1, 1)

    def convex_upsample_features_quarter(self, feat, mask):
        N, C, H, W = feat.shape
        mask = mask.view(N, 1, 9, 4, 4, H, W)
        mask = torch.softmax(mask, dim=2)
        
        up_feat = F.unfold(feat, kernel_size=3, padding=1)
        up_feat = up_feat.view(N, C, 9, 1, 1, H, W)
        
        up_feat = torch.sum(mask * up_feat, dim=2)
        up_feat = up_feat.permute(0, 1, 4, 2, 5, 3)
        return up_feat.reshape(N, C, 4 * H, 4 * W)

    def forward(self, s1, s2, o1_feat, iters=5):
        s1_3 = self.sar_projection(s1)
        s2_3 = self.sar_projection(s2)
        
        f1 = self.base_raft.feature_encoder(s1_3)
        f2 = self.base_raft.feature_encoder(s2_3)
        corr_pyramid = self.corr_block.build_pyramid(f1, f2)
        
        context = self.base_raft.context_encoder(s1_3) 
        net, inp = torch.split(context, [128, 128], dim=1)
        
      
        o1_feat_1_4 = F.avg_pool2d(o1_feat, 4) if o1_feat.shape[-1] == s1.shape[-1] else o1_feat
        accumulated_delta_f_1_4 = torch.zeros_like(o1_feat_1_4)
        
        o2_preds = []

        coords = coords_grid(f1.shape[0], f1.shape[2], f1.shape[3], device=f1.device, dtype=f1.dtype)
        corr = self.corr_block.index_pyramid(corr_pyramid, coords)

        for _ in range(iters):
            current_state_1_4 = o1_feat_1_4 + accumulated_delta_f_1_4
            net, step_delta_f = self.base_raft.update_block(net, inp, corr, current_state_1_4)
            
            up_mask = self.base_raft.mask_predictor(net)
            
            accumulated_delta_f_1_4 = accumulated_delta_f_1_4 + step_delta_f
            
            up_delta_f = self.convex_upsample_features_quarter(accumulated_delta_f_1_4, up_mask)
            
            o2_feat_est_full = o1_feat + up_delta_f
            
            o2_preds.append(o2_feat_est_full)

        return o2_preds 