import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from .prithvi_mae import PrithviMAE


class PrithviDistillationLoss(nn.Module):

    def __init__(
        self,
        config_path,
        checkpoint_path,
        student_dim=256,
        teacher_dim=1024,
        teacher_layers=(11, 17, 23),
    ):
        super().__init__()
        self.teacher_layers = teacher_layers
        self.teacher, cfg = self._load_prithvi(config_path, checkpoint_path)

        self.register_buffer("mean", torch.tensor(cfg['mean']).view(1, 6, 1, 1, 1))
        self.register_buffer("std", torch.tensor(cfg['std']).view(1, 6, 1, 1, 1))

        self.projector = nn.Sequential(
            nn.Linear(student_dim, teacher_dim),
            nn.SiLU(),
            nn.Linear(teacher_dim, teacher_dim),
            nn.SiLU(),
            nn.Linear(teacher_dim, teacher_dim),
        )

    def _load_prithvi(self, config_path, checkpoint_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)['pretrained_cfg']

        model = PrithviMAE(
            img_size=cfg['img_size'],
            patch_size=cfg['patch_size'],
            in_chans=cfg['in_chans'],
            num_frames=cfg['num_frames'],
            embed_dim=cfg['embed_dim'],
            depth=cfg['depth'],
            num_heads=cfg['num_heads'],
            decoder_embed_dim=cfg['decoder_embed_dim'],
            decoder_depth=cfg['decoder_depth'],
            decoder_num_heads=cfg['decoder_num_heads'],
            mlp_ratio=cfg['mlp_ratio'],
        )

        state_dict = torch.load(checkpoint_path, map_location='cpu')
        state_dict = state_dict.get('model', state_dict)
        for k in list(state_dict.keys()):
            if 'pos_embed' in k:
                del state_dict[k]

        model.load_state_dict(state_dict, strict=False)
        del model.decoder 
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model, cfg

    def preprocess(self, image_dit):
        x = (image_dit + 1.0) / 2.0 * 10000.0
        x = F.interpolate(x, size=(256, 256), mode='bicubic', align_corners=False)
        x = x.unsqueeze(2)
        return (x - self.mean) / self.std

    def forward(self, zs_tilde, raw_gt_6ch, w_t=None):
        with torch.no_grad():
            x_teacher = self.preprocess(raw_gt_6ch)
            all_layers = self.teacher.forward_features(x_teacher)
            layer_feats = [
                F.normalize(all_layers[idx][:, 1:, :], dim=-1)
                for idx in self.teacher_layers
            ]
            g_norm = F.normalize(torch.stack(layer_feats, dim=0).mean(dim=0), dim=-1)

        b, n, c = zs_tilde.shape
        h = w = int(n ** 0.5)
        zs_pooled = (
            F.avg_pool2d(zs_tilde.transpose(1, 2).reshape(b, c, h, w), kernel_size=2, stride=2)
            .flatten(2)
            .transpose(1, 2)
        )
        p_norm = F.normalize(self.projector(zs_pooled), dim=-1)
        
        loss_per_sample = -(p_norm * g_norm).sum(dim=-1).mean(dim=-1)
        if w_t is not None:
            loss_per_sample = loss_per_sample * w_t.to(loss_per_sample.dtype)
        return loss_per_sample.mean()
