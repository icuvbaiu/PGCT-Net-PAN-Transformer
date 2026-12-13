import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineCNN(nn.Module):
    """Exact baseline from train_demo(1).py."""

    def __init__(self, num_bands: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(num_bands + 1, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1)
        self.conv3 = nn.Conv2d(64, num_bands, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, mosaic: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        mosaic_reshape = F.pixel_unshuffle(mosaic, downscale_factor=4)
        mosaic_interp = F.interpolate(mosaic_reshape, scale_factor=8, mode="bilinear", align_corners=False)
        x = torch.cat((mosaic_interp, pan), dim=1)
        y = self.conv3(self.relu(self.conv2(self.relu(self.conv1(x)))))
        y = y + pan.mean(dim=1, keepdim=True).repeat(1, mosaic_interp.shape[1], 1, 1)
        return y


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResUNet(nn.Module):
    """Multi-scale Residual U-Net baseline (PDF pp. 35-42)."""

    def __init__(self, num_bands: int = 16, base_dim: int = 48):
        super().__init__()
        self.head = nn.Conv2d(num_bands + 1, base_dim, 3, 1, 1)
        self.enc1 = nn.Sequential(ResBlock(base_dim), ResBlock(base_dim))
        self.down1 = nn.Conv2d(base_dim, base_dim * 2, 2, 2, 0)
        self.enc2 = nn.Sequential(ResBlock(base_dim * 2), ResBlock(base_dim * 2))
        self.down2 = nn.Conv2d(base_dim * 2, base_dim * 4, 2, 2, 0)
        self.bottleneck = nn.Sequential(ResBlock(base_dim * 4), ResBlock(base_dim * 4))

        self.up2 = nn.ConvTranspose2d(base_dim * 4, base_dim * 2, 2, 2, 0)
        self.fuse2 = nn.Conv2d(base_dim * 4, base_dim * 2, 1, 1, 0)
        self.dec2 = nn.Sequential(ResBlock(base_dim * 2), ResBlock(base_dim * 2))

        self.up1 = nn.ConvTranspose2d(base_dim * 2, base_dim, 2, 2, 0)
        self.fuse1 = nn.Conv2d(base_dim * 2, base_dim, 1, 1, 0)
        self.dec1 = nn.Sequential(ResBlock(base_dim), ResBlock(base_dim))

        self.tail = nn.Conv2d(base_dim, num_bands, 3, 1, 1)

    def forward(self, mosaic: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        ms_unshuffle = F.pixel_unshuffle(mosaic, 4)
        ms_interp = F.interpolate(ms_unshuffle, scale_factor=8, mode="bilinear", align_corners=False)
        x = torch.cat([ms_interp, pan], dim=1)

        f1 = self.enc1(self.head(x))
        f2 = self.enc2(self.down1(f1))
        b = self.bottleneck(self.down2(f2))

        d2 = self.dec2(self.fuse2(torch.cat([self.up2(b), f2], dim=1)))
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(d2), f1], dim=1)))
        pan_base = pan.repeat(1, ms_interp.shape[1], 1, 1)
        return pan_base + self.tail(d1)


class LayerNorm2d(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)


def window_partition(x: torch.Tensor, win: int) -> torch.Tensor:
    # x: (B, H, W, C) -> (B*nW, win*win, C)
    B, H, W, C = x.shape
    x = x.view(B, H // win, win, W // win, win, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win * win, C)


def window_reverse(windows: torch.Tensor, win: int, H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Shifted-window spatial self-attention or PAN-guided cross-attention."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 8, shift_size: int = 0, cross: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.win = window_size
        self.shift = shift_size
        self.cross = cross
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.norm_q = LayerNorm2d(dim)
        if cross:
            self.norm_kv = LayerNorm2d(dim)
            self.to_q = nn.Linear(dim, dim, bias=True)
            self.to_kv = nn.Linear(dim, dim * 2, bias=True)
        else:
            self.to_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.ls = nn.Parameter(torch.ones(1, dim, 1, 1) * (0.1 if cross else 1.0))

        # Relative position bias table
        self.rel_pos_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

        coords = torch.arange(window_size)
        grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij"))  # 2, Wh, Ww
        coords_flat = torch.flatten(grid, 1)
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # 2, N, N
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        rel_pos_index = rel_coords.sum(-1)
        self.register_buffer("rel_pos_index", rel_pos_index)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor = None) -> torch.Tensor:
        B, C, H, W = x_q.shape
        q_in = self.norm_q(x_q).permute(0, 2, 3, 1)  # B, H, W, C

        pad_r = (self.win - W % self.win) % self.win
        pad_b = (self.win - H % self.win) % self.win
        if pad_r > 0 or pad_b > 0:
            q_in = F.pad(q_in, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = q_in.shape[1], q_in.shape[2]

        if self.shift > 0:
            q_in = torch.roll(q_in, shifts=(-self.shift, -self.shift), dims=(1, 2))

        q_win = window_partition(q_in, self.win)  # nW*B, N, C
        nWB, N, _ = q_win.shape

        if self.cross:
            assert x_kv is not None
            kv_in = self.norm_kv(x_kv).permute(0, 2, 3, 1)
            if pad_r > 0 or pad_b > 0:
                kv_in = F.pad(kv_in, (0, 0, 0, pad_r, 0, pad_b))
            if self.shift > 0:
                kv_in = torch.roll(kv_in, shifts=(-self.shift, -self.shift), dims=(1, 2))
            kv_win = window_partition(kv_in, self.win)

            q = self.to_q(q_win).view(nWB, N, self.num_heads, C // self.num_heads).transpose(1, 2)
            kv = self.to_kv(kv_win).view(nWB, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
        else:
            qkv = self.to_qkv(q_win).view(nWB, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        rel_bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = F.softmax(attn + rel_bias.unsqueeze(0), dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(nWB, N, C)
        out = self.proj(out)
        out = window_reverse(out, self.win, Hp, Wp)

        if self.shift > 0:
            out = torch.roll(out, shifts=(self.shift, self.shift), dims=(1, 2))
        if pad_r > 0 or pad_b > 0:
            out = out[:, :H, :W, :]

        return x_q + self.ls * out.permute(0, 3, 1, 2).contiguous()


class SpectralAttention(nn.Module):
    """Restormer-style Multi-DConv Head Transposed (Channel/Spectral) Self-Attention."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm = LayerNorm2d(dim)
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=False)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y = self.norm(x)
        qkv = self.qkv_dw(self.qkv(y))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(B, self.num_heads, C // self.num_heads, H * W)
        k = k.view(B, self.num_heads, C // self.num_heads, H * W)
        v = v.view(B, self.num_heads, C // self.num_heads, H * W)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).view(B, C, H, W)
        return x + self.project_out(out)


class GatedDConvFFN(nn.Module):
    """Gated-DConv Feed-Forward Network (GDFN) from Restormer."""

    def __init__(self, dim: int, ffn_expansion: float = 2.0):
        super().__init__()
        hidden = int(dim * ffn_expansion)
        self.norm = LayerNorm2d(dim)
        self.proj_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=False)
        self.proj_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dwconv(self.proj_in(self.norm(x)))
        x1, x2 = y.chunk(2, dim=1)
        return x + self.proj_out(F.gelu(x1) * x2)


class SSCTBlock(nn.Module):
    """Spatial-Spectral Cross-Attention Transformer Block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        use_cross_attn: bool = True,
        use_spatial_self_attn: bool = False,
        use_spectral_attn: bool = True,
    ):
        super().__init__()
        self.cross_attn = (
            WindowAttention(dim, num_heads, window_size, shift_size, cross=True) if use_cross_attn else None
        )
        self.spatial_attn = (
            WindowAttention(dim, num_heads, window_size, shift_size, cross=False) if use_spatial_self_attn else None
        )
        self.spectral_attn = SpectralAttention(dim, num_heads) if use_spectral_attn else None
        self.ffn = GatedDConvFFN(dim, ffn_expansion=2.0)

    def forward(self, x_ms: torch.Tensor, x_pan: torch.Tensor = None) -> torch.Tensor:
        if self.cross_attn is not None and x_pan is not None:
            x_ms = self.cross_attn(x_ms, x_pan)
        if self.spatial_attn is not None:
            x_ms = self.spatial_attn(x_ms)
        if self.spectral_attn is not None:
            x_ms = self.spectral_attn(x_ms)
        x_ms = self.ffn(x_ms)
        return x_ms


class PANSpatialGate(nn.Module):
    """Lightweight PAN-guided spatial feature transform (SFT) modulation at full resolution."""

    def __init__(self, dim: int):
        super().__init__()
        self.gen = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim * 2, 1, 1, 0),
        )

    def forward(self, x: torch.Tensor, pan_feat: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.gen(pan_feat).chunk(2, dim=1)
        return x * (1.0 + torch.tanh(gamma)) + beta


class SSCTNet(nn.Module):
    """
    Spatial-Spectral Cross-Attention Transformer UNet (SSCT-Net).
    Also supports ablation modes:
      - swin_only: spatial shifted-window self-attention only (concat input)
      - restormer_only: spectral/channel self-attention only (concat input)
      - ssct (ours): phase-aligned residual MS stem + PAN spatial gate & window cross-attn
                     + shifted-window spatial self-attn + spectral self-attn + GDFN
    """

    def __init__(
        self,
        num_bands: int = 16,
        base_dim: int = 32,
        depths=(1, 2, 2),
        use_phase_up: bool = True,
        use_cross_attn: bool = True,
        use_spatial_self_attn: bool = True,
        use_spectral_attn: bool = True,
        dual_branch: bool = True,
    ):
        super().__init__()
        self.num_bands = num_bands
        self.dual_branch = dual_branch
        self.use_phase_up = use_phase_up
        dims = [base_dim, base_dim * 2, base_dim * 4]
        heads = [2, 4, 8]

        if use_phase_up:
            # Phase-aligned residual correction on top of ms_base
            self.ms_phase_up = nn.Sequential(
                nn.Conv2d(num_bands, num_bands * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(num_bands, num_bands * 4, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.GELU(),
                nn.Conv2d(num_bands, num_bands * 4, 3, 1, 1),
                nn.PixelShuffle(2),
            )
            nn.init.zeros_(self.ms_phase_up[-2].weight)
            nn.init.zeros_(self.ms_phase_up[-2].bias)
        else:
            self.ms_phase_up = None

        if dual_branch:
            # Jointly fuse phase-aligned MS and PAN at Stage 1, plus parallel PAN pyramid for multi-scale Cross-Attn
            self.ms_stem = nn.Conv2d(num_bands + 1, dims[0], 3, 1, 1)
            self.pan_s1 = nn.Sequential(
                nn.Conv2d(1, dims[0], 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(dims[0], dims[0], 3, 1, 1),
            )
            self.pan_s2 = nn.Sequential(
                nn.Conv2d(dims[0], dims[1], 3, 2, 1),
                nn.GELU(),
                nn.Conv2d(dims[1], dims[1], 3, 1, 1),
            )
            self.pan_s3 = nn.Sequential(
                nn.Conv2d(dims[1], dims[2], 3, 2, 1),
                nn.GELU(),
                nn.Conv2d(dims[2], dims[2], 3, 1, 1),
            )
        else:
            self.concat_stem = nn.Conv2d(num_bands + 1, dims[0], 3, 1, 1)

        def make_stage(dim, h, depth=2, allow_win=True):
            return nn.ModuleList([
                SSCTBlock(
                    dim=dim,
                    num_heads=h,
                    window_size=8,
                    shift_size=0 if i % 2 == 0 else 4,
                    use_cross_attn=(use_cross_attn and dual_branch and allow_win),
                    use_spatial_self_attn=(use_spatial_self_attn and allow_win),
                    use_spectral_attn=use_spectral_attn,
                )
                for i in range(depth)
            ])

        self.enc1 = make_stage(dims[0], heads[0], depth=depths[0], allow_win=False)
        self.down1 = nn.Conv2d(dims[0], dims[1], 4, 2, 1)

        self.enc2 = make_stage(dims[1], heads[1], depth=depths[1], allow_win=True)
        self.down2 = nn.Conv2d(dims[1], dims[2], 4, 2, 1)

        self.bottleneck = make_stage(dims[2], heads[2], depth=depths[2], allow_win=True)

        self.up2 = nn.Sequential(nn.Conv2d(dims[2], dims[1] * 4, 1, 1, 0), nn.PixelShuffle(2))
        self.reduce2 = nn.Conv2d(dims[1] * 2, dims[1], 1, 1, 0)
        self.dec2 = make_stage(dims[1], heads[1], depth=depths[1], allow_win=True)

        self.up1 = nn.Sequential(nn.Conv2d(dims[1], dims[0] * 4, 1, 1, 0), nn.PixelShuffle(2))
        self.reduce1 = nn.Conv2d(dims[0] * 2, dims[0], 1, 1, 0)
        self.dec1 = make_stage(dims[0], heads[0], depth=depths[0], allow_win=False)

        self.refine = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dims[0], num_bands, 3, 1, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def _run_stage(self, stage: nn.ModuleList, x: torch.Tensor, p: torch.Tensor = None) -> torch.Tensor:
        for blk in stage:
            x = blk(x, p)
        return x

    def forward(self, mosaic: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        ms_unshuffle = F.pixel_unshuffle(mosaic, 4)
        ms_base = F.interpolate(ms_unshuffle, scale_factor=8, mode="bilinear", align_corners=False)
        ms_aligned = ms_base + self.ms_phase_up(ms_unshuffle) if self.ms_phase_up is not None else ms_base

        if self.dual_branch:
            x1 = self.ms_stem(torch.cat([ms_aligned, pan], dim=1))
            p1 = self.pan_s1(pan)
            p2 = self.pan_s2(p1)
            p3 = self.pan_s3(p2)
        else:
            x1 = self.concat_stem(torch.cat([ms_aligned, pan], dim=1))
            p1 = p2 = p3 = None

        e1 = self._run_stage(self.enc1, x1, p1)
        e2 = self._run_stage(self.enc2, self.down1(e1), p2)
        b = self._run_stage(self.bottleneck, self.down2(e2), p3)

        d2 = self.reduce2(torch.cat([self.up2(b), e2], dim=1))
        d2 = self._run_stage(self.dec2, d2, p2)

        d1 = self.reduce1(torch.cat([self.up1(d2), e1], dim=1))
        d1 = self._run_stage(self.dec1, d1, p1)

        pan_base = pan.repeat(1, self.num_bands, 1, 1)
        return pan_base + self.refine(d1)


def build_model(name: str, num_bands: int = 16) -> nn.Module:
    if name == "baseline_cnn":
        return BaselineCNN(num_bands=num_bands)
    if name == "resunet":
        return ResUNet(num_bands=num_bands, base_dim=32)
    if name == "swin_demosaic":
        return SSCTNet(
            num_bands=num_bands,
            base_dim=32,
            use_phase_up=False,
            use_cross_attn=False,
            use_spatial_self_attn=True,
            use_spectral_attn=False,
            dual_branch=False,
        )
    if name == "restormer_demosaic":
        return SSCTNet(
            num_bands=num_bands,
            base_dim=32,
            use_phase_up=False,
            use_cross_attn=False,
            use_spatial_self_attn=False,
            use_spectral_attn=True,
            dual_branch=False,
        )
    if name == "ssct_no_phase":
        return SSCTNet(
            num_bands=num_bands,
            base_dim=32,
            use_phase_up=False,
            use_cross_attn=True,
            use_spatial_self_attn=False,
            use_spectral_attn=True,
            dual_branch=True,
        )
    if name == "ssct_no_spec":
        return SSCTNet(
            num_bands=num_bands,
            base_dim=32,
            use_phase_up=True,
            use_cross_attn=True,
            use_spatial_self_attn=False,
            use_spectral_attn=False,
            dual_branch=True,
        )
    if name == "ssct_no_cross":
        return SSCTNet(
            num_bands=num_bands,
            base_dim=32,
            use_phase_up=True,
            use_cross_attn=False,
            use_spatial_self_attn=False,
            use_spectral_attn=True,
            dual_branch=False,
        )
    if name in ("ssct", "ssct_full"):
        return SSCTNet(
            num_bands=num_bands,
            base_dim=32,
            use_phase_up=True,
            use_cross_attn=True,
            use_spatial_self_attn=False,
            use_spectral_attn=True,
            dual_branch=True,
        )
    raise ValueError(f"Unknown model name: {name}")
