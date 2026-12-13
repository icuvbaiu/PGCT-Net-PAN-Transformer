import os
import pickle
import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


MSFA_4X4 = np.array([
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
], dtype=np.int64)

# Same spectral response curve as train_demo(1).py
DEFAULT_SPE_RES = np.array(
    [1., 1., 2., 4., 8., 9., 10., 12., 16., 12., 10., 9., 7., 3., 2., 1.],
    dtype=np.float32,
)
DEFAULT_SPE_RES = DEFAULT_SPE_RES / DEFAULT_SPE_RES.sum()


def crop_to_patch(img: np.ndarray, size: int, stride: int):
    H, W = img.shape[:2]
    patches = []
    for h in range(0, H, stride):
        for w in range(0, W, stride):
            if h + size <= H and w + size <= W:
                patches.append(img[h:h + size, w:w + size, :])
    return patches


def msfa_filter(data: np.ndarray, msfa_k: np.ndarray = MSFA_4X4) -> np.ndarray:
    H, W, B = data.shape
    kh, kw = msfa_k.shape
    assert B == kh * kw, f"Number of bands {B} != MSFA size {kh*kw}"
    assert H % kh == 0 and W % kw == 0, f"Shape {(H, W)} not divisible by {(kh, kw)}"

    msfa_kernel = np.zeros((kh, kw, B), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            msfa_kernel[i, j, int(msfa_k[i, j])] = 1.0
    msfa_map = np.tile(msfa_kernel, (H // kh, W // kw, 1))
    mosaic = np.sum(data * msfa_map, axis=-1, keepdims=True)
    return mosaic


class CAVEDemosaicDataset(Dataset):
    """CAVE 16-band hyperspectral demosaicking + pansharpening dataset."""

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        cache_dir: str = "./cache",
        train_size: int = 64,
        stride: int = 32,
        msfa_size: int = 4,
        spatial_ratio: int = 2,
    ):
        assert split in ("train", "val"), f"Unsupported split: {split}"
        os.makedirs(cache_dir, exist_ok=True)
        cache_name = f"{split}_s{train_size}_st{stride}.pkl" if split == "train" else "val_full.pkl"
        cache_path = os.path.join(cache_dir, cache_name)

        if not os.path.exists(cache_path):
            self.mosaic, self.pan, self.hrms, self.names = [], [], [], []
            split_dir = os.path.join(data_root, split)
            img_names = sorted(os.listdir(split_dir))
            print(f"[Dataset] Generating {split} cache from {split_dir} ({len(img_names)} images)...")

            align = msfa_size * spatial_ratio
            for name in tqdm(img_names, desc=f"Prep {split}"):
                mat = scio.loadmat(os.path.join(split_dir, name))
                hrms = mat["b"]
                h_crop = (hrms.shape[0] // align) * align
                w_crop = (hrms.shape[1] // align) * align
                hrms_16 = hrms[:h_crop, :w_crop, 12:28].astype(np.float32)

                # Downsample 2x via avg_pool2d then MSFA 4x4 sampling
                ms_tensor = torch.from_numpy(hrms_16).permute(2, 0, 1).unsqueeze(0)
                lrms_tensor = torch.nn.functional.avg_pool2d(ms_tensor, spatial_ratio, spatial_ratio)
                lrms = lrms_tensor[0].permute(1, 2, 0).numpy()
                mosaic = msfa_filter(lrms, MSFA_4X4)

                # Simulate PAN
                pan = np.sum(hrms_16 * DEFAULT_SPE_RES, axis=-1, keepdims=True)

                if split == "train":
                    m_patches = crop_to_patch(mosaic, train_size // spatial_ratio, stride // spatial_ratio)
                    p_patches = crop_to_patch(pan, train_size, stride)
                    self.mosaic.extend(m_patches)
                    self.pan.extend(p_patches)
                else:
                    self.mosaic.append(mosaic)
                    self.pan.append(pan)
                    self.hrms.append(hrms_16)
                    self.names.append(name.strip())

            with open(cache_path, "wb") as f:
                pickle.dump([self.mosaic, self.pan, self.hrms, self.names], f)
        else:
            with open(cache_path, "rb") as f:
                self.mosaic, self.pan, self.hrms, self.names = pickle.load(f)

        print(f"[Dataset] Loaded {split}: {len(self.mosaic)} samples from {cache_path}")

    def __len__(self):
        return len(self.mosaic)

    def __getitem__(self, index):
        mosaic = torch.from_numpy(self.mosaic[index].astype(np.float32)).permute(2, 0, 1)
        pan = torch.from_numpy(self.pan[index].astype(np.float32)).permute(2, 0, 1)
        if len(self.hrms) > 0:
            hrms = torch.from_numpy(self.hrms[index].astype(np.float32)).permute(2, 0, 1)
            return mosaic, pan, hrms, self.names[index]
        return mosaic, pan
