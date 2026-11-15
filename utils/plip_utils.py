from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def resolve_device(device='auto'):
    mps_available = (
        hasattr(torch.backends, 'mps')
        and torch.backends.mps.is_available()
    )
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if mps_available:
            return torch.device('mps')
        return torch.device('cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA was requested but is not available. Install a CUDA-enabled PyTorch build '
            'and verify that the NVIDIA driver is available.'
        )
    if device == 'mps' and not mps_available:
        raise RuntimeError(
            'MPS was requested but is not available in this PyTorch build or on this system.'
        )
    if device not in {'cpu', 'cuda', 'mps'}:
        raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'mps'")
    return torch.device(device)

def _projected_features(output):
    if hasattr(output, 'pooler_output'):
        features = output.pooler_output
    elif hasattr(output, 'image_embeds'):

        features = output.image_embeds
    elif hasattr(output, 'text_embeds'):
        features = output.text_embeds
    elif isinstance(output, (tuple, list)):

        features = output[1] if len(output) > 1 else output[0]
    else:

        features = output

    if not isinstance(features, torch.Tensor):
        raise TypeError(
            'Unexpected output from CLIP feature extractor: '
            f"{type(output).__name__}, could not locate a feature tensor."
        )
    return features

class PLIPEncoder:

    def __init__(self, model_name='vinid/plip', device='auto', num_threads=1):
        self.device = resolve_device(device)
        if self.device.type == 'cpu':
            torch.set_num_threads(max(1, int(num_threads)))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:

                pass

        print(
            f"Loading PLIP {model_name!r} on {self.device}, "
            f"torch={torch.__version__}...",
            flush=True,
        )
        print('PLIP stage 1/2: load processor', flush=True)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        print('PLIP stage 2/2: load model weights', flush=True)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print('PLIP model loaded.', flush=True)

    @staticmethod
    def _normalize(features):
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    @torch.inference_mode()
    def encode_images(self, image_paths, batch_size=1):
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')

        batches = []
        total = len(image_paths)
        for start in range(0, total, batch_size):
            paths = image_paths[start:start + batch_size]
            images = []
            for path in paths:
                with Image.open(Path(path)) as image:
                    images.append(image.convert('RGB').copy())

            inputs = self.processor(images=images, return_tensors='pt')
            pixel_values = inputs['pixel_values'].to(self.device)

            output = self.model.get_image_features(pixel_values=pixel_values)
            features = _projected_features(output)
            features = self._normalize(features)
            batches.append(features.cpu().numpy().astype('float32'))

            done = min(start + len(paths), total)
            print(f"PLIP image embeddings: {done}/{total}", flush=True)

        if not batches:
            return np.empty((0, self.model.config.projection_dim), dtype=np.float32)
        return np.concatenate(batches, axis=0).astype('float32')

    @torch.inference_mode()
    def encode_text(self, texts, batch_size=32):
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')

        batches = []
        total = len(texts)
        for start in range(0, total, batch_size):
            batch = texts[start:start + batch_size]
            inputs = self.processor(
                text=batch, return_tensors='pt', padding=True, truncation=True
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            output = self.model.get_text_features(
                input_ids=inputs['input_ids'],
                attention_mask=inputs.get('attention_mask'),
            )
            features = _projected_features(output)
            features = self._normalize(features)
            batches.append(features.cpu().numpy().astype('float32'))

            done = min(start + len(batch), total)
            print(f"PLIP text embeddings: {done}/{total}", flush=True)

        if not batches:
            return np.empty((0, self.model.config.projection_dim), dtype=np.float32)
        return np.concatenate(batches, axis=0).astype('float32')
