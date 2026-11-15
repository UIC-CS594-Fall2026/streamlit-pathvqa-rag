import json

import torch

devices = ['auto']
if torch.cuda.is_available():
    devices.append('cuda')
mps_backend = getattr(torch.backends, 'mps', None)
if mps_backend is not None and mps_backend.is_available():
    devices.append('mps')
devices.append('cpu')
print(json.dumps(devices))
