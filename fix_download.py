# fix_download.py

import torch
from intrinsic.pipeline import load_models

# monkey patch torch to force CPU
_original_load = torch.hub.load_state_dict_from_url

def cpu_load(*args, **kwargs):
    kwargs["map_location"] = torch.device("cpu")
    return _original_load(*args, **kwargs)

torch.hub.load_state_dict_from_url = cpu_load

print("Downloading weights safely on CPU...")
models = load_models("v2")
print("Done")