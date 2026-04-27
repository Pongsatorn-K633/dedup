"""Print torch / CUDA / GPU info for the active environment."""

import torch

print(f"torch            : {torch.__version__}")
print(f"cuda available   : {torch.cuda.is_available()}")
print(f"cuda (torch)     : {torch.version.cuda}")
print(f"cudnn            : {torch.backends.cudnn.version()}")

if torch.cuda.is_available():
    print(f"device count     : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  [{i}] {props.name} "
              f"({props.total_memory / 1024**3:.1f} GB, "
              f"compute {props.major}.{props.minor})")
