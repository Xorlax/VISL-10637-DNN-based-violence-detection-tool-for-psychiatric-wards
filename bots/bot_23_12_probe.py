"""Cluster GPU probe for bot_23_12: does batch 16 / 18 / 20 fit at 25 frames, 256x455, and how
long does one training step take? One process per batch size (a failed size doesn't spoil the
next). Usage (inside a Slurm job): python bot_23_12_probe.py [batch ...]
"""
import subprocess
import sys
import time

PROJECT = "/ugproj/visl-prj10637"

if len(sys.argv) > 1 and sys.argv[1] == "--one":
    sys.path.insert(0, PROJECT)
    import torch  # type: ignore[import-not-found,import-untyped]
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn  # type: ignore
    from utils import build_model, load_config
    batch = int(sys.argv[2])
    cfg = load_config(f"{PROJECT}/config_rose.yaml")
    dev = torch.device("cuda")
    model = build_model(dict(cfg, pretrained=False)).to(dev).train()
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler()
    h, w = cfg["input_size"]
    x = torch.randn(batch, cfg["n_segment"], 3, h, w, device=dev)
    y = torch.randint(0, 2, (batch,), device=dev)
    try:
        for k in range(12):
            if k == 2:
                torch.cuda.synchronize()
                start = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update_parameters(model)
        torch.cuda.synchronize()
        step = (time.time() - start) / 10
        print(f"batch {batch}: FITS, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}, "
              f"{step * 1000:.0f} ms per step = {step / batch * 1000:.1f} ms per clip "
              f"({torch.cuda.get_device_name(0)})", flush=True)
    except torch.OutOfMemoryError:
        print(f"batch {batch}: OUT OF MEMORY", flush=True)
else:
    for b in sys.argv[1:] or ["16", "18", "20"]:
        subprocess.run([sys.executable, __file__, "--one", b], check=False)
