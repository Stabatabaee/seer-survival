import torch

def freeze_torch_module(m: torch.nn.Module) -> torch.nn.Module:
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m

@torch.no_grad()
def encode_cvae_features(model, x_tensor, mc_samples: int, device: str):
    """
    Calls your CVAE encode/forward feature path under no_grad.
    Keep all randomness controlled outside if needed (torch.manual_seed).
    """
    model = model.to(device)
    x_tensor = x_tensor.to(device)
    # You already have logic elsewhere that produces z_mu/z_sd + MC stats.
    # This wrapper just enforces no_grad + eval.
    return model.extract_features(x_tensor, mc_samples=mc_samples)  # adapt to your API
