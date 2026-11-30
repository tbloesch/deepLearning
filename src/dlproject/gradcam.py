"""Grad-CAM: which image regions drove the prediction?"""
import torch
import torch.nn.functional as F


def grad_cam(model, image, target_class=None, layer=None):
    """Return (heatmap as HxW numpy array in [0, 1], class used) for one normalised image tensor (3, H, W)."""
    layer = layer or model.layer4[-1]
    store = {}

    def forward_hook(module, inputs, output):
        store['activations'] = output
        output.register_hook(lambda grad: store.__setitem__('gradients', grad))

    handle = layer.register_forward_hook(forward_hook)
    model.eval()
    device = next(model.parameters()).device
    try:
        output = model(image.unsqueeze(0).to(device))
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        model.zero_grad()
        output[0, target_class].backward()
        gradients = store['gradients']
        activations = store['activations']
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[1:], mode='bilinear')
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()[0, 0], target_class
    finally:
        handle.remove()