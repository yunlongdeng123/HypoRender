"""Optional additive L1 term for the static adjoint only, in a fresh legacy S1 run."""
def static_road_term(package,cam,mask,coefficient=0.8):
    # Add only to routed in code/train.py. Never modify valid_pixels, depth, or the full loss.
    assert cam.raw%5!=4 and cam.camera_name in ('CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
    assert tuple(mask.shape)==(320,480) and str(mask.dtype)=='torch.bool'
    x=package['render_s']
    assert tuple(x.shape)==(3,320,480)
    # info['gt'] was zeroed on invalid pixels by base_loss.
    return coefficient*((x-cam.original_image.to(x)).abs()*mask.to(device=x.device)[None]).mean()

