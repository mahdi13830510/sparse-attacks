| Mask | U, 25% | U, 50% | T, 25% | T, 50% |
|---|---|---|---|---|
| Random mask | 24.8 (124/500) | - | - | - |
| Grad-CAM mask | 52.0 (260/500) | - | 22.2 (111/500) | 56.2 (281/500) |
| Learned, Grad-CAM init | - | - | - | - |
| Learned, random init | - | - | - | - |

Targeted Grad-CAM variants (ablation):

| Score for Grad-CAM | T, 25% | T, 50% |
|---|---|---|
| true class z_y | 22.2 (111/500) | 56.2 (281/500) |
| target class z_t | 10.0 (50/500) | 29.4 (147/500) |
| margin z_t - z_y | 4.2 (21/500) | 17.4 (87/500) |
| learned, margin init | - | - |
| dense (rho = 100%), U / T | - | - |

All runs:

{'name': 'gradcam_untargeted_rho25_layer2', 'split': 'val', 'attack': 'gradcam', 'goal': 'untargeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'true', 'cam_layer': 'layer2', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.2619999945163727, 'n_success': 131, 'clean_acc': 0.9388, 'seconds': 24.712913274765015}
{'name': 'gradcam_untargeted_rho25_layer3', 'split': 'val', 'attack': 'gradcam', 'goal': 'untargeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'true', 'cam_layer': 'layer3', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.36399999260902405, 'n_success': 182, 'clean_acc': 0.9388, 'seconds': 24.530290603637695}
{'name': 'gradcam_untargeted_rho25', 'split': 'val', 'attack': 'gradcam', 'goal': 'untargeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'true', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.5199999809265137, 'n_success': 260, 'clean_acc': 0.9388, 'seconds': 23.60816264152527}
{'name': 'random_untargeted_rho25', 'split': 'val', 'attack': 'random', 'goal': 'untargeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'true', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.24799999594688416, 'n_success': 124, 'clean_acc': 0.9388, 'seconds': 24.316855669021606}
{'name': 'gradcam_targeted_rho25_cam-true', 'split': 'val', 'attack': 'gradcam', 'goal': 'targeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'true', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.22200000286102295, 'n_success': 111, 'clean_acc': 0.9388, 'seconds': 24.335765600204468}
{'name': 'gradcam_targeted_rho50_cam-true', 'split': 'val', 'attack': 'gradcam', 'goal': 'targeted', 'rho': 0.5, 'k': 512, 'init': None, 'targeted_cam': 'true', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.5619999766349792, 'n_success': 281, 'clean_acc': 0.9388, 'seconds': 24.11417579650879}
{'name': 'gradcam_targeted_rho25_cam-target', 'split': 'val', 'attack': 'gradcam', 'goal': 'targeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'target', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.10000000149011612, 'n_success': 50, 'clean_acc': 0.9388, 'seconds': 24.470402717590332}
{'name': 'gradcam_targeted_rho50_cam-target', 'split': 'val', 'attack': 'gradcam', 'goal': 'targeted', 'rho': 0.5, 'k': 512, 'init': None, 'targeted_cam': 'target', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.2939999997615814, 'n_success': 147, 'clean_acc': 0.9388, 'seconds': 24.228167057037354}
{'name': 'gradcam_targeted_rho25_cam-margin', 'split': 'val', 'attack': 'gradcam', 'goal': 'targeted', 'rho': 0.25, 'k': 256, 'init': None, 'targeted_cam': 'margin', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.041999999433755875, 'n_success': 21, 'clean_acc': 0.9388, 'seconds': 24.061928033828735}
{'name': 'gradcam_targeted_rho50_cam-margin', 'split': 'val', 'attack': 'gradcam', 'goal': 'targeted', 'rho': 0.5, 'k': 512, 'init': None, 'targeted_cam': 'margin', 'cam_layer': 'layer4', 'eps': 0.00784313725490196, 'steps': 50, 'mask_steps': 0, 'grad_budget': 50, 'n': 500, 'asr': 0.17399999499320984, 'n_success': 87, 'clean_acc': 0.9388, 'seconds': 24.248679876327515}
