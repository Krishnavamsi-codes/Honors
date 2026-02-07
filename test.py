"""
Copyright (C) 2019 NVIDIA Corporation.  
All rights reserved.
Licensed under the CC BY-NC-SA 4.0 license
"""

import os
from collections import OrderedDict
import torch

import data
from options.test_options import TestOptions
from models.pix2pix_model import Pix2PixModel
from util.visualizer import Visualizer
from util import html

# ------------------------
# Parse options
# ------------------------
opt = TestOptions().parse()
opt.isTrain = False   # IMPORTANT: test mode

# ------------------------
# Create dataloader
# ------------------------
dataloader = data.create_dataloader(opt)

# ------------------------
# Load model
# ------------------------
model = Pix2PixModel(opt)

if len(opt.gpu_ids) > 0:
    model = model.cuda()

model.eval()

# ------------------------
# Visualizer
# ------------------------
visualizer = Visualizer(opt)

# ------------------------
# Create HTML webpage
# ------------------------
web_dir = os.path.join(
    opt.results_dir,
    opt.name,
    f"{opt.phase}_{opt.which_epoch}"
)

webpage = html.HTML(
    web_dir,
    f"Experiment = {opt.name}, Phase = {opt.phase}, Epoch = {opt.which_epoch}"
)

# ------------------------
# Inference loop
# ------------------------
for i, data_i in enumerate(dataloader):
    if i * opt.batchSize >= opt.how_many:
        break

    with torch.no_grad():
        # ECGAN inference: ONE image + ONE edge map
        fake_image, edge_pred = model(data_i, mode='inference')

    img_paths = data_i['path']

    for b in range(fake_image.shape[0]):
        print(f"processing image... {img_paths[b]}")

        visuals = OrderedDict([
            ('input_label', data_i['label'][b]),
            ('synthesized_edge', edge_pred[b]),
            ('synthesized_image', fake_image[b]),
        ])

        visualizer.save_images(
            webpage,
            visuals,
            img_paths[b:b + 1]
        )

# ------------------------
# Save HTML
# ------------------------
webpage.save()
print(f"Results saved to {web_dir}")
