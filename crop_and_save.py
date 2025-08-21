# import os
# import numpy as np

# class RandomCrop:
#     def __init__(self, output_size):
#         self.output_size = output_size

#     def __call__(self, eeg):
#         d = eeg.shape[1]
#         new_d = self.output_size
#         if new_d >= d:
#             raise ValueError("output_size exceeds the sample length")
#         start = np.random.randint(0, d - new_d)
#         stop = start + self.output_size
#         return eeg[:, start:stop]

# # Set parameters
# input_root = "C:\\Users\\aritr\\Desktop\\SemV\\GutHib\\Capstone\\eeg-music-challenge-icassp-2025-baselines\\preprocessed"
# output_root = "C:\\Users\\aritr\\Desktop\\SemV\\GutHib\\Capstone\\eeg-music-challenge-icassp-2025-baselines\\preprocessed_cropped"
# crop_size = 1280  # Change if needed

# cropper = RandomCrop(crop_size)

# for subdir, dirs, files in os.walk(input_root):
#     # Compute corresponding output directory
#     rel_path = os.path.relpath(subdir, input_root)
#     out_dir = os.path.join(output_root, rel_path)
#     os.makedirs(out_dir, exist_ok=True)
#     for file in files:
#         if file.endswith(".npy"):
#             in_path = os.path.join(subdir, file)
#             out_path = os.path.join(out_dir, file)
#             eeg = np.load(in_path)
#             try:
#                 cropped = cropper(eeg)
#                 np.save(out_path, cropped)
#                 print(f"Saved cropped: {out_path}")
#             except Exception as e:
#                 print(f"Skipping {in_path}: {e}")

import numpy as np
import sys

output_root = "C:\\Users\\aritr\\Desktop\\SemV\\GutHib\\Capstone\\eeg-music-challenge-icassp-2025-baselines\\preprocessed\\train\\1036331628_eeg.npy"

l = np.load(output_root)
print(l.shape)


