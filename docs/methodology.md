# Methodology

## Cleaning before splitting

Every image is decoded, turned the right way up, converted to RGB and hashed. Hashing pixels rather than file bytes catches copies saved in another format. Repeats are removed before the split, so the same picture cannot appear in both training and test data. If one image carries two labels, the run stops.

This catches exact repeats only. Near-identical photos of the same object could still sit on both sides of the split.

## Architectures

| Model | Convolution filters | Kernel | Head | Parameters |
| --- | --- | --- | --- | --- |
| CNN-1 reference | 32, 64 | 3×3 | Global average pooling | 28,615 |
| CNN-2 width | 64, 128 | 3×3 | Global average pooling | 93,063 |
| CNN-3 depth | 32, 64, 128 | 3×3 | Global average pooling | 110,663 |
| CNN-4 kernel | 32, 64 | 5×5 | Global average pooling | 62,919 |
| CNN-5 flatten | 32, 64 | 3×3 | Flatten | 25,710,535 |

All use 224×224 images, a 128-unit dense layer, 30% dropout, RMSprop at 0.001, batches of 32, up to 50 epochs, and early stopping after eight epochs without improvement. Training images are randomly flipped, rotated and zoomed.

Three of the five were still improving at 50 epochs, so their scores may understate them.

## Tuning

Five changes to CNN-3 were tried one at a time: a lower learning rate, more dropout, batch normalisation, Adam, and lighter augmentation. A change had to raise validation macro F1 by more than 0.005 to be kept. None did, so CNN-3 was kept as it was. The tuning runs are recorded in `reports/original_run/tuning_comparison.csv`; the code here reproduces the architecture runs only.

## Test use

The test images were scored once, after the model had been chosen.
