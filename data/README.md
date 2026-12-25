# Data

The images are not included. They were supplied for the original project without a source or licence, and the class names match public waste-image collections that were partly gathered from the web.

To use your own images, make one folder per class:

```text
images/
  cardboard/  paper/  metal/  plastic/  green-glass/  clothes/  shoes/
```

Then run `python train.py --images images`. Files are read by content, so a PNG saved as `.jpg` still loads. Check the licence of any public dataset you download.

## What the original set contained

| Class | Files |
| --- | --- |
| Metal | 718 |
| Cardboard | 630 |
| Green glass | 629 |
| Paper | 615 |
| Plastic | 615 |
| Clothes | 610 |
| Shoes | 590 |
| **Total** | **4,407** |

Fifteen files were exact repeats of another image and were removed before splitting, leaving 4,392.
