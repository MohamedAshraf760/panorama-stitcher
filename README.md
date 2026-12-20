# Panorama Stitcher

Stitches an ordered sequence of overlapping photos into a seamless, auto-cropped panorama using SIFT feature extraction, Lowe's ratio test, RANSAC homography estimation chained to the center frame, per-channel overlap exposure gain matching, distance-transform feather blending, and largest-rectangle cropping — without relying on OpenCV's black-box `Stitcher` wrapper. Built as a single-file classical computer vision pipeline for CSE381 at MSA University.

![demo](demo.jpg)

## Results

Replace the `[TBD]` values below with the exact summary printed by your Colab / CLI run:

* **Frames stitched:** `3` (`pano_1.jpg`, `pano_2.jpg`, `pano_3.jpg`; anchor: `pano_2.jpg`)
* **Canvas size:** `[TBD] × [TBD]` px (`[TBD]%` non-black) → **Cropped:** `[TBD] × [TBD]` px (`[TBD]%` of canvas kept)

| Image Pair | Keypoints (src, dst) | Ratio Matches | RANSAC Inliers (%) | Median Reprojection Error (`px`) |
| :--- | :---: | :---: | :---: | :---: |
| `pano_1.jpg -> pano_2.jpg` | `([TBD], [TBD])` | `[TBD]` | `[TBD] ([TBD]%)` | `[TBD]` |
| `pano_3.jpg -> pano_2.jpg` | `([TBD], [TBD])` | `[TBD]` | `[TBD] ([TBD]%)` | `[TBD]` |

**Overlap exposure gain matching (BGR):**
* `pano_1.jpg`: `([TBD], [TBD], [TBD])`
* `pano_3.jpg`: `([TBD], [TBD], [TBD])`

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/panorama-stitcher.git](https://github.com/MohamedAshraf760/panorama-stitcher.git)
cd panorama-stitcher
pip install -r requirements.txt
python panorama_stitcher.py --images pano_1.jpg pano_2.jpg pano_3.jpg
```
Optional tuning flags:
```bash
python panorama_stitcher.py --images pano_1.jpg pano_2.jpg pano_3.jpg --ratio 0.70 --ransac-thresh 3.5 --no-gain-match
```
Outputs written to `outputs/`: `panorama_full.jpg`, `panorama_cropped.jpg`, and `panorama_panel.jpg`.

## What I learned
[TBD — note how well the overlap matched, whether gain matching reduced brightness seams, and any foreground parallax or black-corner cropping trade-offs you saw on your test scene.]

## Built with
Python · OpenCV · NumPy

## License
MIT
