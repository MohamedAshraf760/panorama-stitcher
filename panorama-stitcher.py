import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale image so its longest side <= max_dim."""
    h, w = image.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image.copy()
    scale = max_dim / float(largest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def match_and_homography(
    img_src: np.ndarray,
    img_dst: np.ndarray,
    sift: cv2.Feature2D,
    bf: cv2.BFMatcher,
    ratio: float = 0.75,
    ransac_thresh: float = 4.0,
    min_inliers: int = 12,
    max_draw_matches: int = 60,
) -> Tuple[np.ndarray, dict, np.ndarray]:
    """Find homography mapping img_src -> img_dst, diagnostics, and drawn match visual."""
    g_src = cv2.cvtColor(img_src, cv2.COLOR_BGR2GRAY)
    g_dst = cv2.cvtColor(img_dst, cv2.COLOR_BGR2GRAY)

    kp_src, des_src = sift.detectAndCompute(g_src, None)
    kp_dst, des_dst = sift.detectAndCompute(g_dst, None)

    if des_src is None or des_dst is None or len(des_src) < 2 or len(des_dst) < 2:
        raise RuntimeError("Too few visual features detected. Try a more textured scene.")

    raw_knn = bf.knnMatch(des_src, des_dst, k=2)
    good = [
        pair[0]
        for pair in raw_knn
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    if len(good) < 4:
        raise RuntimeError(
            f"Only {len(good)} ratio-tested matches found. Increase overlap to 35-50%."
        )

    src_pts = np.float32([kp_src[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_dst[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if H is None or mask is None:
        raise RuntimeError("RANSAC homography estimation failed.")
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]

    inlier_flags = mask.ravel().astype(bool)
    inlier_count = int(inlier_flags.sum())
    if inlier_count < min_inliers:
        raise RuntimeError(
            f"Only {inlier_count} RANSAC inliers found (need >= {min_inliers}). "
            "Check photo order (left -> center -> right) and overlap."
        )

    proj = cv2.perspectiveTransform(src_pts, H)
    reproj_errs = np.linalg.norm(
        proj[inlier_flags].reshape(-1, 2) - dst_pts[inlier_flags].reshape(-1, 2),
        axis=1,
    )

    inlier_matches = sorted(
        [m for m, keep in zip(good, inlier_flags) if keep],
        key=lambda m: m.distance,
    )
    match_vis = cv2.drawMatches(
        img_src,
        kp_src,
        img_dst,
        kp_dst,
        inlier_matches[:max_draw_matches],
        None,
        matchColor=(0, 230, 60),
        singlePointColor=(180, 180, 180),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    stats = {
        "kp_src": len(kp_src),
        "kp_dst": len(kp_dst),
        "ratio_matches": len(good),
        "inliers": inlier_count,
        "inlier_pct": 100.0 * inlier_count / float(len(good)),
        "median_err_px": float(np.median(reproj_errs)),
    }
    return H, stats, match_vis


def compute_canvas_geometry(
    images: List[np.ndarray], H_to_anchor: List[np.ndarray]
) -> Tuple[np.ndarray, int, int]:
    """Compute translation matrix and output canvas size containing all warped frames."""
    all_corners = []
    for img, H in zip(images, H_to_anchor):
        h, w = img.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(corners, H))

    pts = np.vstack(all_corners).reshape(-1, 2)
    xmin, ymin = np.floor(pts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(pts.max(axis=0)).astype(int)

    out_w = int(xmax - xmin)
    out_h = int(ymax - ymin)
    if out_w <= 0 or out_h <= 0 or max(out_w, out_h) > 8000:
        raise RuntimeError(
            f"Degenerate panorama canvas ({out_w}x{out_h} px). "
            "Check image order (left -> center -> right) and avoid wide camera walks."
        )

    T = np.array([[1.0, 0.0, -float(xmin)], [0.0, 1.0, -float(ymin)], [0.0, 0.0, 1.0]])
    return T, out_w, out_h


def apply_overlap_gain(
    warped_src: np.ndarray,
    mask_src: np.ndarray,
    ref_img: np.ndarray,
    mask_ref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale warped_src BGR channels gently to match ref_img median inside their overlap."""
    overlap = (mask_src > 0) & (mask_ref > 0)
    if int(overlap.sum()) < 5000:
        return warped_src, np.array([1.0, 1.0, 1.0], dtype=np.float32)

    src_med = np.median(warped_src[overlap], axis=0).astype(np.float32)
    ref_med = np.median(ref_img[overlap], axis=0).astype(np.float32)
    gains = np.clip(ref_med / np.maximum(src_med, 1.0), 0.75, 1.35)

    adjusted = warped_src.astype(np.float32) * gains[None, None, :]
    return np.clip(adjusted, 0, 255).astype(np.uint8), gains


def largest_valid_rect(mask_u8: np.ndarray, work_max_dim: int = 400) -> Tuple[int, int, int, int]:
    """Find largest axis-aligned rectangle strictly inside the valid panorama mask."""
    h, w = mask_u8.shape[:2]
    scale = min(1.0, work_max_dim / float(max(h, w)))
    if scale < 1.0:
        sw = max(1, int(round(w * scale)))
        sh = max(1, int(round(h * scale)))
        small = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        sw, sh = w, h
        small = mask_u8

    grid = (small > 0).astype(np.uint8)
    heights = np.zeros(sw, dtype=np.int32)
    best_area = 0
    best = (0, 0, sw, sh)

    for r in range(sh):
        heights = np.where(grid[r] > 0, heights + 1, 0)
        stack: List[Tuple[int, int]] = []
        for c in range(sw + 1):
            cur_h = int(heights[c]) if c < sw else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                sc, hh = stack.pop()
                area = hh * (c - sc)
                if area > best_area:
                    best_area = area
                    best = (sc, r - hh + 1, c, r + 1)
                start = sc
            stack.append((start, cur_h))

    if best_area == 0:
        return 0, 0, w, h

    x0 = int(np.ceil(best[0] * (w / float(sw))))
    y0 = int(np.ceil(best[1] * (h / float(sh))))
    x1 = int(np.floor(best[2] * (w / float(sw))))
    y1 = int(np.floor(best[3] * (h / float(sh))))

    if x1 <= x0 or y1 <= y0:
        return 0, 0, w, h

    pad = max(2, int(round(max(w, h) / 400.0)))
    if (x1 - x0) > 2 * pad and (y1 - y0) > 2 * pad:
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def fit_with_bar(img: np.ndarray, title: str, target_w: int, max_h: int) -> np.ndarray:
    """Scale img to fit within (target_w, max_h) with a labeled top bar."""
    ih, iw = img.shape[:2]
    scale = min(target_w / float(iw), max_h / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    bar_h = 36
    canvas = np.full((nh + bar_h, target_w, 3), 26, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (target_w, bar_h), (42, 42, 42), -1)
    cv2.putText(
        canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA
    )
    x0 = (target_w - nw) // 2
    canvas[bar_h : bar_h + nh, x0 : x0 + nw] = resized
    return canvas


def stitch_sequence(
    image_paths: List[Path],
    out_dir: Path,
    max_dim: int = 1200,
    max_features: int = 2000,
    ratio: float = 0.75,
    ransac_thresh: float = 4.0,
    min_inliers: int = 12,
    gain_match: bool = True,
    max_draw_matches: int = 60,
) -> None:
    raw_imgs = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Could not read image: {p}")
        raw_imgs.append(resize_max_dim(im, max_dim))

    n = len(raw_imgs)
    if n < 2:
        raise ValueError("Provide at least 2 overlapping photos.")

    anchor = n // 2
    sift = cv2.SIFT_create(nfeatures=max_features)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    H_to_anchor: List[Optional[np.ndarray]] = [None] * n
    H_to_anchor[anchor] = np.eye(3, dtype=np.float64)
    match_visuals: List[Tuple[str, np.ndarray]] = []
    pair_logs: List[str] = []

    for i in range(anchor - 1, -1, -1):
        H_step, st, vis = match_and_homography(
            raw_imgs[i],
            raw_imgs[i + 1],
            sift,
            bf,
            ratio=ratio,
            ransac_thresh=ransac_thresh,
            min_inliers=min_inliers,
            max_draw_matches=max_draw_matches,
        )
        H_cur = H_to_anchor[i + 1] @ H_step
        if abs(H_cur[2, 2]) > 1e-12:
            H_cur = H_cur / H_cur[2, 2]
        H_to_anchor[i] = H_cur
        pair_label = f"{image_paths[i].name} -> {image_paths[i + 1].name}"
        match_visuals.append((pair_label, vis))
        pair_logs.append(
            f"{pair_label}: kp=({st['kp_src']}, {st['kp_dst']}) | "
            f"ratio_matches={st['ratio_matches']} | inliers={st['inliers']} "
            f"({st['inlier_pct']:.1f}%) | median_err={st['median_err_px']:.2f} px"
        )

    for i in range(anchor + 1, n):
        H_step, st, vis = match_and_homography(
            raw_imgs[i],
            raw_imgs[i - 1],
            sift,
            bf,
            ratio=ratio,
            ransac_thresh=ransac_thresh,
            min_inliers=min_inliers,
            max_draw_matches=max_draw_matches,
        )
        H_cur = H_to_anchor[i - 1] @ H_step
        if abs(H_cur[2, 2]) > 1e-12:
            H_cur = H_cur / H_cur[2, 2]
        H_to_anchor[i] = H_cur
        pair_label = f"{image_paths[i].name} -> {image_paths[i - 1].name}"
        match_visuals.append((pair_label, vis))
        pair_logs.append(
            f"{pair_label}: kp=({st['kp_src']}, {st['kp_dst']}) | "
            f"ratio_matches={st['ratio_matches']} | inliers={st['inliers']} "
            f"({st['inlier_pct']:.1f}%) | median_err={st['median_err_px']:.2f} px"
        )

    T, out_w, out_h = compute_canvas_geometry(raw_imgs, H_to_anchor)  # type: ignore[arg-type]

    warped_imgs: List[Optional[np.ndarray]] = [None] * n
    warped_masks: List[Optional[np.ndarray]] = [None] * n
    for i, (im, H) in enumerate(zip(raw_imgs, H_to_anchor)):
        M = T @ H  # type: ignore[operator]
        h, w = im.shape[:2]
        warped_imgs[i] = cv2.warpPerspective(im, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
        warped_masks[i] = cv2.warpPerspective(
            np.full((h, w), 255, dtype=np.uint8), M, (out_w, out_h), flags=cv2.INTER_NEAREST
        )

    gain_logs: List[str] = []
    if gain_match:
        for i in range(anchor - 1, -1, -1):
            adj, g = apply_overlap_gain(
                warped_imgs[i], warped_masks[i], warped_imgs[i + 1], warped_masks[i + 1]  # type: ignore[arg-type]
            )
            warped_imgs[i] = adj
            gain_logs.append(f"{image_paths[i].name} BGR gain: ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f})")
        for i in range(anchor + 1, n):
            adj, g = apply_overlap_gain(
                warped_imgs[i], warped_masks[i], warped_imgs[i - 1], warped_masks[i - 1]  # type: ignore[arg-type]
            )
            warped_imgs[i] = adj
            gain_logs.append(f"{image_paths[i].name} BGR gain: ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f})")

    num = np.zeros((out_h, out_w, 3), dtype=np.float32)
    den = np.zeros((out_h, out_w), dtype=np.float32)
    for w_im, w_mk in zip(warped_imgs, warped_masks):
        valid = (w_mk > 127).astype(np.uint8)  # type: ignore[operator]
        dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5).astype(np.float32)
        weights = np.where(valid > 0, dist + 1e-4, 0.0)
        num += w_im.astype(np.float32) * weights[..., None]  # type: ignore[union-attr]
        den += weights

    full_pano = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    valid_union = den > 0
    full_pano[valid_union] = np.clip(
        num[valid_union] / den[valid_union, None], 0, 255
    ).astype(np.uint8)

    union_mask = valid_union.astype(np.uint8) * 255
    x0, y0, x1, y1 = largest_valid_rect(union_mask)
    cropped_pano = full_pano[y0:y1, x0:x1].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "panorama_full.jpg"
    crop_path = out_dir / "panorama_cropped.jpg"
    panel_path = out_dir / "panorama_panel.jpg"

    cv2.imwrite(str(full_path), full_pano)
    cv2.imwrite(str(crop_path), cropped_pano)

    target_w = 1400
    rows = []
    for i in range(0, len(match_visuals), 2):
        chunk = match_visuals[i : i + 2]
        if len(chunk) == 2:
            half_w = target_w // 2
            m1 = fit_with_bar(chunk[0][1], f"Inliers: {chunk[0][0]}", half_w, 340)
            m2 = fit_with_bar(chunk[1][1], f"Inliers: {chunk[1][0]}", target_w - half_w, 340)
            mh = max(m1.shape[0], m2.shape[0])
            pad1 = cv2.copyMakeBorder(m1, 0, mh - m1.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(26, 26, 26))
            pad2 = cv2.copyMakeBorder(m2, 0, mh - m2.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(26, 26, 26))
            rows.append(np.hstack([pad1, pad2]))
        else:
            lbl, vis = chunk[0]
            rows.append(fit_with_bar(vis, f"Inliers: {lbl}", target_w, 360))

    ch, cw = cropped_pano.shape[:2]
    rows.append(fit_with_bar(full_pano, f"Full Blended Canvas ({out_w}x{out_h})", target_w, 420))
    rows.append(fit_with_bar(cropped_pano, f"Cropped Final Panorama ({cw}x{ch})", target_w, 460))
    cv2.imwrite(str(panel_path), np.vstack(rows))

    kept_pct = 100.0 * float(cw * ch) / float(out_w * out_h)
    valid_pct = 100.0 * float(valid_union.sum()) / float(out_w * out_h)
    print(f"=== Stitched {n} images (anchor: {image_paths[anchor].name}) ===")
    for i, (p, im) in enumerate(zip(image_paths, raw_imgs)):
        print(f"  Frame #{i+1}: {p.name} ({im.shape[1]}x{im.shape[0]} px after resize)")
    print("\nFeature matching & RANSAC homographies:")
    for line in pair_logs:
        print(f"  - {line}")
    if gain_logs:
        print("\nOverlap exposure gain matching:")
        for line in gain_logs:
            print(f"  - {line}")
    print(
        f"\nCanvas: {out_w}x{out_h} px ({valid_pct:.1f}% non-black) "
        f"-> Cropped: {cw}x{ch} px ({kept_pct:.1f}% of canvas)"
    )
    print(f"Saved: {crop_path} | {full_path} | {panel_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch overlapping photos into a cropped panorama using SIFT + RANSAC."
    )
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="Ordered paths to overlapping photos (left -> center -> right).",
    )
    parser.add_argument("--out-dir", default="outputs", help="Folder for saved outputs.")
    parser.add_argument("--max-dim", type=int, default=1200, help="Max input image side (px).")
    parser.add_argument("--max-features", type=int, default=2000, help="SIFT keypoints per image.")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio test threshold.")
    parser.add_argument(
        "--ransac-thresh", type=float, default=4.0, help="RANSAC reprojection threshold (px)."
    )
    parser.add_argument(
        "--min-inliers", type=int, default=12, help="Minimum inliers required per pair."
    )
    parser.add_argument(
        "--no-gain-match", action="store_true", help="Disable overlap exposure gain matching."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stitch_sequence(
        image_paths=[Path(p) for p in args.images],
        out_dir=Path(args.out_dir),
        max_dim=args.max_dim,
        max_features=args.max_features,
        ratio=args.ratio,
        ransac_thresh=args.ransac_thresh,
        min_inliers=args.min_inliers,
        gain_match=not args.no_gain_match,
    )


if __name__ == "__main__":
    main()
