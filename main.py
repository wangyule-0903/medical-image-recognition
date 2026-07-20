import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# ================= 可调参数 =================
INTERIOR_MARGIN = 0.10          # 忽略边缘 UI 的比例
CHROMA_MIN = 35                 # 相对灰度底图的最小色度
SAT_MIN = 50
VAL_MIN = 40
UI_H_LOW, UI_H_HIGH = 38, 95    # 界面黄绿 Hue 范围
RED_H1 = 12
RED_H2 = 168
YEL_H_LOW, YEL_H_HIGH = 15, 36
MIN_COMPONENT_AREA = 8
MAX_COMPONENT_AREA = 800
MAX_COMPONENT_SPAN_RATIO = 0.35
MIN_PIXELS_PER_COLOR = 8
MIN_ANGLE_DEG = 12.0             # 更小则视为共线/单线
RANSAC_ITERS = 400
RANSAC_DIST = 2.5
RANSAC_MIN_FRAC = 0.22           # 每条臂至少占总像素的比例
RANSAC_MIN_POINTS = 10           # 每条臂最少点数
SINGLE_LINE_ELONG = 40.0         # PCA 长短轴比过大 → 近似单直线
DEBUG_DIR = Path("./debug")
SAVE_DEBUG = True
# ============================================


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def pca_angle(pts_xy: np.ndarray) -> float:
    """pts_xy: (N, 2) as x, y → principal axis angle in [0, 180)."""
    mean = pts_xy.mean(axis=0)
    cov = np.cov((pts_xy - mean).T)
    if cov.ndim < 2:
        return 0.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, int(np.argmax(eigvals))]
    return float(np.degrees(np.arctan2(direction[1], direction[0])) % 180)


def clean_components(mask: np.ndarray) -> np.ndarray:
    """去掉过小、过大、或跨度像 UI 长条的连通域。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    h, w = mask.shape
    max_span = MAX_COMPONENT_SPAN_RATIO * max(h, w)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < MIN_COMPONENT_AREA or area > MAX_COMPONENT_AREA:
            continue
        if max(bw, bh) > max_span:
            continue
        out[labels == i] = 255
    return out


def annotation_masks(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回清理后的红、黄标注掩膜。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(img_bgr)
    chrom = np.maximum(
        np.abs(r.astype(np.int16) - g.astype(np.int16)),
        np.maximum(
            np.abs(g.astype(np.int16) - b.astype(np.int16)),
            np.abs(r.astype(np.int16) - b.astype(np.int16)),
        ),
    )

    h, w = img_bgr.shape[:2]
    my = int(INTERIOR_MARGIN * h)
    mx = int(INTERIOR_MARGIN * w)
    interior = np.zeros((h, w), np.uint8)
    interior[my : h - my, mx : w - mx] = 255

    base = (
        (chrom >= CHROMA_MIN)
        & (hsv[:, :, 1] >= SAT_MIN)
        & (hsv[:, :, 2] >= VAL_MIN)
    ).astype(np.uint8) * 255
    base = cv2.bitwise_and(base, interior)

    ui = cv2.inRange(
        hsv,
        np.array([UI_H_LOW, 40, 30], dtype=np.uint8),
        np.array([UI_H_HIGH, 255, 255], dtype=np.uint8),
    )
    base = cv2.bitwise_and(base, cv2.bitwise_not(ui))

    hue = hsv[:, :, 0]
    red = (
        ((hue <= RED_H1) | (hue >= RED_H2)) & (base > 0)
    ).astype(np.uint8) * 255
    yel = (
        (hue >= YEL_H_LOW) & (hue <= YEL_H_HIGH) & (base > 0)
    ).astype(np.uint8) * 255

    return clean_components(red), clean_components(yel)


def morphological_skeleton(mask: np.ndarray) -> np.ndarray:
    skel = np.zeros_like(mask)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    img = mask.copy()
    while True:
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, element)
        temp = cv2.subtract(img, opened)
        eroded = cv2.erode(img, element)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def skeleton_v_angle(mask: np.ndarray) -> tuple[float, tuple] | None:
    """骨架上找交点，用交点到两个最远端点的方向估夹角。"""
    # 轻微闭运算，减少断点；再骨架化
    kernel = np.ones((2, 2), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    skel = morphological_skeleton(closed)
    ys, xs = np.where(skel > 0)
    if len(xs) < 5:
        return None

    pts = set(zip(ys.tolist(), xs.tolist()))

    def neighbor_count(y: int, x: int) -> int:
        c = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                if (y + dy, x + dx) in pts:
                    c += 1
        return c

    ends = [(y, x) for (y, x) in pts if neighbor_count(y, x) == 1]
    juncs = [(y, x) for (y, x) in pts if neighbor_count(y, x) >= 3]

    # 典型 V：约 3 个端点 + 少量交点；交点过多说明骨架噪声大
    if len(ends) < 3 or not juncs or len(juncs) > 8:
        return None

    # 交点取靠近点云质心、且邻接度最高者
    cy = float(np.mean([y for y, _ in pts]))
    cx = float(np.mean([x for _, x in pts]))
    junc = max(
        juncs,
        key=lambda p: (neighbor_count(p[0], p[1]), -((p[0] - cy) ** 2 + (p[1] - cx) ** 2)),
    )
    jxy = np.array([junc[1], junc[0]], dtype=float)
    ends_xy = [np.array([x, y], dtype=float) for y, x in ends]
    ends_xy = sorted(ends_xy, key=lambda p: -np.linalg.norm(p - jxy))
    if len(ends_xy) < 2:
        return None

    p1, p2 = ends_xy[0], ends_xy[1]
    if np.linalg.norm(p1 - jxy) < 5 or np.linalg.norm(p2 - jxy) < 5:
        return None

    a1 = float(np.degrees(np.arctan2(p1[1] - jxy[1], p1[0] - jxy[0])) % 180)
    a2 = float(np.degrees(np.arctan2(p2[1] - jxy[1], p2[0] - jxy[0])) % 180)
    diff = angle_diff(a1, a2)
    if diff < MIN_ANGLE_DEG:
        return None
    return diff, (jxy, p1, p2, a1, a2)


def contour_corner_angle(mask: np.ndarray) -> tuple[float, tuple] | None:
    """用轮廓近似找 V 的拐角，再估两臂方向。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 20:
        return None

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
    if len(approx) < 3:
        return None

    pts = approx.reshape(-1, 2).astype(float)
    best = None
    m = len(pts)
    for i in range(m):
        prev_p = pts[(i - 1) % m]
        cur = pts[i]
        nxt = pts[(i + 1) % m]
        v1 = prev_p - cur
        v2 = nxt - cur
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 5 or n2 < 5:
            continue
        cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        turn = abs(float(np.degrees(np.arccos(cos_t))))
        ang = min(turn, 180.0 - turn)
        if ang < MIN_ANGLE_DEG:
            continue
        # 优先：两臂较长，且夹角不太平坦
        score = (n1 + n2) * (1.0 + (90.0 - abs(ang - 90.0)) / 90.0)
        if best is None or score > best[0]:
            best = (score, ang, cur, prev_p, nxt)

    if best is None:
        return None

    _, diff, cur, prev_p, nxt = best
    a1 = float(np.degrees(np.arctan2(prev_p[1] - cur[1], prev_p[0] - cur[0])) % 180)
    a2 = float(np.degrees(np.arctan2(nxt[1] - cur[1], nxt[0] - cur[0])) % 180)
    diff = angle_diff(a1, a2)
    if diff < MIN_ANGLE_DEG:
        return None
    return diff, (cur, prev_p, nxt, a1, a2)


def point_cloud_elongation(pts: np.ndarray) -> float:
    if len(pts) < 5:
        return 0.0
    cov = np.cov((pts - pts.mean(axis=0)).T)
    if cov.ndim < 2:
        return 0.0
    eigvals = np.linalg.eigvalsh(cov)
    return float(eigvals.max() / (eigvals.min() + 1e-6))


def segment_span(pts: np.ndarray, angle_deg: float) -> float:
    rad = np.deg2rad(angle_deg)
    direction = np.array([np.cos(rad), np.sin(rad)])
    proj = (pts - pts.mean(axis=0)) @ direction
    return float(proj.max() - proj.min())


def ransac_two_line_angle(pts: np.ndarray) -> tuple[float, tuple] | None:
    """对点云拟合两条直线，返回夹角。"""
    if len(pts) < 20:
        return None

    # 整体已是细长直线时，不要硬拆成两臂
    if point_cloud_elongation(pts) >= SINGLE_LINE_ELONG:
        return None

    rng = np.random.default_rng(0)
    n = len(pts)
    min_per = max(RANSAC_MIN_POINTS, int(n * RANSAC_MIN_FRAC))
    best = None

    def line_dists(a: np.ndarray, b: np.ndarray, cloud: np.ndarray) -> np.ndarray:
        v = b - a
        length = np.linalg.norm(v) + 1e-9
        v = v / length
        w = cloud - a
        return np.abs(w[:, 0] * v[1] - w[:, 1] * v[0])

    for _ in range(RANSAC_ITERS):
        idx = rng.choice(n, size=4, replace=False)
        p1, p2, p3, p4 = pts[idx]
        if np.linalg.norm(p1 - p2) < 2 or np.linalg.norm(p3 - p4) < 2:
            continue
        d1 = line_dists(p1, p2, pts)
        d2 = line_dists(p3, p4, pts)
        assign = d1 <= d2
        n1, n2 = int(assign.sum()), int((~assign).sum())
        if n1 < min_per or n2 < min_per:
            continue

        in1 = pts[assign]
        in2 = pts[~assign]
        a1 = pca_angle(in1)
        a2 = pca_angle(in2)
        diff = angle_diff(a1, a2)
        if diff < MIN_ANGLE_DEG:
            continue

        # 两臂都要有一定长度，避免噪声点凑出假方向
        if segment_span(in1, a1) < 8 or segment_span(in2, a2) < 8:
            continue

        score = int((np.minimum(d1, d2) < RANSAC_DIST).sum())
        balance = min(n1, n2) / max(n1, n2)
        ranked = score + 20 * balance
        if best is None or ranked > best[0]:
            best = (ranked, diff, a1, a2, in1, in2)

    if best is None:
        return None
    return float(best[1]), (best[2], best[3], best[4], best[5])


def segment_endpoints(pts: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """沿主方向取投影端点，用于画线。"""
    mean = pts.mean(axis=0)
    rad = np.deg2rad(angle_deg)
    direction = np.array([np.cos(rad), np.sin(rad)])
    proj = (pts - mean) @ direction
    return mean + proj.min() * direction, mean + proj.max() * direction


def calculate_angle(
    red: np.ndarray, yel: np.ndarray
) -> tuple[float, str, dict]:
    """
    返回 (angle, method, debug_info)。
    method: 'red+yellow' | 'skeleton' | 'ransac'
    """
    ry, rx = np.where(red > 0)
    yy, yx = np.where(yel > 0)
    n_red, n_yel = len(rx), len(yx)
    debug: dict = {"n_red": n_red, "n_yel": n_yel, "segments": []}

    if n_red >= MIN_PIXELS_PER_COLOR and n_yel >= MIN_PIXELS_PER_COLOR:
        pts_r = np.column_stack([rx.astype(float), ry.astype(float)])
        pts_y = np.column_stack([yx.astype(float), yy.astype(float)])
        a1 = pca_angle(pts_r)
        a2 = pca_angle(pts_y)
        diff = angle_diff(a1, a2)
        if diff < MIN_ANGLE_DEG:
            raise ValueError("只有一条线段")
        p1a, p1b = segment_endpoints(pts_r, a1)
        p2a, p2b = segment_endpoints(pts_y, a2)
        debug["segments"] = [
            ("red", p1a, p1b, a1),
            ("yellow", p2a, p2b, a2),
        ]
        return diff, "red+yellow", debug

    mask = red if n_red >= n_yel else yel
    color_name = "red" if n_red >= n_yel else "yellow"
    ys, xs = np.where(mask > 0)
    if len(xs) < 12:
        if n_red + n_yel == 0:
            raise ValueError("没有线段")
        raise ValueError("只有一条线段")

    pts = np.column_stack([xs.astype(float), ys.astype(float)])

    sk = skeleton_v_angle(mask)
    if sk is not None:
        diff, (jxy, p1, p2, a1, a2) = sk
        debug["segments"] = [
            (color_name, jxy, p1, a1),
            (color_name, jxy, p2, a2),
        ]
        return diff, "skeleton", debug

    corner = contour_corner_angle(mask)
    if corner is not None:
        diff, (cur, prev_p, nxt, a1, a2) = corner
        debug["segments"] = [
            (color_name, cur, prev_p, a1),
            (color_name, cur, nxt, a2),
        ]
        return diff, "contour", debug

    rans = ransac_two_line_angle(pts)
    if rans is not None:
        diff, (a1, a2, in1, in2) = rans
        p1a, p1b = segment_endpoints(in1, a1)
        p2a, p2b = segment_endpoints(in2, a2)
        debug["segments"] = [
            (color_name, p1a, p1b, a1),
            (color_name, p2a, p2b, a2),
        ]
        return diff, "ransac", debug

    raise ValueError("只有一条线段")


def draw_debug(
    img_bgr: np.ndarray,
    red: np.ndarray,
    yel: np.ndarray,
    debug: dict | None,
    angle: float | None,
    method: str,
    out_path: Path,
) -> None:
    vis = img_bgr.copy()
    # 半透明叠加掩膜
    overlay = vis.copy()
    overlay[red > 0] = (0, 0, 255)
    overlay[yel > 0] = (0, 255, 255)
    vis = cv2.addWeighted(overlay, 0.55, vis, 0.45, 0)

    if debug and debug.get("segments"):
        for name, p1, p2, _ang in debug["segments"]:
            c = (0, 0, 255) if name == "red" else (0, 255, 255)
            pt1 = (int(round(p1[0])), int(round(p1[1])))
            pt2 = (int(round(p2[0])), int(round(p2[1])))
            cv2.line(vis, pt1, pt2, c, 2, cv2.LINE_AA)
            cv2.circle(vis, pt1, 3, (255, 255, 255), -1)
            cv2.circle(vis, pt2, 3, (255, 255, 255), -1)

    label = f"{method}: {angle:.2f} deg" if angle is not None else f"{method}"
    cv2.putText(
        vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def process_image(image_path: Path) -> tuple[float, str, dict]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")

    red, yel = annotation_masks(img)
    angle, method, debug = calculate_angle(red, yel)

    if SAVE_DEBUG:
        draw_debug(
            img, red, yel, debug, angle, method, DEBUG_DIR / f"{image_path.stem}_debug.png"
        )
    return angle, method, debug


def main() -> None:
    # 优先全量目录，否则用筛选子集
    candidates = [Path("./TrainDataset"), Path("./TrainDatasetSelect")]
    input_dir = next((p for p in candidates if p.is_dir()), None)
    if input_dir is None:
        print("未找到 TrainDataset 或 TrainDatasetSelect 目录")
        return

    output_csv = Path("results.csv")
    png_files = sorted(input_dir.glob("*.png"))
    if not png_files:
        print(f"{input_dir} 中未找到 PNG 文件")
        return

    print(f"输入目录: {input_dir}  ({len(png_files)} 张)")
    results = []
    ok = 0
    for idx, png_path in enumerate(png_files, 1):
        try:
            angle, method, debug = process_image(png_path)
            print(
                f"[{idx}/{len(png_files)}] {png_path.name} -> "
                f"{angle:.2f}° ({method}, red={debug['n_red']}, yel={debug['n_yel']})"
            )
            results.append(
                {
                    "name": png_path.name,
                    "angle": round(float(angle), 2),
                }
            )
            ok += 1
        except Exception as e:
            err = str(e)
            print(f"[{idx}/{len(png_files)}] {png_path.name} -> {err}")
            # 仍尽量保存掩膜调试图
            if SAVE_DEBUG:
                try:
                    img = cv2.imread(str(png_path))
                    if img is not None:
                        red, yel = annotation_masks(img)
                        draw_debug(
                            img,
                            red,
                            yel,
                            None,
                            None,
                            err,
                            DEBUG_DIR / f"{png_path.stem}_debug.png",
                        )
                except Exception:
                    pass
            results.append(
                {
                    "name": png_path.name,
                    "angle": err if err in ("没有线段", "只有一条线段") else f"计算错误:{err}",
                }
            )

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"\n成功 {ok}/{len(png_files)}，结果已保存至: {output_csv}")
    if SAVE_DEBUG:
        print(f"调试图目录: {DEBUG_DIR.resolve()}")


if __name__ == "__main__":
    main()
