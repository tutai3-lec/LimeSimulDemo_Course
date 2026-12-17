import cv2
import numpy as np


def inRangeWrap(hsv, lower, upper):
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    else:
        # 色相が180をまたぐ場合
        lower1 = np.array([0, lower[1], lower[2]])
        upper1 = np.array([upper[0], upper[1], upper[2]])
        lower2 = lower
        upper2 = np.array([179, upper[1], upper[2]])
        return cv2.bitwise_or(
            cv2.inRange(hsv, lower1, upper1),
            cv2.inRange(hsv, lower2, upper2)
        )


def calc_centroid(mask):
    M = cv2.moments(mask)
    if M["m00"] != 0:
        # 重心座標と面積比率を計算
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        s = np.count_nonzero(mask) / (mask.shape[0] * mask.shape[1])
        return cx, cy, s
    return None


def _detect_green_defective(img, min_area_ratio=0.002):
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)  # BGR -> HSV

    # 不良品（緑色）のHSV範囲
    # 照明が暗くて拾えない場合は V(3番目) を下げ、影を拾う場合は上げてください
    green_lower = np.array([35, 100, 50])
    green_upper = np.array([75, 255, 255])

    # 緑色の領域を白(255)、それ以外を黒(0)にするマスクを作成
    green_mask = inRangeWrap(hsv_img, green_lower, green_upper)

    result = calc_centroid(green_mask)
    if result is None:
        return None

    x, y, s = result
    print(f"{s=}")

    if s < min_area_ratio:  # 小さすぎるノイズを除外
        return None

    return x, y


def d_defective_spot1(img):
    # スポット1の緑色不良品検知
    return _detect_green_defective(img)


def d_defective_spot2(img):
    # スポット2の緑色不良品検知
    return _detect_green_defective(img)


def d_defective_spot3(img):
    # スポット3の緑色不良品検知
    return _detect_green_defective(img)