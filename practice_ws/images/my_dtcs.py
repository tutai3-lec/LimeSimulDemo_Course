import cv2  # openCVライブラリのインポート
import numpy as np  # numpyライブラリのインポート
from cv2 import aruco, imread, imwrite

##　↓↓↓↓↓↓↓inRangeWrap, calc_centroidは変更しないでください↓↓↓↓↓↓
# inRangeを色相が0付近や180付近の色へ対応する形へ修正
def inRangeWrap(hsv, lower, upper):
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv, lower, upper)
    else:
        # 180をまたぐ場合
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
        # 重心座標を計算SS
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        s = np.count_nonzero(mask)/(mask.shape[0]*mask.shape[1])
        return cx, cy, s
    else:
        return None   
##　↑↑↑↑↑↑↑inRangeWrap, calc_centroidは変更しないでください↑↑↑↑↑↑↑

def d_orange(img):
    # 画像の読み込み
    draw_img = img.copy() # 元データを書き換えないようにコピーを作成
    # HSVに変換（色指定はRGBよりHSVの方が扱いやすい）
    hsv_img = cv2.cvtColor(draw_img, cv2.COLOR_BGR2HSV)

    # HSV空間での抽出範囲
    ## ボール
    lower = np.array([4, 150, 0]) # 色相, 彩度, 明度 の下限
    upper = np.array([8, 255, 255]) # 色相, 彩度, 明度 の上限

    # 指定範囲に入る画素を抽出（白が該当部分）
    mask = inRangeWrap(hsv_img, lower, upper)
    
    try:
        x, y, s = calc_centroid(mask)
        print(f"{s=}")
        return x, y
    except TypeError:
        return None

# 仕分け用の箱（RedBox・GreenBox・BlueBox）のHSV範囲。(下限, 上限) で、Hは0〜179。
# Webots R2025a の画像で測った値で、箱は原色なのでHが赤0・緑60・青120に集まり、Sはどの照明でも168以上ある。
# Sの下限を150まで上げているのは、空の背景がある照明で影の壁がS 100〜126の紺色になり、青と紛れるため。
BOX_HSV = {
    # 赤を狭くしているのは、オレンジのボール（H 4〜8）とコーラ缶（H 175〜176）を拾わないため。
    "red":   ((179, 150, 40), (2, 255, 255)),
    "green": ((55, 150, 40), (65, 255, 255)),
    "blue":  ((115, 150, 40), (125, 255, 255)),
}

# 640×480の画像で約7×7画素。これより小さい塊はノイズか遠すぎて掴みに行けない物として無視する。
MIN_AREA = 50

def detect_box(img, color):
    """BGR画像から指定した色の一番大きい塊を探し、その重心を返す。

    Args:
        img: カメラのBGR画像。
        color: BOX_HSV のキー（"red" / "green" / "blue"）。

    Returns:
        見つかれば重心の画素座標 (x, y)、見つからなければ None。
    """
    lower, upper = (np.array(v) for v in BOX_HSV[color])
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = inRangeWrap(hsv_img, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    # マスク全体の重心だと、同じ色の箱が2つ見えたときに2つの間の何もない所を狙ってしまう。
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < MIN_AREA:
        return None

    blob = np.where(labels == largest, 255, 0).astype(np.uint8)
    x, y, _ = calc_centroid(blob)
    return x, y

def d_red(img):
    return detect_box(img, "red")

def d_blue(img):
    return detect_box(img, "blue")

def d_green(img):
    return detect_box(img, "green")

def d_circle(img):
    # 画像読み込み
    draw_img = img.copy()

    # 前処理（グレースケール＋ぼかし）
    gray = cv2.cvtColor(draw_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)  # ノイズ低減

    # 円検出（HoughCircles）
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=30,
        param1=100, param2=50,   
        minRadius=10, maxRadius=40  
    )
    # マスク作成（検出円を塗りつぶし）
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        for x, y, r in circles:
            cv2.circle(mask, (x, y), r, 255, -1)     # マスク（白塗り）
            break

    x, y, s = calc_centroid(mask)
    print(f"{s=}")
    if x and y:
        return x, y
    else:
        return None

