import os
import numpy as np
from PIL import Image

def trim_white_border(img: Image.Image, threshold=250):
    """
    裁掉图片四周白边（适用于白底图）
    threshold: 越大越“更认为是白色”，一般 245~252 都行
    """
    im = img.convert("RGB")
    arr = np.array(im)
    # 找非白区域
    mask = np.any(arr < threshold, axis=2)
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return im.crop((x0, y0, x1 + 1, y1 + 1))

def merge_two_images_horizontal(img1_path, img2_path, out_png, out_pdf,
                                gap_px=30, bg_color=(255, 255, 255)):
    img1 = Image.open(img1_path)
    img2 = Image.open(img2_path)

    # 裁白边（更紧凑，论文更像“拼图”）
    img1 = trim_white_border(img1)
    img2 = trim_white_border(img2)

    # 统一高度（按较高的那张）
    h = max(img1.height, img2.height)
    def resize_to_h(im, target_h):
        if im.height == target_h:
            return im
        w = int(round(im.width * (target_h / im.height)))
        return im.resize((w, target_h), Image.Resampling.LANCZOS)

    img1 = resize_to_h(img1, h)
    img2 = resize_to_h(img2, h)

    # 新画布：横向拼接
    out_w = img1.width + gap_px + img2.width
    canvas = Image.new("RGB", (out_w, h), bg_color)

    canvas.paste(img1, (0, 0))
    canvas.paste(img2, (img1.width + gap_px, 0))

    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    # 输出 PNG
    canvas.save(out_png)

    # 输出 PDF（论文推荐）
    canvas.save(out_pdf, "PDF", resolution=300.0)

    print("Saved:", out_png)
    print("Saved:", out_pdf)

if __name__ == "__main__":
    chb_png = r"images/tsne_CHBMIT_chb04_chb10_chb17.png"
    siena_png = r"images/tsne_SIENA_PN03_PN11_PN17.png"

    merge_two_images_horizontal(
        img1_path=chb_png,
        img2_path=siena_png,
        out_png=r"images/tsne_CHB_SIENA_side_by_side.png",
        out_pdf=r"images/tsne_CHB_SIENA_side_by_side.pdf",
        gap_px=40
    )
