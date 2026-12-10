"""Cached Unicode labels for OpenCV's performer HUD.

Hershey fonts cannot draw Japanese. Use an installed Japanese font through
Pillow; cache small transparent glyph masks rather than converting camera frames.
"""
from functools import lru_cache
from pathlib import Path

FONT_CANDIDATES=(
    '/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc',
    '/System/Library/Fonts/ヒラギノ角ゴシック W4.ttc',
    '/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc',
    '/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf',
    'C:/Windows/Fonts/YuGothM.ttc',
    'C:/Windows/Fonts/meiryo.ttc',
)

def resolve_japanese_font(explicit=None):
    try:from PIL import ImageFont
    except ImportError as exc:raise ValueError('Japanese HUD needs Pillow: python -m pip install Pillow') from exc
    paths=(str(explicit),) if explicit else FONT_CANDIDATES
    for path in paths:
        if Path(path).is_file():
            try:
                ImageFont.truetype(path,18)
                return path
            except OSError:pass
    raise ValueError('Japanese font not found. Specify --ui-font PATH (Hiragino / Noto Sans CJK JP), or --ui-language en.')

@lru_cache(maxsize=32)
def _font(path,size):
    from PIL import ImageFont
    return ImageFont.truetype(path,size)

@lru_cache(maxsize=256)
def _mask(path,text,size,max_width):
    import numpy as np
    from PIL import Image,ImageDraw
    font=_font(path,size)
    bounds=font.getbbox(text,anchor='ls')
    while bounds[2]-bounds[0]>max_width and size>10:
        size-=1
        font=_font(path,size)
        bounds=font.getbbox(text,anchor='ls')
    l,t,r,b=bounds
    if r<=l or b<=t:return np.zeros((0,0),dtype=np.uint8),0,0
    im=Image.new('L',(r-l,b-t))
    ImageDraw.Draw(im).text((-l,-t),text,font=font,fill=255,anchor='ls')
    return np.asarray(im),l,t

def unicode_label(image,text,x,y,scale,color,path):
    """Draw BGR label at baseline y, clipping safely to the status panel."""
    import numpy as np
    h,w=image.shape[:2]
    if x>=w-12:return
    mask,dx,dy=_mask(path,text,max(10,round(scale*30)),max(1,w-x-12))
    x0,y0=x+dx,y+dy
    x1,y1=max(0,x0),max(0,y0)
    x2,y2=min(w,x0+mask.shape[1]),min(h,y0+mask.shape[0])
    if x2<=x1 or y2<=y1:return
    a=mask[y1-y0:y2-y0,x1-x0:x2-x0,None].astype(np.uint16)
    roi=image[y1:y2,x1:x2]
    roi[:]=((roi.astype(np.uint16)*(255-a)+np.asarray(color,dtype=np.uint16)*a+127)//255).astype(np.uint8)
