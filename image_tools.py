import base64,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps

def read_image(source):
    if source.startswith('base64:'):
        source=io.BytesIO(base64.b64decode(source[7:],validate=True))
    elif Path(source).is_file():
        source=Path(source)
    else:
        raise ValueError('Provide the CLI a local image file, or encode the image as base64:<bytes> for the API.')
    with Image.open(source) as im:
        if im.width*im.height>16_000_000: raise ValueError('Image too large')
        return ImageOps.exif_transpose(im).convert('RGB')

def feature(x):
    a=np.sqrt(np.asarray(x,dtype=np.float32))
    gy,gx=np.gradient(a)
    magnitude=np.hypot(gy,gx)
    direction=(np.arctan2(gy,gx)%np.pi)*(8/np.pi)
    b=direction.astype(int)%8
    fraction=direction-np.floor(direction)
    cells=np.arange(16).reshape(4,4).repeat(7,axis=0).repeat(7,axis=1)
    bins=np.bincount((8*cells+b).ravel(),(magnitude*(1-fraction)).ravel(),minlength=128)+np.bincount((8*cells+(b+1)%8).ravel(),(magnitude*fraction).ravel(),minlength=128)
    hist=bins.reshape(4,4,8)
    blocks=np.stack([hist[i:i+2,j:j+2].ravel() for i in range(3) for j in range(3)])
    blocks/=np.maximum(np.linalg.norm(blocks,axis=1,keepdims=True),1e-8)
    blocks=np.minimum(blocks,.2)
    blocks/=np.maximum(np.linalg.norm(blocks,axis=1,keepdims=True),1e-8)
    return blocks.ravel()
