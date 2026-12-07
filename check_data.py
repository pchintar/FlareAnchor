from pathlib import Path
from PIL import Image
from basicsr.data import build_dataset
import yaml

def images(p):
    return sorted(x for x in Path(p).glob('*') if x.suffix in ('.png','.jpg','.jpeg','.bmp','.tif'))

b=images('dataset/Flickr24K')
f=images('dataset/FlareX/Flare2D/input')
l=images('dataset/FlareX/Flare2D/gt')
print('Backgrounds, flares, sources:',len(b),len(f),len(l))
assert len(b)>1 and len(f)==len(l)>0
assert [x.stem for x in f]==[x.stem for x in l], 'Template/source filenames differ; verify pairing before proceeding'
if len(f)!=9500:
    print('WARNING: expected 9500 templates; verify dataset completeness')
c=yaml.safe_load(Path('options/random_dataloader/flareanchor.yml').read_text())['datasets']['train']
c['phase']='train'
d=build_dataset(c)
for i in range(min(3,len(d))):
    x=d[i]
    assert x['lq'].shape==x['gt'].shape==(3,512,512)
    print(i, {k:tuple(v.shape) for k,v in x.items() if hasattr(v,'shape')})
