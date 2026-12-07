import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from torchvision.utils import save_image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.ndimage import binary_erosion
import lpips
import yaml
from basicsr.archs.flareanchor_arch import FlareAnchorNet


def files(path):
    return sorted(p for p in Path(path).iterdir() if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff'))


def paired(a,b,allow_sorted):
    assert len(a)==len(b)>0, (len(a),len(b))
    if not allow_sorted:
        assert [p.stem for p in a]==[p.stem for p in b], 'Names differ; verify sorted pairing manually before --allow-sorted'


def rgb(p):
    with Image.open(p) as im:
        return np.array(im.convert('RGB'))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--gt',required=True)
    p.add_argument('--mask')
    p.add_argument('--output',required=True)
    p.add_argument('--model_path',required=True)
    p.add_argument('--model_type',choices=['FlareAnchorNet','Uformer','Identity'],default='FlareAnchorNet')
    p.add_argument('--config',default='options/random_dataloader/flareanchor.yml')
    p.add_argument('--allow-sorted',action='store_true')
    p.add_argument('--mask-white-valid',action='store_true')
    a=p.parse_args()
    xpaths,gpaths=files(a.input),files(a.gt)
    paired(xpaths,gpaths,a.allow_sorted)
    mpaths=files(a.mask) if a.mask else None
    if mpaths is not None:
        paired(xpaths,mpaths,a.allow_sorted)
    print('Test pairs:',len(xpaths))
    if len(xpaths)!=100:
        print('WARNING: not the full 100-pair benchmark')
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    (out/'blend').mkdir(exist_ok=True)
    if a.model_type=='Uformer':
        from basicsr.archs.uformer_arch import Uformer
        model=Uformer(img_size=512,img_ch=3)
    else:
        cfg=yaml.safe_load(Path(a.config).read_text())['network_g']
        cfg.pop('type')
        model=FlareAnchorNet(**cfg)
    ck=torch.load(a.model_path,map_location='cpu',weights_only=True)
    model.load_state_dict(ck.get('params_ema',ck.get('params',ck)),strict=True)
    model=model.cuda().eval()
    perceptual=lpips.LPIPS(net='alex').cuda().eval()
    to_tensor=T.ToTensor()
    resize=T.Resize((512,512),antialias=True)
    rows=[]
    for i,(xp,gp) in enumerate(zip(xpaths,gpaths)):
        ori=to_tensor(rgb(xp)).unsqueeze(0).cuda()
        small=resize(ori)
        pred=small if a.model_type=="Identity" else model(small)[:,:3]
        # Same residual upsampling as upstream FlareX; no bright-source blending.
        restored=(ori-T.Resize(ori.shape[-2:],antialias=True)(small-pred)).clamp(0,1)
        dst=out/'blend'/f'{i:05}.png'
        save_image(restored,dst)
        pred,gt=rgb(dst),rgb(gp)
        assert pred.shape==gt.shape,(xp,gp,pred.shape,gt.shape)
        def lp(u,v,normalize=False):
            return perceptual(to_tensor(u).unsqueeze(0).cuda(),to_tensor(v).unsqueeze(0).cuda(),normalize=normalize).item()
        row={'image':xp.name,'PSNR':peak_signal_noise_ratio(gt,pred,data_range=255),'SSIM':structural_similarity(gt,pred,channel_axis=-1,data_range=255),'LPIPS_repo':lp(gt,pred)}
        if mpaths is not None:
            with Image.open(mpaths[i]) as im:
                mask=np.array(im.convert('L'))>127
            valid=mask if a.mask_white_valid else ~mask
            assert valid.shape==gt.shape[:2] and valid.any(),mpaths[i]
            row['masked_PSNR']=peak_signal_noise_ratio(gt[valid],pred[valid],data_range=255)
            # SSIM centers must have an entirely valid 7x7 window.
            _,ss=structural_similarity(gt,pred,channel_axis=-1,data_range=255,full=True)
            centers=binary_erosion(valid,structure=np.ones((7,7),bool))
            assert centers.any(),mpaths[i]
            row['masked_SSIM']=float(ss[centers].mean())
            # Common fill excludes direct differences inside the occluder, but not
            # receptive-field boundary effects. Standard LPIPS normalization.
            row['masked_LPIPS_zero_fill']=lp(np.where(valid[...,None],gt,0),np.where(valid[...,None],pred,0),True)
        rows.append(row)
        print(i+1, xp.name, {k:round(v,4) for k,v in row.items() if k!='image'},flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary='\n'.join(f'{k}: {np.mean([r[k] for r in rows]):.6f}' for k in rows[0] if k!='image')
    (out/'ans.txt').write_text(summary+'\n')
    print(summary)

if __name__=='__main__':
    main()
