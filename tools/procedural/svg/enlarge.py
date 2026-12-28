"""Pictures of an anime four times as large, with the small Real-ESRGAN network for anime films (realesr-animevideov3.pth, BSD licence). Needs torch; the processor is enough."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, wide=64, deep=16, k=4):
        super().__init__(); b = [nn.Conv2d(3,wide,3,1,1),nn.PReLU(wide)]
        for _ in range(deep): b += [nn.Conv2d(wide,wide,3,1,1),nn.PReLU(wide)]
        self.body = nn.ModuleList(b+[nn.Conv2d(wide,3*k*k,3,1,1)]); self.k = k
    def forward(self, x):
        y = x
        for m in self.body: y = m(y)
        return F.pixel_shuffle(y,self.k)+F.interpolate(x,scale_factor=self.k,mode='nearest')

def model(path):
    m = Net(); d = torch.load(path,weights_only=True,map_location='cpu'); m.load_state_dict(d.get('params_ema',d.get('params',d))); return m.eval()

@torch.inference_mode()
def up(m, im, tile=400, pad=16):
    x = torch.from_numpy(im[...,::-1].copy()).permute(2,0,1)[None].float()/255; h,w = im.shape[:2]; out = np.zeros((h*4,w*4,3),np.uint8)
    for t in range(0,h,tile):
        for l in range(0,w,tile):
            a,b,c,d = max(0,t-pad),min(h,t+tile+pad),max(0,l-pad),min(w,l+tile+pad); y = m(x[:,:,a:b,c:d])[0].clamp(0,1).permute(1,2,0).numpy(); e,f = min(h,t+tile),min(w,l+tile)
            out[t*4:e*4,l*4:f*4] = (y[(t-a)*4:(e-a)*4,(l-c)*4:(f-c)*4,::-1]*255+.5).astype(np.uint8)
    return out
