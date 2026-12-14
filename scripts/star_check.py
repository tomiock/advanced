"""Feasibility check for E12 (D17), on 150 train images: does the best-matching patch land on the Mercedes star,
also for control words? Also counts the static/dynamic outlines of val that could be trash cans.

    CUDA_VISIBLE_DEVICES=4 python scripts/star_check.py
"""
import json, random, collections, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from src.cityscapes import files
from src.encoders import build_encoder
def star(ids):
    ego=ids==1; w=ego.sum(1); top=int(np.argmax(w>0)); r=top
    while r<1024 and 0<w[r]<150: r+=1
    m=np.zeros_like(ego); m[top:r]=ego[top:r]; return m
c=collections.Counter(); n=collections.Counter(); im=collections.defaultdict(set)
for i,(a,l) in enumerate(files("val")):
    m=star(np.array(Image.open(l))); ys,xs=np.where(m); c[(a.split('/')[-2],ys.min(),ys.max(),xs.min(),xs.max())]+=1
    for o in json.load(open(l.replace('_instanceIds.png','_polygons.json')))['objects']:
        if o['label'] in('static','dynamic'):
            p=np.array(o['polygon']); h=np.ptp(p[:,1]); w=np.ptp(p[:,0])
            for t in (32,64):
                if h>=t and w>=t/2: n[o['label'],t]+=1; im[o['label'],t].add(i)
print('val star boxes',dict(c)); print('val outlines',dict(n),{k:len(v) for k,v in im.items()})
P=["Mercedes-Benz logo","BMW logo","peace sign","banana","piano","dog","wheel","steering wheel"]
random.seed(0); fs=files("train"); pick=random.sample(range(len(fs)),150)
for e in('siglip2','cradiov4'):
    enc=build_encoder(e).cuda().eval(); hit=np.zeros(len(P)); val=np.zeros(len(P))
    with torch.no_grad():
        T=F.normalize(enc.encode_text([f"a photo of a {p}." for p in P]).cuda().float(),dim=-1)
        for i in pick:
            a=Image.open(fs[i][0]).convert('RGB').resize((1024,512),Image.BICUBIC); m=star(np.array(Image.open(fs[i][1])))
            with torch.autocast('cuda',torch.bfloat16): f=enc.text_aligned_features(torch.from_numpy(np.array(a)).permute(2,0,1)[None].float().cuda()/255)
            s=torch.einsum('chw,kc->khw',F.normalize(f.float(),dim=1)[0],T); cov=F.avg_pool2d(torch.from_numpy(m)[None,None].float().cuda(),32).flatten()
            j=s.flatten(1).argmax(1); hit+=(cov[j]>0).float().cpu().numpy(); val+=s[:,cov.view(32,64)>.5].mean(1).cpu().numpy()
    print(e,'best patch on star %:',{p:round(100*h/150,1) for p,h in zip(P,hit)}); print('   mean similarity on star:',{p:round(float(v/150),3) for p,v in zip(P,val)}); del enc
