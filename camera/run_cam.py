import cv2, numpy as np, torch, torch.nn.functional as F, json, sys
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
PROMPT="smoke"; THRESHOLD=0.4; MIN_AREA=0.01; FAINT_LEVEL=0.10; NIGHT_LEVEL=60
proc=CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined"); net=CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").eval()
@torch.no_grad()
def smoke_map(img, prompt=PROMPT):
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB); inp=proc(text=[prompt],images=[rgb],padding=True,return_tensors="pt")
    lg=net(**inp).logits; p=torch.sigmoid(lg.reshape(1,1,*lg.shape[-2:]))
    return F.interpolate(p,size=img.shape[:2],mode="bilinear",align_corners=False)[0,0].numpy()
exec(open('score.py').read())
V=sys.argv[1]; tag=sys.argv[2]; prompt=sys.argv[3] if len(sys.argv)>3 else PROMPT
cap=cv2.VideoCapture(V); fps=cap.get(cv2.CAP_PROP_FPS); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); out=[]
for k,i in enumerate(range(0,n,int(fps))):
    cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,fr=cap.read()
    if not ok: break
    fr=cv2.resize(fr,(960,540)); r,mask=score_frame(fr,None,prompt); r['t']=round(i/fps,1); out.append(r)
    if mask is not None:
        ov=fr.copy(); col={'dark smoke':(45,55,200),'white plume':(200,120,40),'mixed':(0,170,255),'unclear':(0,170,255),'faint plume':(150,150,150),'none':(150,150,150)}[r['plume']]
        ov[mask]=col; fr2=cv2.addWeighted(ov,0.45,fr,0.55,0); cv2.imwrite(f'{tag}_{k:02d}.jpg',fr2,[cv2.IMWRITE_JPEG_QUALITY,85])
json.dump(out,open(f'{tag}.json','w'),default=float); 
for r in out: print(r['t'],r['plume'],round(r['area'],3),r.get('ringelmann'),round(r['opacity'],2) if r['opacity']==r['opacity'] else '')
