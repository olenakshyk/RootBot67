import sys,json,numpy as np,cv2
from ml.paths import REVIEW, WORK
O=str(WORK); R=str(REVIEW)
S=sys.argv[1]; lab=json.load(open(sys.argv[2]))['items']; T=int(sys.argv[3]); OV=60
img=cv2.imread(f'{O}/{S}T_td_rgb.png'); tab=np.load(f'{O}/{S}T_table_mask.npy')
C={'marquise':(0,120,255),'eyrie':(255,90,0),'alliance':(40,200,40),'vagabond':(230,230,230),'wood':(40,190,230),'building':(30,60,170),'roost':(200,60,120),'sympathy':(120,240,120),'token':(90,130,170),'other':(200,120,200),'reject':(0,0,255)}
ov=img.copy()
for it in lab:
    c=C.get(it['cls'],(255,0,255)); th=1 if it['cls']=='reject' else 2
    cv2.rectangle(ov,(int(it['x0']),int(it['y0'])),(int(it['x1']),int(it['y1'])),c,th)
    cv2.putText(ov,it['id']+('x%d'%it['count'] if it.get('count',1)>1 else ''),(int(it['x0']),int(it['y0'])-3),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,0),3)
    cv2.putText(ov,it['id']+('x%d'%it['count'] if it.get('count',1)>1 else ''),(int(it['x0']),int(it['y0'])-3),cv2.FONT_HERSHEY_SIMPLEX,0.45,c,1)
H,W=tab.shape; tiles=[]
for y in range(0,H-OV,T-OV):
    for x in range(0,W-OV,T-OV):
        if tab[y:y+T,x:x+T].mean()<0.25: continue
        t=cv2.resize(ov[y:y+T,x:x+T],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC)
        name=f'{S}_t{y:04d}_{x:04d}.jpg'; cv2.imwrite(f'{R}/{name}',t,[cv2.IMWRITE_JPEG_QUALITY,90]); tiles.append(name)
print(len(tiles)); print(' '.join(tiles))
