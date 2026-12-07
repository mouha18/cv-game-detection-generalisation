import glob, numpy as np, torch, torchvision, re, json
from PIL import Image
files = sorted(glob.glob("data/raw/ingame/*/images/*.jpg"))
m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT).cuda().eval()
m.fc = torch.nn.Identity()
mean = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).cuda(); std = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).cuda()
feats=[]
with torch.no_grad():
    for i in range(0,len(files),64):
        b=[np.asarray(Image.open(f).convert("RGB").resize((320,180))) for f in files[i:i+64]]
        x=torch.from_numpy(np.stack(b)).permute(0,3,1,2).float().cuda()/255
        feats.append(m((x-mean)/std).cpu().numpy())
F=np.concatenate(feats); np.save("results/scratch/feats.npy",F)
json.dump(files,open("results/scratch/files.json","w"))
print(F.shape)
