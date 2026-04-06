from PIL import Image, ImageDraw
import os
path = os.path.join('bloodgroup','static','images')
if not os.path.exists(path):
    os.makedirs(path)
for name in ['dataset_preview.png','dataset_dist.png']:
    img = Image.new('RGB',(600,400),(73,109,137))
    d = ImageDraw.Draw(img)
    d.text((10,10),name,fill=(255,255,0))
    img.save(os.path.join(path,name))
print('placeholders created')
