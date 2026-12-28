"""The film, the page before and the page now, one next to the other: compare.py OUT.mp4 FILM_PREFIX,BEFORE_PREFIX,NOW_PREFIX,LEFT ..., or without the film: BEFORE_PREFIX,NOW_PREFIX,LEFT (pictures named PREFIX_000.jpg, 24 a second, 960 wide; LEFT: from which column to show 640)"""
import sys, os, subprocess
from PIL import Image, ImageDraw, ImageFont
F = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22); W,H = 640,540; N = sys.argv[2].count(','); T = ('Film (Kling)','Page before','Page after')[-N:]
p = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{(W+8)*N-8}x{H+36}','-r','24','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[1]],stdin=subprocess.PIPE)
for job in sys.argv[2:]:
    *names,left = job.split(','); left = int(left); long = [next(i for i in range(9999) if not os.path.exists(f'{n}_{i:03d}.jpg')) for n in names]
    for i in range(max(long)+12):
        o = Image.new('RGB',((W+8)*N-8,H+36),'#15161b'); d = ImageDraw.Draw(o)
        for c,(n,q,label) in enumerate(zip(names,long,T)):
            o.paste(Image.open(f'{n}_{min(i,q-1):03d}.jpg').convert('RGB').crop((left,0,left+W,H)),(c*(W+8),36)); d.text((c*(W+8)+8,5),label,font=F,fill='#f9f1df')
        p.stdin.write(o.tobytes())
p.stdin.close(); sys.exit(p.wait())
