#!/usr/bin/env python3
"""Optional public NEU-CLS image mirror downloader (images only, no git checkout)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import urllib.request
from PIL import Image

BASE='https://raw.githubusercontent.com/DL-System/NEU-CLS-Data/master/NEU-CLS/'
PREFIXES=['Cr','In','Pa','PS','RS','Sc']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='data/NEU-CLS')
    a=p.parse_args(); root=Path(a.output); root.mkdir(parents=True,exist_ok=True)
    def fetch(name):
        dest=root/name
        for attempt in range(3):
            try:
                if not dest.exists():
                    with urllib.request.urlopen(BASE+name,timeout=45) as response:
                        content=response.read()
                    temp=dest.with_suffix('.tmp'); temp.write_bytes(content); temp.replace(dest)
                with Image.open(dest) as im:
                    if im.size!=(200,200): raise ValueError(f'Unexpected size: {dest}')
                    im.verify()
                return
            except Exception:
                if attempt==2: raise
                time.sleep(attempt+1)
    names=[f'{prefix}_{i}.bmp' for prefix in PREFIXES for i in range(1,301)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        for i,_ in enumerate(executor.map(fetch,names),1):
            if i%300==0: print(f'Checked {i}/1800 images',flush=True)
    print(f'Ready: {root.resolve()} (300 images/class, six classes, 200x200)')
if __name__=='__main__': main()
