# Author: Pranjal Singh Sesodia
"""Download every model the service uses, from its official source, into MODELS_DIR.
All are free for commercial use: SAM 2.1 (Meta, Apache 2.0), RTMW-x and YOLOX-m HumanArt
(OpenMMLab, Apache 2.0), Depth Anything V2 Small (Apache 2.0; the larger ones are non-commercial)."""
import os, shutil, sys, urllib.request, zipfile, io

dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(os.path.join(dst, 'sam2'), exist_ok=True); os.makedirs(os.path.join(dst, 'rtmw'), exist_ok=True); os.makedirs(os.path.join(dst, 'depth'), exist_ok=True)
FILES = [
    ('https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth', 'depth/depth_anything_v2_vits.pth', None),
    ('https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt', 'sam2/sam2.1_hiera_base_plus.pt', None),
    ('https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip', 'rtmw/rtmw-x_384x288.onnx', '.onnx'),
    ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip', 'rtmw/yolox_m_humanart.onnx', '.onnx'),
]
for url, name, member in FILES:
    out = os.path.join(dst, name)
    if os.path.exists(out): print('have', name); continue
    print('fetch', url, flush=True)
    data = urllib.request.urlopen(url, timeout=600).read()
    if member:
        z = zipfile.ZipFile(io.BytesIO(data))
        src = [n for n in z.namelist() if n.endswith(member)][0]
        with z.open(src) as f, open(out, 'wb') as g: shutil.copyfileobj(f, g)
    else:
        open(out, 'wb').write(data)
    print('  ->', out, os.path.getsize(out) // 1_000_000, 'MB')
