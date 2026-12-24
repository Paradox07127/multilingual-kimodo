"""usage: record_examples.py [URL]     (the motion service's Python, with demo.py running and everything installed)
Records what the page plays without a service: every sentence below, in three languages, with both text encoders and both motion models,
seed 0, 4 seconds. Nothing is picked out. web/examples gets index.json, skeleton.json and one file per sentence and
motion model."""
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parents[1] / 'web/examples'
SEED, SECONDS = 0, 4
SENTENCES = [  # weak: one of the encoder's known weak spots
    {'zh': '挥挥右手，打个招呼', 'ja': '右手を振って挨拶する', 'en': 'A person waves hello with their right hand.'},
    {'zh': '往前走几步，然后转身', 'ja': '前に数歩歩いて、振り返る', 'en': 'A person walks forward a few steps, then turns around.'},
    {'zh': '用右手摸一下左肩', 'ja': '右手で左の肩に触れる', 'en': 'A person touches their left shoulder with their right hand.'},
    {'zh': '蹲下来，再慢慢站起来', 'ja': 'しゃがんで、ゆっくり立ち上がる', 'en': 'A person squats down, then slowly stands up.'},
    {'zh': '开心地跳舞', 'ja': '楽しそうに踊る', 'en': 'A person dances happily.'},
    {'zh': '先抬起左臂，再抬起右臂', 'ja': '左腕を上げてから、右腕を上げる', 'en': 'A person raises the left arm and then the right arm.', 'weak': 'order'},
    {'zh': '捧腹大笑', 'ja': 'お腹を抱えて笑う', 'en': 'A person holds their belly and laughs hard.', 'weak': 'phrase'},
    {'zh': '跳两下', 'ja': '2回ジャンプする', 'en': 'A person jumps twice.', 'weak': 'count'},
]


def post(url, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=90) as r:
        return r.read()


def wait_ready(url, model, encoders):
    for encoder in encoders:
        post(url, '/api/start', {'model': model, 'encoder': encoder})
    for _ in range(300):
        with urllib.request.urlopen(url + '/api/status', timeout=10) as r:
            services = json.load(r)['services']
        states = [services[f'{model}/{e}'] for e in encoders]
        if any(s['state'] == 'failed' for s in states):
            sys.exit(json.dumps(states, indent=1))
        if all(s['state'] == 'ready' for s in states):
            return
        time.sleep(1)
    sys.exit(f'{model} did not get ready')


def packed(values, scale):
    return base64.b64encode(np.round(values * scale).astype('<i2').tobytes()).decode()


def skeleton():
    from kimodo.skeleton.registry import build_skeleton
    s = build_skeleton(30)
    return {'names': list(s.bone_order_names), 'parents': s.joint_parents.tolist(), 'neutral': np.round(s.neutral_joints.numpy(), 5).tolist()}


def main(url='http://127.0.0.1:48931'):
    for model in ('kimodo', 'ardy'):
        wait_ready(url, model, ('multilingual', 'translating'))
        for i, sentence in enumerate(SENTENCES):
            clips = {}
            for encoder in ('multilingual', 'translating'):
                for lang in ('zh', 'ja', 'en'):
                    body = {'model': model, 'encoder': encoder, 'prompt': sentence[lang], 'seconds': SECONDS, 'seed': SEED}
                    with np.load(io.BytesIO(post(url, '/api/generate', body))) as z:
                        joints, turns = z['posed_joints'][0], z['global_rot_mats'][0]
                    quaternions = Rotation.from_matrix(turns.reshape(-1, 3, 3)).as_quat()  # x, y, z, w
                    clips[f'{encoder}/{lang}'] = {'mm': packed(joints, 1000), 'quat': packed(quaternions, 32767)}
            (OUT / f'{model}-{i}.json').write_text(json.dumps(clips), encoding='utf-8')
            print(model, i, flush=True)
    (OUT / 'index.json').write_text(json.dumps({'date': time.strftime('%Y-%m-%d'), 'seed': SEED, 'seconds': SECONDS, 'sentences': SENTENCES}, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'skeleton.json').write_text(json.dumps(skeleton()), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
