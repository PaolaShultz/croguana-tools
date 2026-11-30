"""Python reference for judge-rs: runs the real candidates.judge (url='' so the MT-domain rule is a no-op) on JSONL
{"text": ...} from stdin; writes {"r": reason} or {"w": words, "t": cleaned} per line. Usage: ref_judge.py [--list-ok]"""
import json, sys
V1 = '<TINYLMS>/current/datasets/minimind-pretrain-curated-v1'
V2 = '<TINYLMS>/current/datasets/minimind-pretrain-curated-v2'
sys.path.insert(0, V1 + '/deps'); sys.path.insert(0, V1); sys.path.insert(0, V2)
import candidates as C
list_ok = '--list-ok' in sys.argv
w = sys.stdout.write
for line in sys.stdin:
    if not line.strip():
        continue
    why, ok = C.judge(json.loads(line)['text'], '', list_ok)
    w(json.dumps({'r': why}) + '\n' if why else json.dumps({'w': ok[1], 't': ok[2]}, ensure_ascii=False) + '\n')
