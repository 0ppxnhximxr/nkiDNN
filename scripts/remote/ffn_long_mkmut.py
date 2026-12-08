"""K3-T4 변이 패치 만들기: 고친 커널(ffn_glu.py)에서 문자열 하나를 바꾼 판과의 unified diff를 patch -p1 형식으로 쓴다."""
import difflib
import os
import sys

root = sys.argv[1]
out = sys.argv[2]
rel = "nkidnn/kernels/ffn_glu.py"
src = open(os.path.join(root, rel), encoding="utf-8").read()
MUTS = {
    # (가) 구간 나누기를 끈다: 링 한 벌을 커널 전체에서 쓴다(고치기 전과 같은 명령열 -> 긴 길이 절벽이 다시 보여야 한다)
    "noseg": [("        seg_blocks = glu_seg_blocks(Dt, Ht_c, _cdiv(tok_block, F_MOV), w_chunk, len(blocks))\n",
               "        seg_blocks = max(1, len(blocks))   # MUT noseg\n")],
    # (나) 구간 경계에서 다음 블록의 정규화를 빼먹는다: 새 구간의 첫 블록이 이전 블록의 hn(예전 값)을 읽는다
    "stale_hn": [("        nxt = phases_for(bi + 1, ln_presum, False) if bi + 1 < len(blocks) else []\n",
                  "        nxt = (phases_for(bi + 1, ln_presum, False)\n"
                  "               if bi + 1 < len(blocks) and seg_of[bi + 1] == seg_of[bi] else [])   # MUT stale_hn\n")],
    # (나') 구간 경계에서 블록 하나를 건너뛴다(새 구간의 첫 블록을 계산하지 않는다)
    "skip_block": [("        if seg_of[bi] not in rings:\n",
                    "        if bi > 0 and seg_of[bi] != seg_of[bi - 1]:   # MUT skip_block\n"
                    "            rings[seg_of[bi]] = new_rings()\n"
                    "            continue\n"
                    "        if seg_of[bi] not in rings:\n")],
}
os.makedirs(out, exist_ok=True)
for name, reps in MUTS.items():
    t = src
    for old, new in reps:
        assert t.count(old) == 1, (name, old)
        t = t.replace(old, new)
    d = difflib.unified_diff(src.splitlines(True), t.splitlines(True), fromfile="a/" + rel, tofile="b/" + rel)
    with open(os.path.join(out, name + ".patch"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(d)
    print(name, "ok")
