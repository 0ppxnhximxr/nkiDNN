"""R-T4: MOSS-Image 기준 프롬프트 묶음(moss_prompts.json)을 만든다. GPU 인스턴스의 ~/venvs/moss에서 실행한다.

    cd ~/nkidnn/moss-ref/remote && ~/venvs/moss/bin/python moss_prompts_build.py [--out moss_prompts.json]

문장은 모두 이 파일에 우리가 쓴 것이다(저작물 인용 없음). 긴 프롬프트는 우리가 쓴 낱말 목록에서
고정 seed로 항목을 골라 조립한다. 토큰 수는 공식 토크나이저 + 채팅 템플릿(enable_thinking=True,
4096에서 오른쪽 자르기)으로 센다(moss_common.prompt_length). 같은 입력이면 같은 파일이 나온다.

L 목표(1024², 12개): 12, 23, 34, 62, ~150, ~300, 512, ~1000, ~1500, ~2500, ~3500, 4096(잘림).
플랜의 "~600"은 정확히 512로 잡았다(M-T2의 통과 대조 L=512와 버킷 경계 512에 맞춘다).
1456²는 L 34, ~300, ~1500, 4096, 2048²는 62, 512, ~1500, 4096의 프롬프트를 다시 쓴다.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moss_common as mc  # noqa: E402

# --------------------------------------------------------------------------- 손으로 쓴 짧은·중간 프롬프트

SHORT = {
    "p012": "a waterfall",
    "p023": "watercolor sketch, quiet fishing village at dawn, soft morning mist",
    "p034": ("An old wooden rowboat tied to a stone pier on a calm lake, with autumn trees reflected in the "
             "still water."),
    "p062": ("A cozy bakery counter at seven in the morning: trays of braided bread, a chalkboard menu "
             "with prices, steam rising from a copper kettle, and warm window light falling across "
             "flour-dusted wooden shelves. Shot on a 35mm film lens."),
}

MEDIUM_150 = (
    "A wide, high-detail photograph of a mountain railway station on a clear winter afternoon. A red "
    "two-car train waits at the single platform, its windows fogged from the warm air inside. Snow is "
    "piled along the edge of the platform and on the slanted roof of the small timber station house, "
    "where a round clock above the door reads a quarter past three. A few passengers in wool coats and "
    "knitted hats carry skis and backpacks toward the train. Behind the station, a steep valley opens "
    "toward jagged peaks with long blue shadows, and a thin line of smoke rises from a farmhouse chimney "
    "on the far slope. Crisp air, sharp focus, natural colors."
)

MEDIUM_300 = (
    "An editorial illustration for a magazine feature about urban gardening, drawn in a clean flat style "
    "with soft grain texture and a limited palette of sage green, terracotta, cream, and deep navy. The "
    "scene shows the rooftop of a five-story brick apartment building in the early evening. Raised "
    "wooden planter boxes run along the parapet, filled with tomato vines tied to bamboo stakes, rows of "
    "lettuce, a tangle of nasturtiums, and tall sunflowers leaning toward the setting sun. In the middle "
    "of the roof a young woman in rolled-up overalls waters a bed of herbs with a dented metal watering "
    "can, while an older man sits on an upturned crate repairing a drip irrigation hose. A small boy "
    "kneels beside a wooden bin labeled COMPOST and peers at an earthworm in his palm. String lights hang "
    "between two poles above a folding table set with mismatched mugs and a teapot. A water tower and the "
    "silhouettes of neighboring rooftops, some with their own gardens and solar panels, fill the "
    "background under a sky that fades from peach to dusky blue. Pigeons rest on a ledge, a bicycle leans "
    "against the stairwell door, and a hand-painted sign on the door says ROOF GARDEN, MEMBERS WELCOME. "
    "Balanced composition with the woman slightly left of center, gentle long shadows, and a calm, "
    "hopeful mood. No text other than the two painted signs."
)

LONG_512 = (
    "A richly detailed cinematic still from a quiet science fiction film, set inside the observation "
    "deck of a research station built into the side of an ice cliff on a distant moon. The room is long "
    "and low, with a curved ceiling of brushed aluminum panels and a continuous window that wraps around "
    "the far wall. Through the window, a gas giant fills nearly half of the sky, its banded clouds in "
    "shades of amber, cream, and rust, with a storm system like a dark eye near its lower edge. Thin "
    "rings cut across the planet at a shallow angle and cast a faint shadow line over its surface. Below "
    "the window, a frozen plain stretches toward a range of pale blue ice ridges, and two small tracked "
    "vehicles with yellow lights crawl along a marked route toward a drilling tower in the distance. "
    "Inside the room, three scientists work at a long console. On the left, a tall man with a gray beard "
    "and a knitted cap studies a holographic map of the subsurface ocean, rendered as layers of glowing "
    "contour lines in teal. In the center, a woman with short black hair and a patched orange jumpsuit "
    "leans over a microscope connected by a coiled cable to a tablet, where a magnified image of a "
    "translucent, many-armed organism is displayed. On the right, a younger researcher with headphones "
    "around her neck types notes on a battered keyboard, a mug of tea steaming beside her elbow, and a "
    "small potted fern under a grow lamp adds a spot of green. The console is cluttered with sample "
    "tubes in a foam rack, a paper notebook with handwritten equations, a roll of gray tape, and a "
    "photograph of a beach pinned under a magnet. Warm interior light from recessed strips contrasts "
    "with the cold, diffuse light of the planet, giving the faces a mix of orange and blue tones. Fine "
    "frost patterns creep along the lower corners of the window glass. Reflections of the console "
    "screens float faintly over the view outside. The camera sits at chest height near the doorway, "
    "using a wide lens with slight barrel distortion, and the depth of field is deep enough to keep both "
    "the scientists and the planet in focus. Subtle film grain, muted contrast, and a calm, curious "
    "atmosphere, as if this is an ordinary night shift in an extraordinary place. A small status display "
    "near the door shows the station name ARCTURUS DEEP and the local time 02:14, in clean white sans "
    "serif letters. Everything feels lived in, practical, and carefully maintained, with scuffs on the "
    "floor plates, labels on every cable, and a hand-written sign taped to a locker that reads DO NOT "
    "MOVE THE CORE SAMPLES. The overall color grade leans slightly teal in the shadows and warm in the "
    "highlights, with soft bloom around the brightest lights and a gentle vignette at the corners."
)

# --------------------------------------------------------------------------- 긴 프롬프트용 낱말 목록(우리가 쓴 것)

SUBJECTS = [
    "a street musician playing a battered cello", "a pair of foxes curled together in tall grass",
    "a glassblower lifting a glowing orange bulb on a long pipe", "an elderly clockmaker adjusting tiny gears",
    "a girl flying a kite shaped like a carp", "a delivery cyclist balancing three stacked pizza boxes",
    "a lighthouse keeper polishing a giant brass lens", "a heron standing on one leg in shallow water",
    "a chef tossing noodles in a flaming wok", "two astronauts planting a flag made of patched fabric",
    "a potter shaping a tall vase on a spinning wheel", "a sleeping cat on a pile of hand-knitted sweaters",
    "a beekeeper lifting a frame dripping with honey", "a robot gardener trimming a hedge into a spiral",
    "a fisherman mending a net on an overturned boat", "a crowd of umbrellas crossing a rainy intersection",
    "a violin maker varnishing an unfinished instrument", "a snow leopard watching from a rocky ledge",
    "a child building a sandcastle with seashell windows", "a librarian on a rolling ladder reaching high shelves",
    "a blacksmith hammering a red-hot horseshoe", "a group of penguins sliding down an icy slope",
    "a painter working on a huge mural of whales", "an owl perched on a moss-covered gravestone",
    "a tailor pinning the hem of a velvet coat", "a vendor arranging pyramids of oranges and lemons",
    "a mechanic sliding under an old blue pickup truck", "a family of ducks crossing a cobblestone lane",
    "a mountaineer roped to a frozen waterfall", "a juggler tossing burning torches at night",
    "a florist wrapping sunflowers in brown paper", "a train conductor checking a silver pocket watch",
]
SETTINGS = [
    "in a narrow alley strung with paper lanterns", "on a windswept cliff above a gray sea",
    "inside a greenhouse fogged with warm moisture", "on the rooftop of a crowded apartment block",
    "beside a canal lined with leaning brick houses", "in a desert canyon with striped red walls",
    "under the arches of an abandoned train station", "in a bamboo forest with light falling in stripes",
    "at the edge of a frozen lake under the northern lights", "in a busy night market full of steam and signs",
    "on a wooden pier stretching into a misty fjord", "in a sunlit attic packed with old trunks",
    "inside a tiled public bath with a vaulted ceiling", "on a terraced hillside of tea bushes",
    "in a subway car late at night", "at a crossroads in a sleepy farming village",
    "beneath a giant fig tree with hanging roots", "inside a cathedral-like hall of server racks",
    "on the deck of a cargo ship in heavy swell", "in a field of lavender with distant hills",
]
LIGHTS = [
    "soft overcast light", "low golden sunset light", "cold blue moonlight", "harsh midday sun",
    "flickering candlelight", "neon reflections in puddles", "hazy morning backlight",
    "dramatic light through storm clouds", "warm tungsten interior light", "dappled light through leaves",
]
STYLES = [
    "loose watercolor wash", "crisp ink line art with flat color", "grainy medium-format film photograph",
    "thick impasto oil paint", "clean vector illustration", "pastel chalk on toned paper",
    "detailed pencil cross-hatching", "glossy 3D render with soft shadows", "woodblock print texture",
    "documentary photograph with natural color",
]
CAMERAS = [
    "wide establishing shot", "close-up at eye level", "low angle looking up", "overhead view",
    "over-the-shoulder framing", "medium shot with shallow depth of field", "long telephoto compression",
    "slightly tilted dutch angle",
]
COLORS = ["crimson", "teal", "mustard yellow", "slate gray", "olive green", "coral pink", "cobalt blue",
          "burnt orange", "ivory", "plum purple", "charcoal black", "mint green"]
MATERIALS = ["weathered wood", "hammered copper", "frosted glass", "woven rattan", "polished marble",
             "rough concrete", "brushed steel", "glazed ceramic", "faded canvas", "braided rope"]
OBJECTS = ["teapot", "bicycle", "street lamp", "wall clock", "folding chair", "paper kite", "umbrella",
           "suitcase", "typewriter", "flower pot", "birdcage", "rocking horse", "radio", "lantern",
           "bookshelf", "music box", "weather vane", "picnic basket", "rowing oar", "chess board"]
POSITIONS = ["top left", "top center", "top right", "middle left", "center", "middle right",
             "bottom left", "bottom center", "bottom right"]
PLANT_NAMES = ["Silverleaf Fern", "Copper Moss", "Lantern Lily", "Glass Thistle", "River Reed",
               "Ember Poppy", "Cloud Clover", "Stone Sage", "Velvet Orchid", "Frost Bell",
               "Amber Cress", "Dune Grass", "Ink Iris", "Salt Marigold", "Thunder Tulip", "Moon Vine"]
PLANT_PARTS = ["broad heart-shaped leaves with pale veins", "a single curled stem covered in fine hairs",
               "clusters of tiny star-shaped flowers", "a woody root shaped like a twisted rope",
               "seed pods that split into four papery wings", "narrow blade leaves with serrated edges",
               "a bulb wrapped in thin translucent skins", "petals that fade from white to deep violet",
               "thorny branches with waxy fruit", "a rosette of thick succulent leaves"]
HABITATS = ["damp forest floors", "salt marshes", "high alpine meadows", "sandy riverbanks",
            "limestone cliffs", "abandoned orchards", "volcanic slopes", "shaded canyon walls"]


def storyboard(rng: random.Random, n_panels: int) -> str:
    """연재 만화 한 쪽의 칸별 설명(산문)."""
    parts = [f"A single comic book page divided into {n_panels} panels arranged in a clean grid, "
             "telling a small wordless story. Consistent character design and color palette across all "
             "panels, thin black gutters, and hand-drawn panel borders."]
    for i in range(1, n_panels + 1):
        parts.append(
            f"Panel {i}: {rng.choice(SUBJECTS)} {rng.choice(SETTINGS)}, {rng.choice(LIGHTS)}, "
            f"{rng.choice(CAMERAS)}, rendered as {rng.choice(STYLES)}. A {rng.choice(COLORS)} "
            f"{rng.choice(OBJECTS)} made of {rng.choice(MATERIALS)} appears somewhere in the frame.")
    parts.append("The final panel mirrors the composition of the first one, closing the story.")
    return " ".join(parts)


def layout_json(rng: random.Random, n_items: int, width: int = 1024, height: int = 1024) -> str:
    """레이아웃 JSON 프롬프트(요소마다 bbox와 설명)."""
    items = []
    for i in range(n_items):
        x0 = rng.randrange(0, width - 160, 8)
        y0 = rng.randrange(0, height - 160, 8)
        w = rng.randrange(64, min(360, width - x0), 8)
        h = rng.randrange(64, min(360, height - y0), 8)
        items.append({
            "id": i + 1,
            "bbox": [x0, y0, x0 + w, y0 + h],
            "object": f"{rng.choice(COLORS)} {rng.choice(OBJECTS)}",
            "material": rng.choice(MATERIALS),
            "description": f"{rng.choice(SUBJECTS)}, {rng.choice(LIGHTS)}",
        })
    doc = {
        "canvas": {"width": width, "height": height, "background": "a sunlit plaza paved with warm stone",
                   "style": "grainy medium-format film photograph"},
        "global": {"mood": "busy but relaxed afternoon", "lighting": "low golden sunset light",
                   "camera": "wide establishing shot"},
        "elements": items,
        "text": [{"content": "PLAZA MARKET", "bbox": [312, 24, 712, 96], "font": "bold condensed serif",
                  "color": "ivory"}],
    }
    return json.dumps(doc, ensure_ascii=False)


def infographic(rng: random.Random, n_entries: int) -> str:
    """식물 도감 포스터(항목마다 이름·특징·서식지·색)."""
    parts = ["A large printed botanical field guide poster with a cream paper background, a dark green "
             "title banner reading FIELD GUIDE TO IMAGINARY PLANTS, and a neat grid of numbered entries. "
             "Each entry has a small hand-colored illustration, a bold name label, and two short lines "
             "of descriptive text in a clean serif font. Thin brown rules separate the entries."]
    for i in range(1, n_entries + 1):
        name = rng.choice(PLANT_NAMES)
        parts.append(
            f"Entry {i}, {rng.choice(POSITIONS)} area: the {name}, drawn with {rng.choice(PLANT_PARTS)} "
            f"and {rng.choice(PLANT_PARTS)}, colored in {rng.choice(COLORS)} and {rng.choice(COLORS)}; "
            f"its caption says it grows on {rng.choice(HABITATS)} and blooms in "
            f"{rng.choice(['early spring', 'late summer', 'the first frost', 'the rainy season'])}.")
    parts.append("A small legend in the bottom margin explains the symbols for sun, shade, and water.")
    return " ".join(parts)


def catalog(rng: random.Random, n_entries: int) -> str:
    """잘림 확인용으로 아주 긴 프롬프트(박물관 소장품 목록 벽)."""
    parts = ["A museum wall covered from floor to ceiling with a detailed catalog of small objects in "
             "glass cases, photographed straight on in even gallery light. Every case has a printed "
             "label describing the object in careful detail."]
    for i in range(1, n_entries + 1):
        parts.append(
            f"Case {i} holds a {rng.choice(COLORS)} {rng.choice(OBJECTS)} made of {rng.choice(MATERIALS)}, "
            f"decorated with a scene of {rng.choice(SUBJECTS)} {rng.choice(SETTINGS)}; the label notes "
            f"that it was found {rng.choice(['in a flooded cellar', 'under a church floor', 'in a sealed attic', 'inside a hollow tree', 'on a shipwreck'])} "
            f"and restored using {rng.choice(MATERIALS)}.")
    return " ".join(parts)


# --------------------------------------------------------------------------- 길이 맞추기


def grow_to(tok, make, target: int, lo: int, hi: int):
    """make(n)의 n을 늘려 L이 target에 가장 가까운 것을 고른다(lo <= L <= hi여야 한다)."""
    best = None
    if make(1) == make(2):  # 손으로 쓴 고정 문장
        L = mc.prompt_length_untruncated(tok, make(1))
        if not lo <= L <= hi:
            raise RuntimeError(f"hand text L={L} is outside [{lo}, {hi}]")
        return make(1), L
    for n in range(1, 400):
        text = make(n)
        L = mc.prompt_length_untruncated(tok, text)
        if best is None or abs(L - target) < abs(best[1] - target):
            best = (text, L, n)
        if L > hi:
            break
    text, L, n = best
    if not lo <= L <= hi:
        raise RuntimeError(f"could not reach L~{target}: best {L}")
    return text, L


def trim_words_to(tok, text: str, target: int) -> str:
    """낱말 경계에서 잘라 L이 정확히 target이 되는 가장 긴 앞부분."""
    words = text.split(" ")
    lo, hi = 1, len(words)
    # L은 낱말 수에 대해 증가하므로 이분 탐색으로 target 근처를 찾고 주변을 훑는다
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mc.prompt_length_untruncated(tok, " ".join(words[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    for k in range(lo, max(lo - 40, 0), -1):
        if mc.prompt_length_untruncated(tok, " ".join(words[:k])) == target:
            return " ".join(words[:k])
    raise RuntimeError(f"no word-boundary prefix with L == {target}")


def build(tok) -> dict:
    prompts = []

    def add(pid, text, target, kind):
        L_full = mc.prompt_length_untruncated(tok, text)
        ids = mc.prompt_token_ids(tok, text)
        prompts.append({"id": pid, "target": target, "L": len(ids), "L_untruncated": L_full, "kind": kind,
                        "chars": len(text), "token_sha256": mc.token_sha256(ids), "text": text})

    for pid, text in SHORT.items():
        add(pid, text, int(pid[1:]), "hand")
        if prompts[-1]["L"] != int(pid[1:]):
            raise RuntimeError(f"{pid}: L={prompts[-1]['L']}")
    t, _ = grow_to(tok, lambda n: MEDIUM_150, 150, 120, 180)
    add("p150", t, "~150", "hand")
    t, _ = grow_to(tok, lambda n: MEDIUM_300, 300, 260, 340)
    add("p300", t, "~300", "hand")
    add("p512", trim_words_to(tok, LONG_512, 512), 512, "hand, trimmed at a word boundary")
    t, _ = grow_to(tok, lambda n: layout_json(random.Random(1000), n), 1000, 950, 1050)
    add("p1000", t, "~1000", "generated layout JSON")
    t, _ = grow_to(tok, lambda n: storyboard(random.Random(1500), n), 1500, 1430, 1570)
    add("p1500", t, "~1500", "generated comic storyboard")
    t, _ = grow_to(tok, lambda n: infographic(random.Random(2500), n), 2500, 2400, 2600)
    add("p2500", t, "~2500", "generated field-guide poster")
    t, _ = grow_to(tok, lambda n: layout_json(random.Random(3500), n), 3500, 3380, 3620)
    add("p3500", t, "~3500", "generated layout JSON")
    t, _ = grow_to(tok, lambda n: catalog(random.Random(4096), n), 4600, 4400, 4800)
    add("p4096", t, "4096 (truncated)", "generated museum catalog, longer than 4096")

    # 이미지 목록. 순서 = 생성 순서. subset = 1024² 부분 묶음(BF16 대 FP32 폭을 먼저 잰다).
    capture_1024 = ["p012", "p034", "p062", "p512", "p1500", "p4096"]
    images = []
    seeds_a = {p["id"]: 1000 + i for i, p in enumerate(prompts)}
    for pid in capture_1024:
        images.append({"prompt": pid, "width": 1024, "height": 1024, "seed": seeds_a[pid],
                       "capture": True, "subset": True})
    for p in prompts:
        if p["id"] not in capture_1024:
            images.append({"prompt": p["id"], "width": 1024, "height": 1024, "seed": seeds_a[p["id"]],
                           "capture": False, "subset": False})
    for p in prompts:
        images.append({"prompt": p["id"], "width": 1024, "height": 1024, "seed": 2000 + seeds_a[p["id"]] - 1000,
                       "capture": False, "subset": False})
    for pid in ["p034", "p300", "p1500", "p4096"]:
        images.append({"prompt": pid, "width": 1456, "height": 1456, "seed": 3000 + seeds_a[pid] - 1000,
                       "capture": True, "subset": False})
    for pid in ["p062", "p512", "p1500", "p4096"]:
        images.append({"prompt": pid, "width": 2048, "height": 2048, "seed": 4000 + seeds_a[pid] - 1000,
                       "capture": True, "subset": False})

    long = [q for q in prompts if q["id"] == "p4096"][0]
    if not (long["L_untruncated"] > 4096 and long["L"] == 4096):
        raise RuntimeError(f"p4096 is not truncated to 4096: {long['L_untruncated']} -> {long['L']}")
    neg_ids = mc.prompt_token_ids(tok, "")
    return {
        "about": "MOSS-Image reference prompt set (our own sentences). L counts the official chat template "
                 "(add_generation_prompt=True, enable_thinking=True) and right truncation at 4096. "
                 "token_sha256 = SHA-256 of the UTF-8 string of the comma-separated decimal token ids.",
        "hf_repo": mc.HF_REPO, "hf_revision": mc.HF_REVISION,
        "sampling": {"steps": mc.DEFAULT_STEPS, "guidance_scale": mc.DEFAULT_CFG,
                     "uncond_skip_layers": list(mc.DEFAULT_UNCOND_SKIP), "shift": 5.0},
        "negative": {"id": "neg_empty", "text": "", "L": len(neg_ids), "token_sha256": mc.token_sha256(neg_ids)},
        "capture_steps": [0, 25, 49],
        "prompts": prompts,
        "images": images,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "moss_prompts.json"))
    args = p.parse_args()
    tok = mc.load_tokenizer()
    doc = build(tok)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for q in doc["prompts"]:
        mc.log(f"{q['id']:>6}  target {str(q['target']):>17}  L {q['L']:>5}  untruncated {q['L_untruncated']:>5}"
               f"  chars {q['chars']:>6}  {q['kind']}")
    mc.log(f"negative L {doc['negative']['L']}, images {len(doc['images'])}")


if __name__ == "__main__":
    main()
