"""Scene-color prompt: instructions for a vision model, and the cleanup of what it writes.

The goal is short color phrases for the setting only ("blue sky, green lawn"). Anything about
people, animals, clothing or painted surfaces is dropped, because a black-and-white photo
doesn't show those colors, and naming them invites hallucinations in the sampler.
"""
import re

INSTRUCTIONS = """You look at old photographs that are about to be restored and colorized. Name the natural colors of the setting so the colorizer gets the background right.

People are usually the main subject. Ignore them completely and look at everything around, behind and beneath them: the sky, water, plants, ground and natural materials.

Rules:
- Describe only things whose color is predictable: sky, clouds, water, grass, lawns, trees, foliage, bushes, soil, dirt, sand, rocks, snow, tree bark, bare wood, brick, concrete, stone, asphalt.
- Never mention people or animals, or anything they wear, hold or sit on. No faces, skin, hair or clothing.
- Leave out anything whose color can't be known from a black-and-white photo: painted walls, furniture, fabrics, rugs, wallpaper, flowers, toys, cars and signs.
- Include the sky only if part of it is visible in the frame. Many photos show no sky at all. Mention clouds only if you can see distinct clouds; a plain bright sky is just "blue sky".
- Only include things that are clearly visible. If you are unsure, leave it out.
- Use plain color words such as blue, green, gray and brown. No intensifiers such as bright, vivid, deep or fluffy.
- If the photo is already in color, use the colors you see, corrected for fading.
- Write 1 to 6 short color phrases, lowercase, separated by commas. No sentences and no other words.
- If nothing qualifies, write: none

Examples of good answers:
- A backyard: blue sky, green lawn, dark green trees, weathered gray wooden fence
- A river: clear green water, white foam on the rapids, gray rocks, dark green trees
- A forest: brown tree bark, dark green foliage, brown forest floor
- A living room or studio portrait: none"""

REQUEST = "List the natural colors of the setting in this photo."

# The model tends to add these large elements by reflex, so each one is confirmed with a yes/no question.
VERIFY = {
    "sky": (r"\bsky\b", "Is any part of the sky visible in this photo? Answer yes or no."),
    "clouds": (r"\bclouds?\b", "Are distinct clouds visible in the sky in this photo? Answer yes or no."),
    "water": (r"\b(water|river|lake|sea|ocean|pond|pool|stream|creek|waves?)\b",
              "Is there water, such as a river, lake, sea or pool, visible in this photo? Answer yes or no."),
    "snow": (r"\bsnow\b", "Is there snow visible in this photo? Answer yes or no."),
}

# Phrases containing any of these are dropped: subjects, what they wear or hold, and surfaces
# whose color a black-and-white photo can't tell.
BANNED = re.compile(r"\b(" + "|".join([
    r"people|persons?|man|men|woman|women|boys?|girls?|child|children|kids?|bab(y|ies)|toddlers?|family|crowd",
    r"he|she|they|his|her|their|faces?|skin|hair|eyes?|lips|smiles?|hands?|arms?|legs?|feet",
    r"shirts?|dress(es)?|clothes|clothing|jackets?|coats?|hats?|caps?|pants|shorts|shoes|socks|sweaters?|overalls|uniforms?|bows?|ribbons?",
    r"toys?|dolls?|balls?|bikes?|bicycles?|umbrellas?|blankets?|towels?",
    r"animals?|dogs?|puppy|cats?|kittens?|horses?|cows?|birds?|chickens?",
    r"cars?|trucks?|vehicles?|signs?|houses?|buildings?|walls?|siding|doors?|windows?|roofs?|porch|curtains?",
    r"furniture|chairs?|sofas?|couch|tables?|rugs?|carpets?|wallpaper|lamps?|paint(ed)?|flowers?|blossoms?",
]) + r")\b")
# Every word of a kept phrase must come from here: colors, setting elements, natural materials
# and plain modifiers. A ban list can't name every dog breed or toy; an allow-list can refuse them.
VOCAB = set("""
blue green gray grey brown white black red yellow orange pink tan beige olive silver golden rust
light dark pale clear murky muddy greenish bluish brownish grayish greyish reddish yellowish warm cool
sky skies cloud clouds horizon haze mist fog
water river lake sea ocean pond pool stream creek rapids foam waves ripples waterfall shore beach surf
grass lawn field meadow hay straw weeds moss ivy vines tree trees treetops foliage leaves leaf bush bushes
shrub shrubs hedge hedges plant plants pine pines oak palm palms evergreen evergreens needles branches
trunk trunks bark forest woods undergrowth canopy hills hill mountain mountains
soil dirt mud sand dust ground floor gravel pebbles rocks rock stones stone boulders boulder cliff cliffs
snow ice frost
wood wooden timber logs log planks boards fence fences post posts brick bricks concrete cement pavement
asphalt road path paths sidewalk driveway trail street curb steps step wall walls
weathered unpainted bare dry wet sunlit shaded shady shadowed soft distant rough smooth old natural
leafy rocky sandy grassy dusty calm rippling flowing overcast hazy cloudy partly thin tall dense sparse
mossy fallen scattered patchy patches patch fresh dried dead autumn summer winter spring
with and of on the a in at under along behind between near over
""".split())

# "gray stone wall" or "red brick wall" is a material with a known color, not a painted surface
MATERIAL_WALL = re.compile(r"\b(brick|stone|rock|concrete|cinder ?block|log|adobe)\b.*\bwalls?\b")
HEDGES = re.compile(r"\b(maybe|possibly|probably|perhaps|likely|appears?|seems?|might|could)\b")
INTENSIFIERS = re.compile(r"\b(bright|vivid|vibrant|deep|rich|saturated|fluffy|brilliant|intense|beautiful|lush)\s+")


def parse(text):
    text = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    text = text.lower().strip().strip("\"'`.")
    if not text or text in ("none", "none."):
        return []
    phrases, seen = [], set()
    for p in re.split(r"[,;]", text):
        p = INTENSIFIERS.sub("", p.strip().strip("\"'`.-* ")).strip()
        p = re.sub(r"^(and|or)\s+", "", p)
        if p and p not in seen and p != "none":
            seen.add(p)
            phrases.append(p)
    return phrases


def screen(phrases, max_phrases=6, max_words=8):
    """Split phrases into (kept, dropped-with-reason) by the deterministic rules."""
    kept, dropped = [], []
    for p in phrases:
        banned = {m.group(0) for m in BANNED.finditer(p)}
        if banned and not (MATERIAL_WALL.search(p) and banned <= {"wall", "walls"}):
            dropped.append((p, "subject or unknowable color"))
        elif HEDGES.search(p):
            dropped.append((p, "unsure"))
        elif unknown := [t for t in re.findall(r"[a-z]+", p) if t not in VOCAB]:
            dropped.append((p, f"not a setting word: {unknown[0]}"))
        elif re.search(r"\bwalls?\b", p) and not MATERIAL_WALL.search(p):
            dropped.append((p, "subject or unknowable color"))
        elif len(p.split()) > max_words:
            dropped.append((p, "too long"))
        elif len(kept) >= max_phrases:
            dropped.append((p, "over the limit"))
        else:
            kept.append(p)
    return kept, dropped


def needs_check(phrase):
    return [k for k, (pat, _) in VERIFY.items() if re.search(pat, phrase)]


def is_yes(answer):
    return (answer or "").strip().lower().strip(".!\"' ").startswith("yes")


def format_prompt(kept, prefix):
    return f"{prefix}{', '.join(kept)}." if kept else ""



OUTPAINT = ("The flat {color} band {where} is empty canvas, not part of the photo. Keep the photo "
            "exactly where it is and extend the scene outward to fill the band completely, continuing the "
            "surroundings naturally to the edges of the frame, with no border, frame or visible seam.")


def detect_padding(img, tol=3 / 255, line_frac=0.998, min_frac=0.02):
    """Solid-color padding on each side of img [H, W, 3] (0..1): {"top": px, ...} and the color, or None.

    A side is padded when its outermost line is one flat color (tol per channel, on line_frac of
    its pixels) and at least min_frac of the image deep. Feathering from Pad Image blends the
    photo's edge into the fill, inside the photo, so the band itself stays flat.
    """
    import torch

    H, W, _ = img.shape
    lines = {"top": img, "bottom": img.flip(0), "left": img.transpose(0, 1), "right": img.transpose(0, 1).flip(0)}
    found, colors = {}, []
    for side, view in lines.items():
        color = view[0].median(0).values
        flat = ((view - color).abs().amax(-1) <= tol).float().mean(1) >= line_frac
        depth = int(flat.long().cumprod(0).sum())
        if depth >= min_frac * view.shape[0] and depth < view.shape[0] // 2:
            found[side] = depth
            colors.append(color)
    if not found:
        return None
    color = torch.stack(colors).median(0).values
    if any((c - color).abs().max() > 4 * tol for c in colors):  # sides that disagree aren't one padding
        return None
    return {"sides": found, "color": [float(c) for c in color]}


def color_name(rgb):
    r, g, b = rgb
    if max(rgb) - min(rgb) > 0.08:
        return "solid-colored"
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if y < 0.12 else "white" if y > 0.88 else "gray"


def outpaint_instruction(pad, template=OUTPAINT):
    order = [s for s in ("top", "bottom", "left", "right") if s in pad["sides"]]
    names = {"top": "top", "bottom": "bottom", "left": "left side", "right": "right side"}
    if len(order) == 4:
        where = "around all four edges"
    else:
        parts = [names[s] for s in order]
        where = "along the " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1])
    return template.format(color=color_name(pad["color"]), where=where)


def crop_padding(img, pad):
    s = pad["sides"]
    H, W = img.shape[:2]
    return img[s.get("top", 0):H - s.get("bottom", 0), s.get("left", 0):W - s.get("right", 0)]
