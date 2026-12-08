"""Fibo 2 edit prompts in the format that the model was trained on, a VGL caption of the result plus an edit_instruction.

Bria's pipeline turns an edit into a structured caption describing the FINAL image and a
short imperative instruction (TextEncodeFibo2 passes a JSON prompt with an "edit_instruction"
key through as exactly that). A plain-text prompt reaches Fibo as the instruction alone, with
nothing describing the result, so any area that the text doesn't name gets no guidance.

A vision model writes the caption. For close portraits it describes the person's clothing
and gear in detail; for groups and distant people it leaves people undescribed (they're
only mentioned generically), since detailed descriptions of small figures invite invented
people. A deterministic cleanup enforces the schema and drops damage words and edit verbs.
"""
import json
import re

_INTRO = """You write structured captions for an image-editing model that restores and colorizes old photographs. You receive the old photograph: it may be black and white, sepia, faded, scratched, stained, soft or grainy. Write a JSON caption of the FINAL image: the same moment, the same people, framing and pose, as a clean, sharp, well-exposed photograph in natural, true-to-life color. It is the same photograph restored, not a modern studio shot: real people with real skin, real fabric and real light.

The editing model renders exactly what your caption says, including how it says the image looks. Anything you write about the condition of the old print comes back in the result: call the background soft and it stays blurred, call the sky hazy and it stays washed out, call the colors pale and they come out faded. So describe the scene in front of the camera, never the print in your hands. The same goes the other way: every face detail you write gets redrawn, and overstated colors come out overstated."""

_DESCRIBE = """Describe the scene, as it really was:
- Focus: the subjects are in sharp focus. Mention background blur only for deliberate shallow depth of field behind a close subject; never describe a person or the main subject as soft, blurry or out of focus.
- Sky: describe it as the weather really was. A blank, white or washed-out sky on a sunny day is a clear blue sky; describe clouds only where their shapes are visible.
- Color: give every thing its own true-to-life color, natural and believable ("navy wool", "pale pink cotton" for a garment that is pale pink). Name colors plainly, without intensifiers such as vivid, bright, striking, piercing or rich, which come out oversaturated. The color_scheme describes the real colors of the scene, not the photograph: never call the image as a whole soft, pale, muted, faded, dull, washed-out, desaturated or low-contrast.
- Light: clean natural light, with the direction and shadows you see, and natural contrast with clear highlights and shadow detail.
- Era: date the things in the scene, such as clothing, hairstyles, cars and buildings ("1940s sedan"), never the photograph itself: no "vintage photo", "old snapshot", "film look", "Kodachrome" or "1940s photograph".
- Mood: the mood of the moment (joyful, calm, proud), never the feeling of looking at an old photo (no "nostalgic", "wistful", "timeless", "retro").

Never describe the old print's condition or the camera's limits: no blur, softness, grain, noise, haze, fading, discoloration, color casts, low contrast, over- or underexposure, vignetting, light leaks, dust, scratches, creases, stains, tears, borders, mounts or paper texture. The one exception is handwriting or text written on the photo, such as a signature or a dedication, often faint pencil or ink near an edge: look for it, and describe it with its exact words (or as an illegible handwritten line), its color and where it is."""

_RULES_COMMON = """- Known facts from the user override your guesses. Use them.
- Describe the final image only: no "black and white", "monochrome", "sepia", "old photo", and no edit words such as "restored", "colorized", "changed", "now", "original".
- Write in plain present tense."""

_KEYS_TAIL = """- "background_setting": the environment, with its natural colors.
- "lighting": {"conditions", "direction", "shadows"}.
- "aesthetics": {"composition", "color_scheme", "mood_atmosphere"}.
- "photographic_characteristics": {"depth_of_field", "focus", "camera_angle", "lens_focal_length"}.
- "context": one sentence on what the photograph shows, for example "A family photograph of two siblings on a summer afternoon." """

PORTRAIT = f"""{_INTRO}

This photo is a close portrait. Describe what each person wears in detail so the colorizer can render every part of it: every garment with its material, texture and color, headwear, eyewear, scarves, collars, straps, buttons and any equipment, plus pose and expression.

Faces: describe only the expression (a broad smile, a calm look) and where the person looks. The photo defines the face, and every facial detail in your caption gets redrawn until the person stops looking like themselves. So never describe eyes, eyelids, brows, nose, lips, teeth, cheeks, jaw, ears, wrinkles, laugh lines, freckles, or skin smoothness or glow, in any field. For skin_tone_and_texture give a plain skin tone only ("fair skin"). If the known facts give an eye or hair color, state it exactly once, plainly ("blue eyes"), in that person's description field and nowhere else, not even in short_description: repeating it makes the editing model exaggerate it.

{_DESCRIBE}

Rules:
- Describe only what is visible. Never add people, objects, accessories, jewelry or text that you cannot see.
- Use the exact number of people in the photo. Each person is one object.
- Colors: the photo has little or no color, so give each thing its most likely natural color: leather is brown, sheepskin fleece is cream, denim is blue, foliage is green. Where the color can't be inferred from the material, choose a plain natural color for it, or say "dark" or "light".
- appearance_details and texture are for clothing, gear and objects, never the face.
- Describe the background's content as it is. Do not invent scenery or props.
{_RULES_COMMON}

Output ONLY one JSON object, no Markdown, with these keys:
- "short_description": one or two sentences summarizing the final image, 60 words maximum.
- "objects": array. One object per person, then up to 3 other prominent things. Each object has "description" (50 words maximum), "location", "relative_size", "shape_and_color", "texture", "appearance_details". Each person also has "pose", "expression", "clothing" (every visible garment with material and color, 80 words maximum), "gender".
{_KEYS_TAIL}"""

SCENE = f"""{_INTRO}

This photo shows people at a distance or in a group. Mention people and animals only generically ("people", "children", "a dog"): never count them, and never describe their clothing, faces, hair, fur or colors. The image itself shows them. Describe the setting and the light.

{_DESCRIBE}

Rules:
- Describe only what is visible. Never add objects or text that you cannot see.
- Colors: the photo has little or no color, so give each thing its most likely natural color: skies are blue, grass and foliage are green, dirt is brown, bare wood is brown or weathered gray. Leave out painted surfaces, fabrics and anything else whose color can't be inferred.
- Include the sky only if part of it is visible in the frame.
{_RULES_COMMON}

Output ONLY one JSON object, no Markdown, with these keys:
- "short_description": one sentence about the scene, 40 words maximum.
- "objects": array of up to 3 prominent things in the setting that are not people or animals (for example a tree, a fence, a river), each with "description" (40 words maximum), "location", "shape_and_color", "texture". Use an empty array if nothing qualifies.
{_KEYS_TAIL}"""
REQUEST = "Write the JSON caption of the final image."

INSTRUCTION = ("Restore and colorize the photograph: remove every scratch, crease, stain, speck of dust and sign of "
               "fading, and render it as a clean, natural full-color photograph.")

KEYS = {
    "short_description": str, "objects": list, "background_setting": str, "lighting": ("conditions", "direction", "shadows"),
    "aesthetics": ("composition", "color_scheme", "mood_atmosphere"),
    "photographic_characteristics": ("depth_of_field", "focus", "camera_angle", "lens_focal_length"), "context": str,
}
OBJECT_KEYS = ("description", "location", "relative_size", "shape_and_color", "texture", "appearance_details", "relationship",
               "orientation", "pose", "expression", "clothing", "action", "gender", "skin_tone_and_texture")

# sentences describing damage or the edit itself don't belong in a caption of the result
DAMAGE_OR_EDIT = re.compile(r"\b(blurr\w*|out[- ]of[- ]focus|unsharp|soft[- ]focus|low[- ]contrast|washed[- ]out|"
                            r"over-?exposed|under-?exposed|vignett\w*|light leaks?|nostalgi\w*|"
                            r"black[- ]and[- ]white|monochrom\w*|sepia|gr[ae]yscale|desaturated|faded|fading|scratch\w*|"
                            r"stain\w*|damage\w*|torn|tears?|creases?|creased|dust|specks?|grain(?:y)?|noise|old photo\w*|"
                            r"restor\w*|coloriz\w*|colouris\w*|retouch\w*|edited|changed|original(?:ly)?)\b", re.I)
PEOPLE_OR_ANIMALS = re.compile(r"\b(people|persons?|man|men|woman|women|boys?|girls?|child|children|kids?|bab(?:y|ies)|"
                               r"toddlers?|family|crowd|figures?|he|she|they|animals?|dogs?|puppy|cats?|horses?|birds?)\b", re.I)


def parse(text):
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _clean_text(s):
    """Remove the parts of a text about damage, print defects or the edit; returns '' if nothing is left.

    Only the offending clause goes, not its whole sentence: a field is often a single sentence, and
    dropping it would leave Fibo with nothing there at all (no background description, say), which
    it fills by inventing one."""
    if not isinstance(s, str):
        return ""
    kept = []
    for sentence in re.split(r"(?<=[.!?;])\s+", s.strip()):
        if not sentence:
            continue
        sentence = _strip_quality_words(sentence)
        if sentence and not DAMAGE_OR_EDIT.search(sentence):   # damage and edit talk still drops the sentence
            kept.append(sentence)
    return " ".join(kept).strip()


# print-quality words go with any softening word before them ("softly out of focus"), and the rest of the
# sentence stays
QUALITY = re.compile(r"(?:\b(?:slightly|softly|somewhat|a bit|very|heavily|gently|mildly|lightly|rather|quite|subtly)\s+)?"
                     r"\b(?:blurr\w*|out[- ]of[- ]focus|unsharp|soft[- ]focus|low[- ]contrast|washed[- ]out|"
                     r"over-?exposed|under-?exposed|vignett\w*|light leaks?|nostalgi\w*|faded|fading|grainy|grain|"
                     r"desaturated)\b", re.I)
DANGLING = re.compile(r"\b(?:is|are|was|were|of|the|a|an|to|by|in|on|at|from)$", re.I)


def _strip_quality_words(sentence):
    """'A plain light gray backdrop, softly out of focus.' -> 'A plain light gray backdrop.';
    '' when only a fragment is left ('The sky is overexposed.')."""
    if not QUALITY.search(sentence):
        return sentence
    end = sentence[-1] if sentence[-1] in ".!?;" else "."
    t = QUALITY.sub("", sentence.rstrip(".!?;"))
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,;])", r"\1", t)
    t = re.sub(r"([,;])(\s*[,;])+", r"\1", t).strip(" ,;")
    while True:                                    # 'Joyful and' -> 'Joyful'
        u = re.sub(r"(?:,|\s+(?:and|or|but|with|while))\s*$", "", t, flags=re.I).strip(" ,;")
        if u == t:
            break
        t = u
    if len(t.split()) < 1 or DANGLING.search(t):
        return ""
    return t + end


def sanitize(caption, portrait, max_people=None):
    out = {}
    for key, kind in KEYS.items():
        v = caption.get(key)
        if kind is str:
            v = _clean_text(v)
            if v:
                out[key] = v
        elif isinstance(kind, tuple):
            if isinstance(v, dict):
                sub = {k: _clean_text(v.get(k)) for k in kind}
                sub = {k: s for k, s in sub.items() if s}
                if sub:
                    out[key] = sub
        elif key == "objects" and isinstance(v, list):
            objs, people = [], 0
            for o in v:
                if not isinstance(o, dict):
                    continue
                is_person = any(k in o for k in ("pose", "expression", "clothing", "gender")) or bool(PEOPLE_OR_ANIMALS.search(str(o.get("description", ""))))
                if is_person and not portrait:
                    continue  # in scene mode the image shows the people, and describing small figures invites inventions
                if is_person:
                    people += 1
                    if max_people is not None and people > max_people:
                        continue
                obj = {k: _clean_text(o.get(k)) for k in OBJECT_KEYS}
                obj = {k: s for k, s in obj.items() if s}
                if obj.get("description"):
                    objs.append(obj)
            if objs:
                out["objects"] = objs
    out["style_medium"] = "photograph"
    out["artistic_style"] = "realistic"
    return out


def drop_mentions(caption, pattern):
    rx = re.compile(pattern, re.I)
    def fix(s):
        parts = re.split(r"(?<=[.!?;])\s+", s)
        return " ".join(p for p in parts if not rx.search(p)).strip()
    for key, v in list(caption.items()):
        if isinstance(v, str) and key not in ("style_medium", "artistic_style"):
            caption[key] = fix(v)
        elif isinstance(v, dict):
            caption[key] = {k: fix(s) for k, s in v.items() if fix(s)}
        elif isinstance(v, list):
            caption[key] = [o for o in v if not rx.search(o.get("description", ""))]
    return {k: v for k, v in caption.items() if v}


def build(caption, instruction):
    """The prompt string for TextEncodeFibo2: the caption's keys plus edit_instruction."""
    return json.dumps({**caption, "edit_instruction": instruction}, ensure_ascii=False)


def user_message(known):
    known = (known or "").strip()
    return f"Known facts from the user: {known}\n\n{REQUEST}" if known else REQUEST
