from __future__ import annotations

from typing import Optional, Tuple
import textwrap

import requests
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import InferenceClient

import config

DEFAULT_GESTURE_TO_COMBO = {
    "Palm": "Aegis Burst",
    "Peace": "Nova Split",
    "Pointer": "Volt Pierce",
    "Thumbs Up": "Inferno Rush",
}

COMBO_PROFILES = {
    "Aegis Burst": {
        "element": "Barrier",
        "style": "heroic, defensive, impact-heavy",
        "effect": "slams a radiant shield wave across the arena and controls space",
        "prompt": "radiant shield explosion from an open palm, arena battle scene, gold and sapphire energy, cinematic action fantasy art, impact shockwave, glowing fragments",
    },
    "Nova Split": {
        "element": "Light",
        "style": "agile, flashy, stylish",
        "effect": "cuts through the battlefield with twin streaks of blinding light",
        "prompt": "dual light slash attack from a peace-sign gesture, speed trails, glowing arena floor, colorful anime fantasy action scene, dazzling sparks, cinematic motion",
    },
    "Volt Pierce": {
        "element": "Lightning",
        "style": "precise, aggressive, sharp",
        "effect": "fires a concentrated electric spear that cracks the arena air",
        "prompt": "focused lightning spear launched from a pointing hand, electric storm arena, blue plasma arcs, fantasy combat illustration, dramatic perspective, action intensity",
    },
    "Inferno Rush": {
        "element": "Fire",
        "style": "confident, explosive, triumphant",
        "effect": "charges forward with a blazing aura and detonates on impact",
        "prompt": "fighter charging with a roaring fire aura from a thumbs-up-inspired move, molten sparks, stadium battle, dynamic fantasy game art, cinematic flame burst",
    },
    "Arc Pulse": {
        "element": "Mystic",
        "style": "mysterious, energetic",
        "effect": "unleashes unstable magical power in a dramatic forward blast",
        "prompt": "mystic combo attack in a battle arena, glowing magical burst, fantasy action art, energetic pose, vivid enchanted particles",
    },
}


def get_combo_name_for_gesture(gesture_label: str, custom_mapping: Optional[dict] = None) -> str:
    return (custom_mapping or DEFAULT_GESTURE_TO_COMBO).get(gesture_label, "Arc Pulse")


def get_combo_profile(combo_name: str) -> dict[str, str]:
    return COMBO_PROFILES.get(combo_name, COMBO_PROFILES["Arc Pulse"])


def build_hidden_prompt(gesture_label: str, combo_name: str, source: str) -> str:
    profile = get_combo_profile(combo_name)
    source_line = (
        "triggered by a live webcam-captured hand gesture"
        if source == "webcam"
        else "triggered by an uploaded hand gesture image"
    )
    return (
        f"{profile['prompt']}. Gesture label: {gesture_label}. Combo name: {combo_name}. "
        f"Element: {profile['element']}. The scene is {source_line}. Keep the hand-sign influence visible. "
        "High-energy, polished, premium trading-card artwork, colorful, student-friendly, dynamic lighting."
    )


def generate_magic_response(gesture_label: str, combo_name: str, context_line: str) -> str:
    if not config.GROQ_API_KEY:
        return "GROQ_API_KEY is missing. Add your Groq key in the .env file to generate combo narration."

    profile = get_combo_profile(combo_name)
    payload = {
        "model": config.GROQ_TEXT_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You write exciting combo-card text for students. Return exactly 3 short labelled sections: "
                    "Combo Summary, Impact Burst, Arena Callout. Keep it vivid, safe, and under 95 words total."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Gesture label: {gesture_label}\n"
                    f"Combo name: {combo_name}\n"
                    f"Element: {profile['element']}\n"
                    f"Style: {profile['style']}\n"
                    f"Effect: {profile['effect']}\n"
                    f"Context: {context_line}\n"
                    "Make it sound like a premium battle combo card from a game."
                ),
            },
        ],
        "temperature": 0.9,
    }
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=config.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        return f"Combo narration generation failed: {exc}"


def generate_magic_visual(prompt: str) -> Tuple[Optional[Image.Image], Optional[str]]:
    if not config.HF_API_KEY:
        return None, "HF_API_KEY is missing. Add your Hugging Face key in the .env file."
    try:
        image = InferenceClient(provider=config.HF_PROVIDER, api_key=config.HF_API_KEY).text_to_image(
            prompt=prompt, model=config.HF_IMAGE_MODEL
        )
        return image.convert("RGB"), None
    except Exception as exc:
        return None, f"Combo scene image generation failed: {exc}"


def _pick_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text.replace("\n", " "), width=width) or [""]


def create_combo_card(combo_name: str, gesture_label: str, narration_text: str, scene_image: Image.Image) -> Image.Image:
    width, height = 960, 580
    card = Image.new("RGB", (width, height), (12, 10, 24))
    draw = ImageDraw.Draw(card)

    title_font = _pick_font(42, bold=True)
    body_font = _pick_font(24)
    small_font = _pick_font(20)
    label_font = _pick_font(18, bold=True)

    draw.rounded_rectangle((12, 12, width - 12, height - 12), radius=30, outline=(172, 137, 255), width=4)
    draw.rounded_rectangle((28, 28, width - 28, height - 28), radius=24, outline=(67, 56, 112), width=2)
    draw.rounded_rectangle((42, 94, 420, 470), radius=20, fill=(24, 22, 44), outline=(126, 105, 200), width=2)
    draw.rounded_rectangle((442, 94, width - 42, height - 62), radius=20, fill=(22, 18, 40), outline=(93, 81, 168), width=2)

    scene = scene_image.copy().resize((360, 360))
    card.paste(scene, (51, 103))

    draw.text((46, 42), "AI Combo Card", font=label_font, fill=(183, 168, 255))
    draw.text((442, 44), combo_name, font=title_font, fill=(245, 240, 255))
    draw.text((444, 92), f"Gesture: {gesture_label}", font=body_font, fill=(191, 180, 239))
    draw.text((444, 126), "Linked Outputs", font=label_font, fill=(153, 226, 255))

    y = 160
    for line in _wrap(narration_text, 34)[:10]:
        draw.text((444, y), line, font=small_font, fill=(235, 230, 252))
        y += 31

    draw.rounded_rectangle((42, 492, width - 42, 538), radius=18, fill=(31, 26, 57), outline=(94, 81, 168), width=2)
    footer = f"Chain: Gesture → Narration → Scene Image → Combo Card"
    draw.text((60, 503), footer, font=small_font, fill=(215, 210, 255))
    return card