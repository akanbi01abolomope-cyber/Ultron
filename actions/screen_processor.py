"""
Screen & webcam capture for JARVIS vision.

Provides the two capture entry points main.py uses — `_capture_screen()` and
`_capture_camera()` — plus their helpers (compression, camera auto-detection,
config access). main.py grabs a frame here on demand, then injects it into the
main Gemini Live session; there is no separate vision session here.
"""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False

try:
    import mss
    import mss.tools
    _MSS = True
except ImportError:
    _MSS = False

try:
    import PIL.Image
    _PIL = True
except ImportError:
    _PIL = False


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


_BASE        = _base_dir()
_CONFIG_PATH = _BASE / "config" / "api_keys.json"


def _load_config() -> dict:
    try:
        return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_config_key(key: str, value) -> None:
    try:
        cfg = _load_config()
        cfg[key] = value
        _CONFIG_PATH.write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    except Exception as e:
        print(f"[Vision] ⚠️  Could not save config key '{key}': {e}")


def _get_os() -> str:
    return _load_config().get("os_system", "windows").lower()


_IMG_MAX_W = 1280
_IMG_MAX_H = 720
_JPEG_Q    = 82


def _compress(img_bytes: bytes, source_format: str = "PNG") -> tuple[bytes, str]:
    if not _PIL:
        return img_bytes, f"image/{source_format.lower()}"

    try:
        img = PIL.Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((_IMG_MAX_W, _IMG_MAX_H), PIL.Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_JPEG_Q, optimize=False)
        return buf.getvalue(), "image/jpeg"
    except Exception as e:
        print(f"[Vision] ⚠️  Image compress failed: {e}")
        return img_bytes, f"image/{source_format.lower()}"


def _capture_screen() -> tuple[bytes, str]:

    if not _MSS:
        raise RuntimeError("mss is not installed. Run: pip install mss")

    with mss.mss() as sct:
        monitors = sct.monitors          # [0] = all combined, [1..n] = real screens
        target   = monitors[1] if len(monitors) > 1 else monitors[0]
        shot     = sct.grab(target)
        png      = mss.tools.to_png(shot.rgb, shot.size)

    return _compress(png, "PNG")


def _cv2_backend() -> int:
    """Return the best OpenCV camera backend for the current OS."""
    if not _CV2:
        return 0
    os_name = _get_os()
    if os_name == "windows":
        return cv2.CAP_DSHOW
    if os_name == "mac":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def _probe_camera(index: int, backend: int, warmup: int = 5) -> bool:

    if not _CV2:
        return False
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return False
    for _ in range(warmup):
        cap.read()
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return False
    return bool(np.mean(frame) > 8)


def _detect_camera_index() -> int:

    backend = _cv2_backend()
    print("[Vision] 🔍 Auto-detecting camera...")
    for idx in range(6):
        if _probe_camera(idx, backend):
            print(f"[Vision] ✅ Camera found at index {idx}")
            _save_config_key("camera_index", idx)
            return idx
        print(f"[Vision] ⚠️  Camera index {idx}: no usable frame")

    print("[Vision] ⚠️  No camera found — defaulting to index 0")
    _save_config_key("camera_index", 0)
    return 0


def _get_camera_index() -> int:
    cfg = _load_config()
    if "camera_index" in cfg:
        return int(cfg["camera_index"])
    return _detect_camera_index()


def _capture_camera() -> tuple[bytes, str]:
    if not _CV2:
        raise RuntimeError("OpenCV (cv2) is not installed. Run: pip install opencv-python")

    index   = _get_camera_index()
    backend = _cv2_backend()
    cap     = cv2.VideoCapture(index, backend)

    if not cap.isOpened():
        raise RuntimeError(f"Camera index {index} could not be opened.")

    for _ in range(10):
        cap.read()

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError("Camera returned no frame.")

    if _PIL:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(rgb)
        img.thumbnail((_IMG_MAX_W, _IMG_MAX_H), PIL.Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_JPEG_Q)
        return buf.getvalue(), "image/jpeg"

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_Q])
    return buf.tobytes(), "image/jpeg"


def _nvidia_vision_analysis(img_bytes: bytes, mime: str, directive: str) -> str:
    """Analyse a captured screen with NVIDIA's hosted multimodal Nemotron endpoint."""
    cfg = _load_config()
    key = str(cfg.get("nvidia_api_key") or cfg.get("nvidia_key") or "").strip()
    if not key:
        raise RuntimeError("NVIDIA API key is not configured for screen vision.")
    base = str(cfg.get("nvidia_base_url") or "https://integrate.api.nvidia.com/v1").rstrip("/")
    model = str(cfg.get("vision_model") or "nvidia/nemotron-3.5-super-vl-120b-a12b").strip()
    encoded = base64.b64encode(img_bytes).decode("ascii")
    image_url = f"data:{mime};base64,{encoded}"
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": directive},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }],
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 4096,
    }
    try:
        import requests
        response = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("NVIDIA vision endpoint returned no choices.")
        message = choices[0].get("message") or {}
        answer = str(message.get("content") or "").strip()
        if not answer:
            raise RuntimeError("NVIDIA vision endpoint returned an empty answer.")
        return answer
    except Exception as exc:
        raise RuntimeError(f"NVIDIA screen vision failed: {exc}") from exc


# ── Proactive Screen Mind-Reader (Omni-Vision Companion) ─────────────────────

def screen_mind_read(
    prompt: str = "",
    region: str = "all",
    player=None,
    speak=None,
    **kwargs,
) -> str:
    """
    Proactive Screen Mind-Reader & Omni-Vision Companion for JARVIS.
    Captures the active display, applies multimodal AI vision to diagnose IDE/compiler
    errors, inspect documents, or extract situational context, returning an immediate
    JARVIS screen briefing with diagnosis, cause, and prescriptive solution.
    """
    if player and hasattr(player, "set_active_task"):
        try:
            player.set_active_task(
                "screen_processor",
                label="OMNI-VISION // READING SCREEN MIND",
                details=prompt[:45] or "Full Optical Reconnaissance"
            )
        except Exception:
            pass

    # Sound cue
    try:
        from actions.audio_matrix import play_sound_async
        play_sound_async("sonar")
    except Exception:
        pass

    # 1. Grab screen frame
    try:
        img_bytes, mime = _capture_screen()
    except Exception as e:
        return f"Optical screen capture fault: {e}"

    directive = prompt.strip() or (
        "Perform superhuman multimodal optical analysis of this screen. "
        "Identify active applications, code IDEs, terminal stack traces, compiler errors, or open documents. "
        "If there is any bug, compiler error, or traceback, diagnose it immediately with: "
        "1. Exact line/cause, 2. Root issue, 3. Exact prescriptive code fix. "
        "If it is a document, article, or dashboard, deliver a high-value executive intelligence briefing. "
        "Use calm, precise British English. Distinguish clearly between visible facts and uncertain interpretations."
    )

    # 2. Multimodal AI Vision. Nemotron Ultra is text-only, so use the
    # dedicated Nemotron 3.5 Super VL endpoint for images when NVIDIA is active.
    analysis = ""
    vision_errors = []
    cfg = _load_config()
    provider = str(cfg.get("ai_provider") or "").lower()
    if provider == "nvidia_nim":
        try:
            analysis = _nvidia_vision_analysis(img_bytes, mime, directive)
        except Exception as e:
            vision_errors.append(str(e))

    # Gemini remains an optional vision fallback for users who configured it.
    if not analysis:
        try:
            from core import gemini
            from google.genai import types as gtypes
            part = gtypes.Part.from_bytes(data=img_bytes, mime_type=mime)
            analysis = gemini.text(
                [
                    "You are JARVIS, a composed desktop assistant. Analyse the active workstation screen accurately.",
                    directive,
                    part,
                ],
                tier=gemini.SMART,
            )
        except Exception as e:
            vision_errors.append(str(e))

    # Final local fallback: OCR triage is useful for text and common error screens.
    if not analysis:
        try:
            from actions.optical_hud import triage_screen_error
            analysis = triage_screen_error()
            if vision_errors:
                analysis = "Cloud vision was unavailable; local OCR fallback was used. " + analysis
        except Exception as e:
            detail = "; ".join(vision_errors + [str(e)])
            analysis = f"Screen analysis failed: {detail}"

    # 3. Present on UI HUD content panel
    if player and hasattr(player, "show_content"):
        try:
            player.show_content("OMNI-VISION SCREEN BRIEFING", analysis)
        except Exception:
            pass

    # 4. Spoken delivery if requested
    if speak and callable(speak):
        try:
            spoken_summary = analysis[:260].replace("*", "").replace("#", "")
            speak(spoken_summary)
        except Exception:
            pass

    return analysis


# ── Tool declaration (auto-discovered by core/action_loader.py) ──────────────
TOOL = {
    "name": "screen_mind_read",
    "description": (
        "Proactive Screen Mind-Reader & Omni-Vision Companion. Instantly captures the screen and performs multimodal vision intelligence "
        "to diagnose coding errors, compiler bugs, open IDE documents, terminal states, or complex web articles, returning an authoritative "
        "tactical briefing and prescriptive solution. Use when user asks 'read my screen', 'what error is on my screen', 'diagnose this bug', "
        "'brief me on this document', or invokes screen mind reader."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "prompt": {
                "type": "STRING",
                "description": "Specific tactical inquiry, error inspection directive, or briefing request."
            },
            "region": {
                "type": "STRING",
                "description": "'all' (full screen), 'active' (active window), or 'crop'."
            }
        },
        "required": []
    },
    "handler": screen_mind_read,
}
