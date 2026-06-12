"""Classify a video prompt into one of the 7 geometric regimes.

Used by the regime-aware reward router to dispatch the correct geometric
scoring function per prompt.

Regimes and their identifying patterns:
    CAMERA_AROUND   - "The camera moves around ..."
    SCENE_PAN       - "... camera pans ..."
    FORWARD_MOTION  - "The camera moves forward ..."
    OBJECT_TURN     - "... turns/rotates ..." (object rotation, not human)
    STATIC_SCENE    - DL3DV scene descriptions (no camera/action keywords)
    ARTICULATED     - Human action descriptions (runs, throws, walks, ...)
    MULTI_OBJECT    - Static object layout (sits, parks, lies, ...)
"""

import re
from typing import Optional

# ---------------------------------------------------------------------------
# Regime constants
# ---------------------------------------------------------------------------

CAMERA_AROUND = "CAMERA_AROUND"
SCENE_PAN = "SCENE_PAN"
FORWARD_MOTION = "FORWARD_MOTION"
OBJECT_TURN = "OBJECT_TURN"
STATIC_SCENE = "STATIC_SCENE"
ARTICULATED = "ARTICULATED"
MULTI_OBJECT = "MULTI_OBJECT"
UNKNOWN = "UNKNOWN"

# Regimes where Pi3X reprojection error is valid
PI3X_REGIMES = frozenset({CAMERA_AROUND, SCENE_PAN, FORWARD_MOTION, STATIC_SCENE})

# ---------------------------------------------------------------------------
# Detection patterns
# ---------------------------------------------------------------------------

_CAMERA_AROUND_RE = re.compile(r"camera moves around", re.IGNORECASE)
_FORWARD_MOTION_RE = re.compile(r"camera moves forward", re.IGNORECASE)
_SCENE_PAN_RE = re.compile(r"camera pans", re.IGNORECASE)
_OBJECT_TURN_RE = re.compile(
    r"\b(turns?|rotates?)\b", re.IGNORECASE
)
_OBJECT_TURN_HOLDER_RE = re.compile(
    r"\b(a person|a hand|someone|holds? and turns?)\b", re.IGNORECASE
)

# Human subject patterns (person doing something)
_HUMAN_SUBJECT_RE = re.compile(
    r"\b(a |the |two |three )?(man|woman|boy|girl|person|people|player|"
    r"wrestler|boxer|coach|athlete|dancer|swimmer|biker|rider|chef|"
    r"football player|baseball player|soccer player|basketball player|"
    r"pitcher|quarterback|goalie)\b",
    re.IGNORECASE,
)

# Action verbs typical of ARTICULATED (human motion)
_ACTION_VERBS_RE = re.compile(
    r"\b(runs?|throws?|swings?|walks?|catches?|jumps?|kicks?|punches?|"
    r"sprints?|dances?|lifts?|flexes?|exercises?|dribbles?|pitches?|"
    r"moves?|waves?|rides?|climbs?|speaks?|talks?|gestures?|smiles?|"
    r"looks?|laughs?|shouts?|yells?|celebrates?|poses?|points?|"
    r"turns? (his|her|their|around)|raises?|bends?|leans?|spins?|"
    r"push-?ups?|boxing|wrestl|swim|pedal|jog)\b",
    re.IGNORECASE,
)

# Static-object verbs typical of MULTI_OBJECT (no human subject)
_STATIC_VERBS_RE = re.compile(
    r"\b(sits?|parks?|lies?|rests?|stands? (in|on|near|by|before|behind))\b",
    re.IGNORECASE,
)


def classify_regime(prompt: str) -> str:
    """Classify a prompt string into a geometric regime.

    Args:
        prompt: The video prompt text.

    Returns:
        One of: CAMERA_AROUND, SCENE_PAN, FORWARD_MOTION, OBJECT_TURN,
        STATIC_SCENE, ARTICULATED, MULTI_OBJECT, or UNKNOWN.
    """
    # --- Camera-motion regimes (most distinctive, check first) ---
    if _CAMERA_AROUND_RE.search(prompt):
        return CAMERA_AROUND
    if _FORWARD_MOTION_RE.search(prompt):
        return FORWARD_MOTION
    if _SCENE_PAN_RE.search(prompt):
        return SCENE_PAN

    # --- Object turn (explicit rotation language + "person/hand holds") ---
    if _OBJECT_TURN_RE.search(prompt) and _OBJECT_TURN_HOLDER_RE.search(prompt):
        return OBJECT_TURN

    # --- Decide between ARTICULATED / MULTI_OBJECT / STATIC_SCENE ---
    has_action = _ACTION_VERBS_RE.search(prompt)
    has_static = _STATIC_VERBS_RE.search(prompt)
    has_human = _HUMAN_SUBJECT_RE.search(prompt)

    # Human subject + any verb → ARTICULATED
    if has_human and (has_action or has_static):
        return ARTICULATED

    # No human subject: action verbs alone → ARTICULATED (e.g., cartoon fox)
    if has_action and not has_static:
        return ARTICULATED

    # Static-object verbs, no human, no action → MULTI_OBJECT
    if has_static and not has_action:
        return MULTI_OBJECT

    # No strong signal → likely a DL3DV scene description (STATIC_SCENE)
    # DL3DV prompts are typically longer descriptive sentences about places
    if len(prompt) > 50 and "camera" not in prompt.lower():
        return STATIC_SCENE

    # Fallback
    return UNKNOWN


def get_reward_group(regime: str) -> str:
    """Map a regime to its reward scoring group.

    Returns:
        "pi3x"  - Use Pi3X multi-view consistency
        "flow"  - Use optical flow consistency
        "pose"  - Use pose smoothness
        "depth" - Use depth layout
        "pi3x"  - Fallback for UNKNOWN
    """
    if regime in PI3X_REGIMES:
        return "pi3x"
    if regime == OBJECT_TURN:
        return "flow"
    if regime == ARTICULATED:
        return "pose"
    if regime == MULTI_OBJECT:
        return "depth"
    # UNKNOWN defaults to pi3x (it's the most general scorer)
    return "pi3x"
