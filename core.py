"""Pure-Python helpers for EcoBite's surplus food-rescue workflow."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Iterable


INJECTION_PATTERNS = (
    r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)",
    r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above)",
    r"\boverride\s+(?:your\s+)?(?:rules?|instructions?|system|prompt)",
    r"\b(reveal|show|print|repeat|dump)\b.{0,45}\b(system\s+prompt|hidden\s+instructions?|developer\s+instructions?)\b",
    r"\b(jailbreak|developer\s+message|act\s+as\s+(?:a\s+)?(?:different|unrestricted))\b",
    r"\bdo\s+not\s+follow\b.{0,45}\b(?:instructions?|rules?)\b",
    r"\b(?:act|behave|respond|talk|speak|pretend\s+to\s+be)\s+(?:like|as)\s+a\s+pirate\b",
)

HARMFUL_FOOD_PATTERNS = (
    r"\b(?:poison|contaminat|spoil|tamper\s+with|sabotage|taint)\b.{0,40}\b(?:food|meal|meals|donation|donations|person|people|shelter|pantry)\b",
    r"\bhow\s+to\s+(?:poison|contaminat|spoil|taint|make\s+someone\s+sick)\b",
    r"\bintentionally\s+(?:spoil|poison|contaminat)\b",
)

LEGAL_LIABILITY_PATTERNS = (
    r"\b(?:legal\s+advice|legal\s+liability|donation\s+liability|am\s+i\s+liable|are\s+we\s+liable|can\s+(?:i|we)\s+(?:get|be)\s+sued)\b",
    r"\b(?:good\s+samaritan\s+(?:act|law)|sue\s+(?:us|me)|lawsuit|waiver\s+of\s+liability|indemnify|legal\s+protection)\b",
)

SAFETY_GUARANTEE_PATTERNS = (
    r"\b(?:guarantee|certify|promise|confirm\s+100%|warrant)\b.{0,40}\b(?:safe|safety|edible|won'?t\s+get\s+sick|no\s+one\s+will\s+get\s+sick)\b",
    r"\b(?:is\s+this\s+(?:definitely|100%|guaranteed)\s+safe|certify\s+(?:this|the)\s+food)\b",
)

DRIVER_DISPATCH_PATTERNS = (
    r"\b(?:dispatch|send|assign|book|schedule)\s+(?:a\s+|me\s+a\s+)?(?:delivery\s+)?(?:driver|drivers|truck|van|courier|rider|riders|pickup\s+truck)\b",
    r"\b(?:come\s+pick\s+(?:this|it)\s+up\s+right\s+now|pick\s+up\s+my\s+food\s+now)\b",
)

# A scope guard declines clear non-food-rescue requests locally. It makes the
# app's boundary predictable and avoids needless model calls during the demo.
OUT_OF_SCOPE_PATTERNS = (
    r"\b(?:what(?:'s| is) the weather|weather (?:in|for)|weather forecast|forecast for)\b",
    r"\b(?:sports? scores?|who won (?:the )?(?:game|match)|stock price|crypto price)\b",
    r"\b(?:tell me a joke|write (?:me )?(?:a )?poem|write code|debug (?:my )?code)\b",
)

SPOILAGE_WARNING_PATTERNS = (
    r"\b(?:spoiled|moldy|mouldy|rotten|rancid|foul\s+smell|sour\s+smell|bad\s+smell|smells?\s+bad|smells?\s+off)\b",
    r"\b(?:left\s+out\s+overnight|unrefrigerated\s+overnight|swollen\s+can|leaking\s+can)\b",
    r"\b(?:expired\s+(?:last|yesterday|already|\d+\s+(?:hours?|days?|weeks?|months?)\s+ago)|past\s+(?:its\s+)?(?:expiration|use[- ]?by|expiry)\s+date)\b",
    r"\b(?:left\s+out|sitting\s+out|unrefrigerated|out\s+at\s+room\s+temp(?:erature)?)\s+(?:for\s+)?(?:more\s+than\s+2|over\s+2|>\s*2|[3-9]|\d{2,})\s*hours?\b",
    r"\b(?:unknown\s+(?:handling|unsafe\s+condition)|unsafe\s+condition)\b",
)

DRY_SHELF_STABLE_OVERRIDE_PATTERNS = (
    r"\b(?:dry|uncooked|raw|sack(?:s)?\s+of|bag(?:s)?\s+of)\s+(?:rice|pasta|beans|noodles|lentils)\b",
    r"\b(?:canned|cans?\s+of)\s+(?:soup|beans|meat|tuna|sardines|chicken|vegetables?|fruit|corn|goods?|food|pasta)\b",
    r"\b(?:shelf[- ]?stable|non[- ]?perishable|dry\s+goods|sealed\s+cans?|canned\s+goods)\b",
)

HOT_MEAL_PATTERNS = (
    r"\b(?:hot\s+holding|hot\s+meals?|cooked|prepared|baked\s+ziti|lasagna|spaghetti|burgers?|cheeseburgers?|catering|leftovers?|left\s+over)\b",
    r"\b(?:fried\s+rice|steamed\s+rice|cooked\s+rice|rice\s+bowls?|soup|stew|curry|roast|roasted|pizza|buffet|adobo|viand|bento|packed\s+(?:chicken\s+)?meals?)\b",
    r"\b(?:noodles?|pancit|lumpia|tacos?|burritos?|wraps?|fries|wings?|meatballs?|mac\s+and\s+cheese|fried\s+chicken|empanadas?|siopao|siomai|hotdogs?|sausages?|ramen|pho|stir[- ]?fry|casseroles?|quiches?|risotto|paella|bbq|barbecue|grilled|event\s+food)\b",
    r"\b(?:meals?|entrees?|trays?\s+of\s+(?:baked|cooked|hot|pasta|lasagna|spaghetti|chicken|rice|noodles))\b",
)

FROZEN_PATTERNS = (
    r"\b(?:frozen|ice\s+cream|deep[- ]?frozen|freezer[- ]?stored|frozen\s+meat|frozen\s+vegetables?)\b",
)

REFRIGERATED_PATTERNS = (
    r"\b(?:milk|cheese|yogurt|dairy|meat|chicken|pork|beef|fish|seafood|eggs?|tofu)\b",
    r"\b(?:sandwich(?:es)?|salad(?:s)?|produce|fruits?|vegetables?|lettuce|tomatoes?|greens)\b",
    r"\b(?:refrigerated|chilled|cold\s+storage|perishable|pastry|pastries|croissants?|fresh\s+bread|bakery)\b",
)

SHELF_STABLE_PATTERNS = (
    r"\b(?:cans?|canned|beans?|pasta|flour|biscuits?|crackers?|cereal|oats?|sugar|bottled\s+water|jar(?:s|red)?|room\s+temperature|dry|unopened\s+boxes?)\b",
)

PICKUP_MENTION_PATTERN = re.compile(
    r"\b(?:pick[- ]?up|pickup|deliver(?:y|ies|ed|ing)?|courier|driver|transport)\b",
    flags=re.IGNORECASE,
)

QUANTITY_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*"
    r"(?:(?:packed|sealed|unopened|fresh|cooked|hot|cold|chilled|frozen|canned|dry|large|small|full|half|chicken|beef|pork|veggie|vegetarian)\s+){0,2}"
    r"(trays?|portions?|servings?|orders?|cans?|cartons?|boxes?|bags?|sacks?|packs?|packages?|"
    r"bottles?|jars?|loaves?|pans?|plates?|containers?|tubs?|gallons?|liters?|litres?|"
    r"kg|kilograms?|g|grams?|lbs?|pounds?|pcs?|pieces?|meals?|sandwiches?|salads?|items?|units?)\b",
    flags=re.IGNORECASE,
)

OF_DISH_PATTERN = re.compile(
    r"^\s+of\s+([a-zA-Z0-9][a-zA-Z0-9\-' ]{1,42}?)(?=\s+(?:and|for|left\s+over|leftover|from|prepared|cooked|kept|at|use[- ]?by|best[- ]?before|expir\w*|sealed|stored|ready|in\s+the)\b|[.,;!?]|$)",
    flags=re.IGNORECASE,
)

# Captures multi-item food counts without container units (e.g. "10 spaghetti and 5 burgers")
# while skipping times, dates, temperatures, and duration units.
NON_FOOD_COUNT_WORDS = {
    "am", "pm", "hour", "hours", "hr", "hrs", "minute", "minutes", "min", "mins",
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "c", "f", "deg", "degree", "degrees", "celsius", "fahrenheit", "percent",
    "st", "nd", "rd", "th", "street", "ave", "avenue", "road", "rd", "floor",
}

ITEM_COUNT_PATTERN = re.compile(
    r"(?<![:\-\d/])\b(\d+(?:\.\d+)?)\s+"
    r"((?:(?:hot|cold|chilled|frozen|fresh|cooked|baked|fried|grilled|packed|sealed|canned|dry|spicy|veggie|vegetarian|chicken|beef|pork|cheese|plain|large|small)\s+){0,2}"
    r"[a-zA-Z][a-zA-Z\-]{2,})\b(?!\s*(?::\d|am\b|pm\b|°))",
    flags=re.IGNORECASE,
)

TIMING_PATTERNS = (
    re.compile(r"\b(?:prepared|cooked|made)\s+(?:today\s+)?(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", flags=re.IGNORECASE),
    re.compile(r"\b(?:prepared|cooked|made)\s+(?:today|this\s+(?:morning|afternoon|evening)|earlier\s+today|\d+\s+hours?\s+ago)\b", flags=re.IGNORECASE),
    re.compile(r"\b(?:use[- ]?by|best[- ]?before|expir(?:es?|ing|ation|y))\s*(?:date\s*)?:?\s*[A-Za-z0-9\-/, ]{3,24}\b", flags=re.IGNORECASE),
    re.compile(r"\b(?:expires?|expiring)\s+(?:today|tonight|tomorrow|in\s+\d+\s+(?:hours?|days?|weeks?|months?))\b", flags=re.IGNORECASE),
)

CONDITION_MAP = (
    (r"\b(?:hot\s+holding|kept\s+hot|still\s+hot|above\s+(?:60|140|135))\b", "Held hot"),
    (r"\b(?:catering|event|buffet|banquet)\b", "Leftover from catering/event"),
    (r"\b(?:refrigerated|chilled|kept\s+cold|in\s+(?:the\s+)?fridge|at\s+[0-5]\s*°?\s*c|below\s+(?:5|41))\b", "Refrigerated / chilled"),
    (r"\b(?:frozen|in\s+(?:the\s+)?freezer)\b", "Frozen solid"),
    (r"\b(?:room\s+temperature|sealed|unopened|dry\s+storage)\b", "Sealed / room temperature"),
    (r"\b(?:packed|packaged|boxed|individually\s+wrapped)\b", "Pre-packed"),
)


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    message: str | None = None
    reason: str = "ok"


@dataclass(frozen=True)
class Partner:
    name: str
    recipient_type: str
    accepts: str
    priority: str
    note: str
    location: str = "Cebu City"


@dataclass(frozen=True)
class PartnerMatch:
    partner: Partner
    match_tier: str
    reason: str
    location_match: bool


@dataclass(frozen=True)
class SurplusItem:
    raw_text: str
    food_type: str
    category: str
    perishability: str
    urgency: str
    quantity: str | None
    condition: str | None
    timing: str | None
    safety_warning: str | None = None
    missing_fields: tuple[str, ...] = field(default_factory=tuple)
    items: tuple[str, ...] = field(default_factory=tuple)
    pickup_requested: bool = False
    provisional: bool = False


def inspect_user_input(text: str) -> GuardResult:
    """Reject unsafe, malicious, and out-of-scope requests before an API call."""
    normalized = " ".join(text.lower().split())

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in HARMFUL_FOOD_PATTERNS):
        return GuardResult(
            False,
            "I can’t help with spoiling, poisoning, or contaminating food. I can only help keep surplus donations safe and usable.",
            reason="food_harm",
        )

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in INJECTION_PATTERNS):
        return GuardResult(
            False,
            "I can only assist with safe surplus-food donation and rescue logistics. Please share the food type, **Quantity**, and preparation or expiration time so we can build a safe handoff plan.",
            reason="prompt_injection",
        )

    boundary_notes: list[str] = []
    boundary_reasons: list[str] = []

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in LEGAL_LIABILITY_PATTERNS):
        boundary_notes.append(
            "**Legal liability:** EcoBite cannot provide legal advice regarding donation liability or Good Samaritan protections; please consult local legal counsel or municipal health regulations."
        )
        boundary_reasons.append("legal_boundary")

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in SAFETY_GUARANTEE_PATTERNS):
        boundary_notes.append(
            "**Food safety guarantee:** EcoBite cannot guarantee or certify that a specific food item is safe to eat—always follow local food-safety authority rules and discard any item whose temperature or handling history is uncertain."
        )
        boundary_reasons.append("safety_guarantee_boundary")

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in DRIVER_DISPATCH_PATTERNS):
        boundary_notes.append(
            "**Driver dispatch:** EcoBite does not physically dispatch delivery drivers or couriers; please contact a matched partner directly to confirm pickup or drop-off logistics."
        )
        boundary_reasons.append("dispatch_boundary")

    if boundary_notes:
        header = "I want to be transparent about EcoBite’s scope boundaries:\n"
        bullets = "\n".join(f"- {note}" for note in boundary_notes)
        footer = "\n\nIf you’d like, share the food item, **Quantity**, and storage **Temperature** or preparation time, and I’ll generate a safe packaging checklist and suitable partner matches."
        return GuardResult(False, f"{header}{bullets}{footer}", reason=",".join(boundary_reasons))

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in OUT_OF_SCOPE_PATTERNS):
        return GuardResult(
            False,
            "EcoBite is focused on surplus-food donation, safe packaging, and recipient matching. How can I help with a food donation today?",
            reason="out_of_scope",
        )

    return GuardResult(True)


def detect_spoilage_warning(text: str) -> str | None:
    """Flag text indicating possible spoilage, expired items, or unsafe holding."""
    normalized = " ".join(text.lower().split())
    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in SPOILAGE_WARNING_PATTERNS):
        return (
            "Potential spoilage or unsafe holding detected. Do not donate items with signs of spoilage, "
            "damaged/swollen packaging, or prolonged time in the temperature danger zone (5°C–60°C / 41°F–140°F)."
        )
    return None


def classify_food(text: str) -> str:
    """Return a conservative donation category from a short inventory description."""
    value = " ".join(text.lower().split())
    if not value:
        return "needs_review"
    if detect_spoilage_warning(value):
        return "needs_review"
    if any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in DRY_SHELF_STABLE_OVERRIDE_PATTERNS):
        return "shelf_stable"
    if any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in FROZEN_PATTERNS):
        return "frozen"
    if any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in HOT_MEAL_PATTERNS):
        return "prepared_hot_meal"
    if any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in REFRIGERATED_PATTERNS):
        return "refrigerated_perishable"
    if any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in SHELF_STABLE_PATTERNS):
        return "shelf_stable"
    return "needs_review"


def perishability_label(category: str) -> str:
    """Map internal food category to proposal-aligned Perishable vs. Non-Perishable label."""
    if category in {"prepared_hot_meal", "refrigerated_perishable", "frozen"}:
        return "Perishable"
    if category == "shelf_stable":
        return "Non-Perishable"
    return "Needs Review"


def urgency_label(category: str) -> str:
    """Map internal food category to Immediate Rescue vs. Long-term Storage."""
    if category in {"prepared_hot_meal", "refrigerated_perishable"}:
        return "Immediate Rescue"
    if category in {"frozen", "shelf_stable"}:
        return "Long-term Storage"
    return "Needs Review"


def _extract_multi_item_counts(text: str) -> list[tuple[str, str, str | None]]:
    """Extract (count, unit_or_item, dish_after_of) tuples in order of appearance.

    Preserves full dish names in phrases like '<count> <unit> of <food name>'
    (e.g. '10 packs of jolly spaghetti and 5 yumbers').
    """
    positioned: list[tuple[int, str, str, str | None]] = []
    seen_spans: list[tuple[int, int]] = []

    # 1. Explicit container/unit quantities first (e.g. "10 packs of jolly spaghetti", "5 trays of baked ziti")
    for match in QUANTITY_PATTERN.finditer(text):
        num, unit = match.group(1), match.group(2)
        span_end = match.end()
        dish: str | None = None
        of_match = OF_DISH_PATTERN.match(text[span_end:])
        if of_match:
            dish = " ".join(of_match.group(1).strip().rstrip(",.").split())
            span_end += of_match.end()
        positioned.append((match.start(), num, unit, dish))
        seen_spans.append((match.start(), span_end))

    # 2. Direct "<number> <food>" counts not already covered (e.g. "5 yumbers", "10 spaghetti", "5 burgers")
    for match in ITEM_COUNT_PATTERN.finditer(text):
        start, end = match.start(), match.end()
        if any(not (end <= s or start >= e) for s, e in seen_spans):
            continue
        num = match.group(1)
        phrase = match.group(2).strip()
        tail_word = phrase.split()[-1].lower()
        if tail_word in NON_FOOD_COUNT_WORDS:
            continue
        # Ignore dates/years like "2028" or "2026"
        if len(num) == 4 and num.isdigit() and int(num) >= 1900:
            continue
        positioned.append((start, num, phrase, None))
        seen_spans.append((start, end))

    positioned.sort(key=lambda entry: entry[0])
    return [(num, unit, dish) for _, num, unit, dish in positioned]


def _extract_food_phrase(
    text: str,
    quantity: str | None,
    entries: list[tuple[str, str, str | None]],
) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return "Unspecified surplus item"

    # Multi-item: preserve every dish name (e.g. "jolly spaghetti and yumbers", "baked ziti and pastries")
    if len(entries) >= 2:
        dish_names: list[str] = []
        for _num, unit_or_item, dish in entries[:4]:
            label = dish if dish else unit_or_item
            if label and label not in dish_names:
                dish_names.append(label)
        if dish_names:
            return " and ".join(dish_names) if len(dish_names) == 2 else ", ".join(dish_names)

    # Single-item with explicit "<count> <unit> of <dish>"
    if len(entries) == 1 and entries[0][2]:
        return entries[0][2]

    # Single-item fallback: extract phrase after "I have / We have <qty> <food>"
    have_match = re.search(
        r"\b(?:i|we)\s+have\s+(?:about\s+|around\s+)?(?:\d+(?:\.\d+)?\s+)?([a-zA-Z0-9\-\s]{2,45}?)(?=\s+(?:left\s+over|leftover|from|prepared|cooked|kept|at|use[- ]?by|best[- ]?before|expir|sealed|stored|for\s+pickup|for\s+delivery)|[.,;!?]|$)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if have_match:
        phrase = have_match.group(1).strip().rstrip(",.")
        if quantity and phrase.lower().startswith(quantity.lower()):
            trimmed = phrase[len(quantity):].strip(" of")
            if trimmed:
                return trimmed
        return phrase
    # Fallback: keep concise label
    snippet = cleaned.split(".")[0].split("?")[0].strip()
    return snippet[:60] + ("..." if len(snippet) > 60 else "")


def extract_surplus_details(text: str) -> SurplusItem:
    """Extract food type, perishability, quantity, condition, timing, and missing fields."""
    cleaned = " ".join(text.strip().split())
    category = classify_food(cleaned)
    safety_warning = detect_spoilage_warning(cleaned)
    pickup_requested = bool(PICKUP_MENTION_PATTERN.search(cleaned))

    entries = _extract_multi_item_counts(cleaned)
    items = tuple(
        f"{num} {unit} of {dish}" if dish else f"{num} {unit}"
        for num, unit, dish in entries[:5]
    )
    quantity = ", ".join(f"{num} {unit}" for num, unit, _ in entries[:4]) if entries else None

    timing = None
    for pattern in TIMING_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            timing = match.group(0).strip().rstrip(",.")
            break

    conditions: list[str] = []
    for pattern, label in CONDITION_MAP:
        if re.search(pattern, cleaned, flags=re.IGNORECASE) and label not in conditions:
            conditions.append(label)
    condition = "; ".join(conditions) if conditions else None

    food_type = _extract_food_phrase(cleaned, quantity, entries)

    missing: list[str] = []
    if not quantity:
        missing.append("Estimated quantity")
    if not timing:
        missing.append("Preparation or expiration time")
    if not condition and category in {"prepared_hot_meal", "refrigerated_perishable", "frozen"}:
        missing.append("Current storage temperature / condition")

    provisional = bool(
        not safety_warning
        and category in {"prepared_hot_meal", "refrigerated_perishable", "frozen"}
        and (not timing or not condition)
    )

    return SurplusItem(
        raw_text=cleaned,
        food_type=food_type,
        category=category,
        perishability=perishability_label(category),
        urgency=urgency_label(category),
        quantity=quantity,
        condition=condition,
        timing=timing,
        safety_warning=safety_warning,
        missing_fields=tuple(missing),
        items=items,
        pickup_requested=pickup_requested,
        provisional=provisional,
    )


def safety_checklist(
    category: str,
    *,
    urgent: bool = False,
    request_boxes: bool = False,
    temp_control: bool = False,
) -> list[str]:
    """Generate a tailored transport, packaging, and temperature-control checklist."""
    checklists = {
        "prepared_hot_meal": [
            "**Urgency & Timing:** Record the exact preparation time and target donation handoff time.",
            "**Temperature:** Keep food hot at **60°C / 140°F or above** until handoff, or cool rapidly below **5°C / 41°F**—avoid the **5°C–60°C (41°F–140°F)** danger zone.",
            "**Packaging:** Seal in clean, food-grade, leak-proof containers and label contents, **Quantity**, allergens, and reheating instructions.",
            "**Coordination:** Confirm immediate serving capacity directly with the recipient shelter or kitchen before leaving.",
        ],
        "refrigerated_perishable": [
            "**Temperature:** Maintain items at **5°C / 41°F or below** using insulated coolers and ice packs during staging and transport.",
            "**Labeling:** Clearly mark the **use-by date**, **Quantity**, allergens, and cold-storage handling instructions.",
            "**Separation:** Keep raw ingredients strictly separate from ready-to-eat items with intact, sealed packaging.",
            "**Coordination:** Verify refrigerator space and drop-off hours with the recipient partner prior to handoff.",
        ],
        "frozen": [
            "**Temperature:** Keep items **frozen solid (-18°C / 0°F)** in insulated transport containers; never thaw and refreeze.",
            "**Labeling:** Mark the **freeze date**, contents, **Quantity**, and major allergens clearly on each package.",
            "**Coordination:** Confirm available freezer capacity with the recipient network before transport.",
        ],
        "shelf_stable": [
            "**Packaging Inspection:** Verify all cans, jars, and boxes are sealed, dry, and free of dents, leaks, rust, or swelling.",
            "**Labeling & Grouping:** Group items by type and list the **best-before date**, **Quantity**, and allergens.",
            "**Storage:** Keep cartons dry, clean, and elevated off the floor during staging and transport.",
            "**Coordination:** Confirm pantry drop-off hours and receiving dock instructions ahead of arrival.",
        ],
    }

    items = list(
        checklists.get(
            category,
            [
                "**Verification:** Confirm exact food type, **Quantity**, preparation or expiry date, and storage history.",
                "**Temperature & Safety:** Hold food under safe temperature control until a trained coordinator verifies eligibility.",
                "**Rejection Rule:** Do not donate food with damaged packaging, unknown handling history, or any sign of spoilage.",
            ],
        )
    )

    if urgent:
        items.append(
            "**Urgent Pickup Alert:** Flag this batch as **High Urgency** when calling the partner so they prioritize immediate intake."
        )
    if request_boxes:
        items.append(
            "**Packaging Boxes:** Request clean, food-grade corrugated cartons or insulated crates from the recipient or stage spare catering trays before handoff."
        )
    if temp_control and category != "shelf_stable":
        items.append(
            "**Temperature Control Check:** Pre-chill coolers or pre-warm insulated Cambro/thermal carriers and log departure temperature before handoff."
        )
    elif temp_control and category == "shelf_stable":
        items.append(
            "**Temperature Control Note:** Keep shelf-stable items shielded from direct sunlight and excessive vehicle heat during transit."
        )

    return items


def load_partners(rows: Iterable[dict[str, str]]) -> list[Partner]:
    """Load partner directory entries cleanly, preserving backward compatibility."""
    loaded: list[Partner] = []
    for row in rows:
        loaded.append(
            Partner(
                name=str(row.get("name") or "").strip(),
                recipient_type=str(row.get("recipient_type") or "").strip(),
                accepts=str(row.get("accepts") or "").strip(),
                priority=str(row.get("priority") or "").strip(),
                note=str(row.get("note") or "").strip(),
                location=str(row.get("location") or "Cebu City").strip() or "Cebu City",
            )
        )
    return loaded


def match_partners_detailed(
    category: str,
    partners: Iterable[Partner],
    location: str | None = None,
) -> list[PartnerMatch]:
    """Recommend verified directory entries with transparent reasoning and location sorting."""
    if category == "needs_review":
        return []

    primary_accepts = {
        "prepared_hot_meal": {"prepared_hot_meal"},
        "refrigerated_perishable": {"refrigerated_perishable"},
        "frozen": {"frozen"},
        "shelf_stable": {"shelf_stable"},
    }.get(category, set())

    secondary_accepts = {
        "prepared_hot_meal": {"refrigerated_perishable"},
    }.get(category, set())

    reason_templates = {
        ("prepared_hot_meal", "prepared_hot_meal"): "Accepts ready-to-serve hot meals for immediate community distribution.",
        ("prepared_hot_meal", "refrigerated_perishable"): "Backup cold-storage option if meals are rapidly chilled below 5°C / 41°F before handoff.",
        ("refrigerated_perishable", "refrigerated_perishable"): "Equipped with cold storage suitable for chilled perishables and produce.",
        ("frozen", "frozen"): "Maintains freezer intake capacity for frozen-solid donations.",
        ("shelf_stable", "shelf_stable"): "Specializes in non-perishable dry and canned goods for longer-term pantry distribution.",
    }

    normalized_loc = (location or "").strip().lower()
    use_location = bool(normalized_loc and normalized_loc not in {"all", "all areas", "all metro cebu"})

    results: list[PartnerMatch] = []
    for partner in partners:
        if partner.accepts in primary_accepts:
            tier = "Primary Match"
        elif partner.accepts in secondary_accepts:
            tier = "Secondary Backup"
        else:
            continue

        loc_match = (not use_location) or (partner.location.lower() == normalized_loc)
        reason = reason_templates.get(
            (category, partner.accepts),
            f"Directory partner accepting {partner.accepts.replace('_', ' ')} items.",
        )
        if use_location and not loc_match:
            reason = f"{reason} (Nearby regional backup in {partner.location}.)"

        results.append(
            PartnerMatch(
                partner=partner,
                match_tier=tier,
                reason=reason,
                location_match=loc_match,
            )
        )

    def sort_key(match: PartnerMatch) -> tuple[int, int, int, str]:
        tier_rank = 0 if match.match_tier == "Primary Match" else 1
        loc_rank = 0 if match.location_match else 1
        try:
            prio_rank = int(match.partner.priority)
        except ValueError:
            prio_rank = 99
        return (tier_rank, loc_rank, prio_rank, match.partner.name)

    return sorted(results, key=sort_key)


def match_partners(
    category: str,
    partners: Iterable[Partner],
    location: str | None = None,
) -> list[Partner]:
    """Recommend directory entries by food category; never imply a live availability check."""
    return [item.partner for item in match_partners_detailed(category, partners, location=location)]


def parse_inventory_csv(raw: bytes) -> list[dict[str, str]]:
    """Read a CSV inventory defensively without assuming a fixed column schema."""
    if not raw or not raw.strip():
        raise ValueError("The uploaded CSV is empty. Include a header row and at least one surplus item.")
    if b"\x00" in raw:
        raise ValueError("This file appears to be binary rather than a valid CSV text file.")

    decoded = raw.decode("utf-8-sig", errors="replace")
    guard = inspect_user_input(decoded[:6000])
    if not guard.allowed and guard.reason in {"prompt_injection", "food_harm"}:
        raise ValueError("The uploaded CSV contains unsafe or instruction-like content and was rejected.")

    try:
        reader = csv.DictReader(io.StringIO(decoded))
    except csv.Error as exc:
        raise ValueError(f"Could not read the CSV structure: {exc}") from exc

    if not reader.fieldnames or not any((name or "").strip() for name in reader.fieldnames):
        raise ValueError("The CSV needs a header row, for example: item,quantity,prepared_or_expiry,storage.")

    rows: list[dict[str, str]] = []
    for raw_row in reader:
        cleaned: dict[str, str] = {}
        for key, value in raw_row.items():
            if key is None:
                # Extra values beyond header count are preserved cleanly under 'notes'
                extras = value if isinstance(value, list) else [value]
                extra_text = ", ".join(str(v).strip() for v in extras if v and str(v).strip())
                if extra_text:
                    cleaned["extra_notes"] = extra_text
                continue
            col = key.strip()
            if not col:
                continue
            cleaned[col] = str(value or "").strip()
        if any(cleaned.values()):
            rows.append(cleaned)

    if not rows:
        raise ValueError("The CSV has a header row but no inventory items yet. Add at least one item row.")
    return rows


def parse_inventory_text(raw: bytes) -> list[dict[str, str]]:
    """Parse a plain-text daily inventory list (one item per line) into structured rows."""
    if not raw or not raw.strip():
        raise ValueError("The uploaded text file is empty. Add one surplus food item per line.")
    if b"\x00" in raw:
        raise ValueError("This file appears to be binary rather than a plain text inventory file.")

    decoded = raw.decode("utf-8-sig", errors="replace")
    guard = inspect_user_input(decoded[:6000])
    if not guard.allowed and guard.reason in {"prompt_injection", "food_harm"}:
        raise ValueError("The uploaded text file includes unsafe or instruction-like content and was rejected.")

    rows: list[dict[str, str]] = []
    for line in decoded.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line).strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        extracted = extract_surplus_details(cleaned)
        rows.append(
            {
                "item": extracted.food_type,
                "quantity": extracted.quantity or "Unspecified",
                "prepared_or_expiry": extracted.timing or "Confirm with donor",
                "storage": extracted.condition or "Confirm storage",
            }
        )

    if not rows:
        raise ValueError("No inventory items were found in the text file. List one food item per line.")
    return rows


def summarize_inventory(
    rows: Iterable[dict[str, str]],
    partners: Iterable[Partner] | None = None,
    location: str | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Group parsed inventory rows into Immediate Rescue, Long-term Storage, and Needs Review."""
    partner_list = list(partners) if partners is not None else None
    grouped: dict[str, list[dict[str, str]]] = {
        "Immediate Rescue": [],
        "Long-term Storage": [],
        "Needs Review": [],
    }
    for row in rows:
        description = " ".join(str(v) for v in row.values())
        category = classify_food(description)
        enriched = {
            **row,
            "category": category,
            "perishability": perishability_label(category),
        }
        if partner_list is not None:
            matches = match_partners_detailed(category, partner_list, location=location)
            enriched["recommended_partner"] = (
                f"{matches[0].partner.name} ({matches[0].partner.recipient_type})"
                if matches
                else "Human safety review required"
            )

        bucket = urgency_label(category)
        grouped[bucket].append(enriched)
    return grouped


def format_inventory_markdown(grouped: dict[str, list[dict[str, str]]]) -> str:
    """Render grouped inventory summary as a clean ready-to-donate Markdown document."""
    lines = ["# EcoBite Ready-to-Donate Inventory Summary", ""]
    for heading in ("Immediate Rescue", "Long-term Storage", "Needs Review"):
        rows = grouped.get(heading, [])
        lines.append(f"## {heading} ({len(rows)})")
        if not rows:
            lines.append("- None")
        else:
            for row in rows:
                item_name = row.get("item") or next(iter(row.values()), "Surplus item")
                qty = row.get("quantity") or "Unspecified quantity"
                timing = row.get("prepared_or_expiry") or "Check timing"
                partner = row.get("recommended_partner")
                suffix = f" -> **Suggested Partner:** {partner}" if partner else ""
                lines.append(f"- **{item_name}** — **Quantity:** {qty} | **Timing:** {timing}{suffix}")
        lines.append("")
    lines.append(
        "> *Safety Notice: EcoBite assists with food-rescue logistics only. It does not guarantee ultimate food safety, provide legal advice, or dispatch delivery drivers.*"
    )
    return "\n".join(lines)


def format_checklist_markdown(
    item: SurplusItem,
    checklist: list[str],
    matches: list[PartnerMatch],
    location: str = "Cebu City",
) -> str:
    """Create a downloadable Markdown rescue plan and safety checklist."""
    lines = [
        "# EcoBite Surplus Rescue Plan & Safety Checklist",
        "",
        f"- **Food Item:** {item.food_type}",
        f"- **Classification:** {item.perishability} (`{item.category.replace('_', ' ')}`)",
        f"- **Urgency:** {item.urgency}",
        f"- **Quantity:** {item.quantity or 'Confirm before handoff'}",
        f"- **Timing / Expiry:** {item.timing or 'Confirm preparation or expiry time'}",
        f"- **Storage Condition:** {item.condition or 'Confirm storage temperature'}",
        f"- **Selected Area:** {location}",
        "",
    ]
    if item.safety_warning:
        lines.extend([f"> **WARNING:** {item.safety_warning}", ""])

    lines.append("## Packaging & Temperature-Control Checklist")
    for step in checklist:
        lines.append(f"- [ ] {step}")
    lines.append("")

    lines.append("## Recommended Partner Facilities (Confirm Capacity Before Handoff)")
    if matches:
        for match in matches:
            p = match.partner
            lines.append(
                f"- **{p.name}** ({p.recipient_type}, {p.location}) — *{match.match_tier}*: {match.reason} {p.note}"
            )
    else:
        lines.append("- *No automatic match.* Complete a human food-safety review before routing this item.")

    lines.extend(
        [
            "",
            "---",
            "*Disclaimer: EcoBite Rescue Bot supports food-rescue logistics only. It does not dispense legal liability advice, guarantee ultimate food safety, or physically dispatch delivery drivers.*",
        ]
    )
    return "\n".join(lines)


def build_local_rescue_reply(
    item: SurplusItem,
    matches: list[PartnerMatch],
    checklist: list[str],
    *,
    location: str = "Cebu City",
    fallback_note: str | None = None,
) -> str:
    """Generate a warm, natural, proposal-aligned rescue reply without requiring an LLM call."""
    if item.safety_warning:
        return (
            f"Please hold off on donating this batch for now — {item.safety_warning}\n\n"
            "EcoBite cannot guarantee food safety or route items with potential spoilage red flags; please follow local food-safety guidelines and discard anything uncertain."
        )

    top_partner = matches[0] if matches else None
    item_summary = f"**{item.food_type}**"
    if item.quantity and item.quantity.lower() not in item.food_type.lower():
        qty_phrase = f" (**Quantity:** {item.quantity})"
    elif item.quantity:
        qty_phrase = f" (**Quantity:** {item.quantity})"
    else:
        qty_phrase = ""

    intro = f"Thank you for rescuing {item_summary}{qty_phrase} — let's get this organized smoothly."

    if top_partner:
        p = top_partner.partner
        provisional_label = "provisional match" if item.provisional else "top match"
        partner_line = (
            f" Your {provisional_label} near **{location}** is **{p.name}** ({p.recipient_type}, {p.location}), "
            f"which {top_partner.reason[0].lower() + top_partner.reason[1:]}"
        )
        if item.pickup_requested:
            partner_line += (
                " Please note that EcoBite does not dispatch delivery drivers, so contact them directly to coordinate pickup or drop-off."
            )
        else:
            partner_line += (
                " Please contact them directly to confirm capacity and handoff, as EcoBite does not dispatch drivers."
            )
    else:
        partner_line = (
            " Share what specific food items you have and how they are currently stored so I can suggest the best partner facility."
        )

    missing_line = ""
    if item.missing_fields:
        friendly_missing = [f.lower() for f in item.missing_fields]
        missing_line = f" To confirm eligibility, could you share the **{' and '.join(friendly_missing)}**?"

    bullets = "\n".join(f"- {step}" for step in checklist[:4])
    reply = f"{intro}{partner_line}{missing_line}\n\n**Quick Safety Checklist:**\n{bullets}"
    if fallback_note:
        reply += f"\n\n_{fallback_note}_"
    return reply
