"""Agentic Python tools for EcoBite Surplus Rescue Chatbot.

Provides three deterministic, testable Python tools callable via native LLM
function calling (or deterministic fallback routing):
1. `calculate_rescue_impact` — Estimates meals rescued, CO2e prevented, and PHP value saved.
2. `check_food_safety_window` — Looks up safe holding temperatures and rescue time windows.
3. `query_surplus_dataset` — Queries `data/surplus_rescue_data.csv` for live rescue statistics.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESCUE_DATASET_PATH = DATA_DIR / "surplus_rescue_data.csv"

# Conversion factors aligned with `data/docs/ecobite_faq.md`
IMPACT_FACTORS: dict[str, dict[str, float | str]] = {
    "prepared_hot_meal": {
        "label": "Prepared Hot Meals",
        "co2e_per_kg": 3.2,
        "php_per_kg": 260.0,
    },
    "dairy_chilled": {
        "label": "Dairy & Chilled Perishables",
        "co2e_per_kg": 3.8,
        "php_per_kg": 240.0,
    },
    "refrigerated_perishable": {
        "label": "Refrigerated Perishables",
        "co2e_per_kg": 3.4,
        "php_per_kg": 230.0,
    },
    "frozen": {
        "label": "Frozen Goods",
        "co2e_per_kg": 3.0,
        "php_per_kg": 280.0,
    },
    "bakery": {
        "label": "Bakery & Bread",
        "co2e_per_kg": 1.9,
        "php_per_kg": 180.0,
    },
    "shelf_stable": {
        "label": "Shelf-Stable Pantry Goods",
        "co2e_per_kg": 1.6,
        "php_per_kg": 140.0,
    },
    "fresh_produce": {
        "label": "Fresh Produce",
        "co2e_per_kg": 1.4,
        "php_per_kg": 110.0,
    },
}

CATEGORY_ALIASES: dict[str, str] = {
    "hot": "prepared_hot_meal",
    "hot_meal": "prepared_hot_meal",
    "hot_meals": "prepared_hot_meal",
    "prepared": "prepared_hot_meal",
    "prepared_hot_meal": "prepared_hot_meal",
    "catering": "prepared_hot_meal",
    "cooked": "prepared_hot_meal",
    "dairy": "dairy_chilled",
    "dairy_chilled": "dairy_chilled",
    "milk": "dairy_chilled",
    "chilled": "refrigerated_perishable",
    "refrigerated": "refrigerated_perishable",
    "refrigerated_perishable": "refrigerated_perishable",
    "perishable": "refrigerated_perishable",
    "produce": "fresh_produce",
    "fresh_produce": "fresh_produce",
    "fruits": "fresh_produce",
    "vegetables": "fresh_produce",
    "bakery": "bakery",
    "bread": "bakery",
    "pastries": "bakery",
    "frozen": "frozen",
    "shelf_stable": "shelf_stable",
    "pantry": "shelf_stable",
    "canned": "shelf_stable",
    "dry": "shelf_stable",
    "non_perishable": "shelf_stable",
}

SAFETY_WINDOWS: dict[tuple[str, str], dict[str, Any]] = {
    ("prepared_hot_meal", "hot_held"): {
        "safe_temp": ">= 60°C (140°F)",
        "max_window_hours": 2,
        "tropical_ambient_rule": "1 hour max if unrefrigerated above 32°C (90°F)",
        "recommended_facility": "Night shelter or community kitchen with immediate meal service",
        "notes": "Keep in insulated thermal carriers above 60°C or rapidly cool below 5°C in shallow pans.",
    },
    ("prepared_hot_meal", "chilled"): {
        "safe_temp": "0°C–4°C (32°F–40°F)",
        "max_window_hours": 24,
        "tropical_ambient_rule": "1 hour max if unrefrigerated above 32°C (90°F)",
        "recommended_facility": "Community kitchen or cold-storage hub with reheating capability",
        "notes": "Must be cooled rapidly from 60°C to <= 5°C before sealed cold transport.",
    },
    ("refrigerated_perishable", "chilled"): {
        "safe_temp": "0°C–4°C (32°F–40°F)",
        "max_window_hours": 24,
        "tropical_ambient_rule": "1 hour max if unrefrigerated above 32°C (90°F)",
        "recommended_facility": "Community fridge or cold-storage rescue hub",
        "notes": "Transport in pre-chilled coolers with ice packs; separate raw items from ready-to-eat items.",
    },
    ("dairy_chilled", "chilled"): {
        "safe_temp": "0°C–4°C (32°F–40°F)",
        "max_window_hours": 24,
        "tropical_ambient_rule": "1 hour max if unrefrigerated above 32°C (90°F)",
        "recommended_facility": "Community fridge or cold-storage rescue hub",
        "notes": "Accept only unopened dairy prior to use-by date with continuous cold chain.",
    },
    ("fresh_produce", "chilled"): {
        "safe_temp": "0°C–4°C (32°F–40°F) for cut produce; cool dry for whole produce",
        "max_window_hours": 48,
        "tropical_ambient_rule": "Cut produce follows the 2-hour rule (1 hour above 32°C)",
        "recommended_facility": "Community fridge or food pantry",
        "notes": "Inspect for bruising or mold; keep cut salads strictly <= 4°C.",
    },
    ("bakery", "ambient_dry"): {
        "safe_temp": "Cool, dry room temperature (plain bread); <= 4°C if cream/custard filled",
        "max_window_hours": 36,
        "tropical_ambient_rule": "Cream- or meat-filled pastries must follow chilled 2-hour/1-hour rules",
        "recommended_facility": "Food pantry or community shelter",
        "notes": "Keep sealed in food-grade bags or clean dry cartons with allergen labels.",
    },
    ("frozen", "frozen"): {
        "safe_temp": "<= -18°C (0°F)",
        "max_window_hours": 2160,
        "tropical_ambient_rule": "Use insulated freezer totes during transit; never thaw and refreeze",
        "recommended_facility": "Mutual-aid freezer network",
        "notes": "Verify frozen-solid condition and clear freeze date + allergen labeling.",
    },
    ("shelf_stable", "ambient_dry"): {
        "safe_temp": "Cool, dry storage (15°C–25°C, off floor)",
        "max_window_hours": 720,
        "tropical_ambient_rule": "Shield sealed cartons from direct sun and excessive vehicle heat",
        "recommended_facility": "Food pantry or food bank",
        "notes": "Reject bulging, leaking, rusted, or deeply seam-dented cans.",
    },
}


@dataclass(frozen=True)
class ToolExecution:
    """Record of an executed Python tool for transparency and UI trace."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    via: str = "native_function_calling"


def normalize_food_category(food_category: str) -> str:
    """Map free-form food category strings onto canonical EcoBite categories."""
    cleaned = re.sub(r"[\s\-]+", "_", (food_category or "").strip().lower())
    if cleaned in IMPACT_FACTORS:
        return cleaned
    if cleaned in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[cleaned]
    for alias, canonical in CATEGORY_ALIASES.items():
        if alias in cleaned:
            return canonical
    return "prepared_hot_meal"


def calculate_rescue_impact(weight_kg: float, food_category: str = "prepared_hot_meal") -> dict[str, Any]:
    """Calculate estimated meals rescued, CO2e prevented (kg), and PHP value saved."""
    try:
        weight = float(weight_kg)
    except (TypeError, ValueError):
        return {"error": "weight_kg must be a positive number."}
    if weight <= 0:
        return {"error": "weight_kg must be greater than zero."}

    canonical = normalize_food_category(food_category)
    factors = IMPACT_FACTORS[canonical]
    meals_rescued = max(1, int(round(weight / 0.5)))
    co2e_prevented_kg = round(weight * float(factors["co2e_per_kg"]), 2)
    estimated_value_php = round(weight * float(factors["php_per_kg"]), 2)

    return {
        "food_category": canonical,
        "category_label": str(factors["label"]),
        "weight_kg": round(weight, 2),
        "meals_rescued": meals_rescued,
        "co2e_prevented_kg": co2e_prevented_kg,
        "estimated_value_php": estimated_value_php,
        "methodology": "0.5 kg per meal; category-specific CO2e and Metro Cebu PHP/kg estimates.",
    }


def check_food_safety_window(food_category: str, storage_type: str = "chilled") -> dict[str, Any]:
    """Look up safe holding temperature and maximum rescue window for a food category."""
    canonical = normalize_food_category(food_category)
    storage = re.sub(r"[\s\-]+", "_", (storage_type or "").strip().lower())

    if storage in {"hot", "hot_held", "hot_holding", "warm"}:
        storage_key = "hot_held"
    elif storage in {"frozen", "freezer"}:
        storage_key = "frozen"
    elif storage in {"dry", "ambient", "ambient_dry", "room", "room_temperature", "room_temp"}:
        storage_key = "ambient_dry"
    else:
        storage_key = "chilled"

    entry = SAFETY_WINDOWS.get((canonical, storage_key))
    if entry is None:
        # Pick best default storage for the canonical category
        for (cat, stype), candidate in SAFETY_WINDOWS.items():
            if cat == canonical:
                storage_key = stype
                entry = candidate
                break
    if entry is None:
        entry = SAFETY_WINDOWS[("prepared_hot_meal", "hot_held")]

    return {
        "food_category": canonical,
        "storage_type": storage_key,
        "danger_zone": "5°C–60°C (41°F–140°F)",
        **entry,
    }


def load_rescue_dataset(path: Path = RESCUE_DATASET_PATH) -> pd.DataFrame:
    """Load the structured EcoBite surplus rescue CSV dataset."""
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def query_surplus_dataset(
    area: str = "all",
    food_category: str = "all",
    metric: str = "summary",
    *,
    dataset_path: Path = RESCUE_DATASET_PATH,
) -> dict[str, Any]:
    """Query `data/surplus_rescue_data.csv` for totals, top categories, and area breakdowns."""
    df = load_rescue_dataset(dataset_path)
    if df.empty:
        return {"error": "Rescue dataset is currently unavailable."}

    filtered = df.copy()
    area_clean = (area or "all").strip()
    if area_clean and area_clean.lower() not in {"all", "all areas", "all metro cebu", "metro cebu"}:
        filtered = filtered[filtered["area"].str.lower() == area_clean.lower()]

    cat_clean = (food_category or "all").strip()
    if cat_clean and cat_clean.lower() not in {"all", "all categories", "any"}:
        canonical = normalize_food_category(cat_clean)
        filtered = filtered[filtered["food_category"].str.lower() == canonical]

    if filtered.empty:
        return {
            "area_filter": area_clean,
            "category_filter": cat_clean,
            "rescue_count": 0,
            "message": "No rescue records matched the specified filters.",
        }

    by_category = (
        filtered.groupby("food_category", as_index=False)[
            ["weight_kg", "meals_rescued", "co2e_prevented_kg", "estimated_value_php"]
        ]
        .sum()
        .sort_values("weight_kg", ascending=False)
    )
    by_area = (
        filtered.groupby("area", as_index=False)[
            ["weight_kg", "meals_rescued", "co2e_prevented_kg"]
        ]
        .sum()
        .sort_values("weight_kg", ascending=False)
    )
    top_partners = (
        filtered.groupby("partner_name", as_index=False)["meals_rescued"]
        .sum()
        .sort_values("meals_rescued", ascending=False)
        .head(3)
    )

    return {
        "dataset": dataset_path.name,
        "metric_requested": metric or "summary",
        "area_filter": area_clean,
        "category_filter": cat_clean,
        "rescue_count": int(len(filtered)),
        "total_weight_kg": round(float(filtered["weight_kg"].sum()), 2),
        "total_meals_rescued": int(filtered["meals_rescued"].sum()),
        "total_co2e_prevented_kg": round(float(filtered["co2e_prevented_kg"].sum()), 2),
        "total_value_php": round(float(filtered["estimated_value_php"].sum()), 2),
        "top_category": str(by_category.iloc[0]["food_category"]),
        "category_breakdown": [
            {
                "food_category": str(r["food_category"]),
                "weight_kg": round(float(r["weight_kg"]), 2),
                "meals_rescued": int(r["meals_rescued"]),
                "co2e_prevented_kg": round(float(r["co2e_prevented_kg"]), 2),
            }
            for _, r in by_category.iterrows()
        ],
        "area_breakdown": [
            {
                "area": str(r["area"]),
                "weight_kg": round(float(r["weight_kg"]), 2),
                "meals_rescued": int(r["meals_rescued"]),
                "co2e_prevented_kg": round(float(r["co2e_prevented_kg"]), 2),
            }
            for _, r in by_area.iterrows()
        ],
        "top_partners": [
            {"partner_name": str(r["partner_name"]), "meals_rescued": int(r["meals_rescued"])}
            for _, r in top_partners.iterrows()
        ],
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_rescue_impact",
            "description": (
                "Calculate estimated meals rescued, CO2e greenhouse gas emissions prevented (kg), "
                "and estimated monetary food value saved (PHP) for a given surplus food weight in kg and category."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "weight_kg": {
                        "type": "number",
                        "description": "Estimated weight of surplus food in kilograms (must be > 0).",
                    },
                    "food_category": {
                        "type": "string",
                        "description": (
                            "Food category such as prepared_hot_meal, bakery, fresh_produce, "
                            "dairy_chilled, refrigerated_perishable, frozen, or shelf_stable."
                        ),
                    },
                },
                "required": ["weight_kg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_food_safety_window",
            "description": (
                "Look up the safe holding temperature range, maximum safe rescue time window (hours), "
                "danger-zone alert, and recommended recipient facility type for a food category and storage condition."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "food_category": {
                        "type": "string",
                        "description": "Food category (e.g., prepared_hot_meal, dairy_chilled, bakery, fresh_produce, frozen, shelf_stable).",
                    },
                    "storage_type": {
                        "type": "string",
                        "description": "Storage condition: hot_held, chilled, frozen, or ambient_dry.",
                    },
                },
                "required": ["food_category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_surplus_dataset",
            "description": (
                "Query EcoBite's structured Metro Cebu surplus rescue dataset (data/surplus_rescue_data.csv) "
                "for total rescues, weight rescued, meals rescued, CO2e prevented, top categories, area totals, and top partners."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {
                        "type": "string",
                        "description": "Metro Cebu area filter ('Cebu City', 'Mandaue City', 'Lapu-Lapu City', or 'all').",
                    },
                    "food_category": {
                        "type": "string",
                        "description": "Optional food category filter or 'all'.",
                    },
                    "metric": {
                        "type": "string",
                        "description": "Requested focus such as 'summary', 'top_categories', 'by_area', or 'top_partners'.",
                    },
                },
                "required": [],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
    """Safely dispatch a tool call by name."""
    if isinstance(arguments, str):
        try:
            parsed_args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            parsed_args = {}
    elif isinstance(arguments, dict):
        parsed_args = arguments
    else:
        parsed_args = {}

    if name == "calculate_rescue_impact":
        return calculate_rescue_impact(
            weight_kg=parsed_args.get("weight_kg", 0),
            food_category=str(parsed_args.get("food_category") or "prepared_hot_meal"),
        )
    if name == "check_food_safety_window":
        return check_food_safety_window(
            food_category=str(parsed_args.get("food_category") or "prepared_hot_meal"),
            storage_type=str(parsed_args.get("storage_type") or "chilled"),
        )
    if name == "query_surplus_dataset":
        return query_surplus_dataset(
            area=str(parsed_args.get("area") or "all"),
            food_category=str(parsed_args.get("food_category") or "all"),
            metric=str(parsed_args.get("metric") or "summary"),
        )
    return {"error": f"Unknown tool: {name}"}


def auto_select_fallback_tools(prompt: str, default_area: str = "all") -> list[ToolExecution]:
    """Deterministically execute matching tools when native tool calling is unavailable."""
    lower = (prompt or "").lower()
    executions: list[ToolExecution] = []

    # 1. Impact calculation query (e.g., "calculate impact of 25 kg of bakery")
    kg_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|kilograms?|kilos?)\b", lower)
    impact_intent = bool(
        re.search(r"\b(?:impact|co2|co2e|carbon|emissions?|meals?\s+rescued|value\s+saved|how\s+many\s+meals|calculate)\b", lower)
    )
    if kg_match and impact_intent:
        weight_kg = float(kg_match.group(1))
        category = "prepared_hot_meal"
        for keyword, canonical in (
            ("bakery", "bakery"),
            ("bread", "bakery"),
            ("pastry", "bakery"),
            ("pastries", "bakery"),
            ("produce", "fresh_produce"),
            ("vegetable", "fresh_produce"),
            ("fruit", "fresh_produce"),
            ("dairy", "dairy_chilled"),
            ("milk", "dairy_chilled"),
            ("cheese", "dairy_chilled"),
            ("frozen", "frozen"),
            ("canned", "shelf_stable"),
            ("shelf", "shelf_stable"),
            ("pantry", "shelf_stable"),
            ("dry", "shelf_stable"),
        ):
            if keyword in lower:
                category = canonical
                break
        args = {"weight_kg": weight_kg, "food_category": category}
        executions.append(
            ToolExecution(
                name="calculate_rescue_impact",
                arguments=args,
                result=calculate_rescue_impact(**args),
                via="deterministic_tool_router",
            )
        )

    # 2. Dataset statistics query
    dataset_intent = bool(
        re.search(
            r"\b(?:dataset|statistics|stats|totals?|top\s+(?:surplus\s+)?categor(?:y|ies)|how\s+much\s+(?:food|weight|co2|meals)\s+(?:has|have|was|were)\s+(?:been\s+)?rescued|rescue\s+data|breakdown\s+by\s+area|which\s+(?:area|city|partner))\b",
            lower,
        )
    )
    if dataset_intent:
        area_arg = "all"
        for city in ("Cebu City", "Mandaue City", "Lapu-Lapu City"):
            if city.lower() in lower:
                area_arg = city
                break
        if area_arg == "all" and "all" not in lower and default_area in {"Cebu City", "Mandaue City", "Lapu-Lapu City"} and "by area" not in lower and "metro cebu" not in lower:
            area_arg = "all"
        args = {"area": area_arg, "food_category": "all", "metric": "summary"}
        executions.append(
            ToolExecution(
                name="query_surplus_dataset",
                arguments=args,
                result=query_surplus_dataset(**args),
                via="deterministic_tool_router",
            )
        )

    # 3. Safe storage window query
    window_intent = bool(
        re.search(r"\b(?:safe\s+(?:storage\s+)?window|how\s+long\s+(?:can|is)|shelf[- ]?life|holding\s+temp(?:erature)?)\b", lower)
    )
    if window_intent:
        category = normalize_food_category(lower)
        storage = "hot_held" if "hot" in lower else ("frozen" if "frozen" in lower else ("ambient_dry" if any(w in lower for w in ("dry", "room", "canned", "bakery", "bread")) else "chilled"))
        args = {"food_category": category, "storage_type": storage}
        executions.append(
            ToolExecution(
                name="check_food_safety_window",
                arguments=args,
                result=check_food_safety_window(**args),
                via="deterministic_tool_router",
            )
        )

    return executions


def format_tool_results_for_reply(executions: list[ToolExecution]) -> str:
    """Format tool outputs into crisp Markdown when rendering a local fallback answer."""
    if not executions:
        return ""
    sections: list[str] = []
    for ex in executions:
        res = ex.result
        if ex.name == "calculate_rescue_impact" and "error" not in res:
            sections.append(
                f"**Rescue Impact Estimate ({res['category_label']}, {res['weight_kg']} kg):**\n"
                f"- **Estimated Meals Rescued:** {res['meals_rescued']:,} meals\n"
                f"- **CO2e Prevented:** {res['co2e_prevented_kg']:,} kg CO2e\n"
                f"- **Estimated Value Saved:** ₱{res['estimated_value_php']:,.2f}"
            )
        elif ex.name == "query_surplus_dataset" and "error" not in res and res.get("rescue_count", 0) > 0:
            top_cats = ", ".join(
                f"{c['food_category'].replace('_', ' ').title()} ({c['weight_kg']} kg)"
                for c in res["category_breakdown"][:3]
            )
            sections.append(
                f"**EcoBite Rescue Dataset Summary ({res['area_filter']}):**\n"
                f"- **Logged Rescues:** {res['rescue_count']} batches ({res['total_weight_kg']:,} kg total)\n"
                f"- **Total Meals Rescued:** {res['total_meals_rescued']:,} meals\n"
                f"- **Total CO2e Prevented:** {res['total_co2e_prevented_kg']:,} kg CO2e (₱{res['total_value_php']:,.2f} saved)\n"
                f"- **Top Categories:** {top_cats}"
            )
        elif ex.name == "check_food_safety_window":
            sections.append(
                f"**Safe Storage Window ({res['food_category'].replace('_', ' ').title()} — {res['storage_type'].replace('_', ' ')}):**\n"
                f"- **Safe Temperature:** {res['safe_temp']}\n"
                f"- **Max Rescue Window:** {res['max_window_hours']} hours (Danger zone: {res['danger_zone']})\n"
                f"- **Tropical Climate Note:** {res['tropical_ambient_rule']}\n"
                f"- **Recommended Facility:** {res['recommended_facility']}"
            )
    return "\n\n".join(sections)
