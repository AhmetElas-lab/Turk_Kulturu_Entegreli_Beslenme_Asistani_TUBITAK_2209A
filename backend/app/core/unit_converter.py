from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Tuple, Union

AmountInput = Union[int, float, str, None]

# Matches explicit parenthetical SI quantities like "paket (200 ml)" or "paket (80 gr)"
PAREN_SI_PATTERN = re.compile(
    r"\(\s*(\d+(?:[.,]\d+)?)\s*(ml|l|lt|litre|g|gr|gram|kg|mg)\s*\)",
    re.IGNORECASE,
)

# Matches additive compound units like "su bardağı + 2 yemek kaşığı"
COMPOUND_ADD_PATTERN = re.compile(
    r"^(?P<base>.+?)\s*\+\s*(?P<extra_amt>\d+(?:[.,]\d+)?)\s+(?P<extra_unit>.+)$"
)


@dataclass(frozen=True)
class ConversionResult:
    """Standardized output of unit-to-SI ('g' or 'ml') conversion."""

    value: Optional[float]
    si_unit: Optional[str]  # "g", "ml", canonical countable unit, or None
    unit_kind: str  # "mass" | "volume" | "countable" | "vague" | "unknown"
    canonical_unit: Optional[str]
    modifier_factor: float
    is_estimated: bool
    range_min: Optional[float] = None
    range_max: Optional[float] = None
    explanation: Optional[str] = None
    note: Optional[str] = None


@dataclass(frozen=True)
class GramConversionResult:
    """Output of full ingredient-aware conversion to grams using ingredients.json density/piece weights."""

    ingredient: str
    grams: Optional[float]
    si_value: Optional[float]
    si_unit: Optional[str]
    method: str  # "direct_mass" | "volume_exact_density" | "volume_category_density" | "piece_weight" | "missing_density" | "missing_piece_weight" | "vague" | "unknown"
    density_used: Optional[float]
    is_estimated: bool
    range_min_g: Optional[float] = None
    range_max_g: Optional[float] = None
    note: Optional[str] = None


def normalize_turkish(text: str) -> str:
    """Lowercase Turkish text accurately and collapse extra whitespace."""
    lowered = text.replace("İ", "i").replace("I", "ı").lower()
    return " ".join(lowered.split())


def ascii_fold_turkish(text: str) -> str:
    """Fold Turkish diacritics to ASCII for resilient alias matching."""
    table = str.maketrans("çğıöşü", "cgiosu")
    return normalize_turkish(text).translate(table)


class UnitConverter:
    """Convert Turkish culinary units to SI ('g' or 'ml') and resolve grams via ingredients.json."""

    def __init__(
        self,
        units_path: Path | str,
        ingredients_path: Optional[Path | str] = None,
    ) -> None:
        self.units_path = Path(units_path)
        with open(self.units_path, "r", encoding="utf-8") as file:
            raw: Dict[str, Any] = json.load(file)

        self.mass_to_g: Dict[str, Dict[str, Any]] = raw["mass_to_g"]
        self.volume_to_ml: Dict[str, Dict[str, Any]] = raw["volume_to_ml"]
        self.countable_units: Dict[str, str] = raw["countable_units"]
        self.vague_units: Dict[str, str] = raw["vague_units"]
        self.unit_aliases: Dict[str, str] = raw["unit_aliases"]
        self.modifiers: Dict[str, Dict[str, Any]] = raw["modifiers"]
        self.size_only_units: Dict[str, list[str]] = raw["size_only_units"]
        self.number_words: Dict[str, float] = raw["turkish_number_words"]

        # Load external ingredients.json (densities and piece weights live here)
        self.ingredients: Dict[str, Dict[str, Any]] = {}
        self.category_densities: Dict[str, float] = {}
        self.ingredients_path: Optional[Path] = (
            Path(ingredients_path) if ingredients_path is not None else None
        )
        if self.ingredients_path is not None and self.ingredients_path.exists():
            self._load_ingredients(self.ingredients_path)

        # Build ASCII-folded lookup maps for typo-tolerant unit matching
        self._folded_canonical: Dict[str, str] = {}
        all_canonical = (
            list(self.mass_to_g.keys())
            + list(self.volume_to_ml.keys())
            + list(self.countable_units.keys())
            + list(self.vague_units.keys())
        )
        for key in all_canonical:
            self._folded_canonical[ascii_fold_turkish(key)] = key
        for alias, target in self.unit_aliases.items():
            self._folded_canonical[ascii_fold_turkish(alias)] = target

    def _load_ingredients(self, path: Path) -> None:
        """Load ingredient densities and piece weights from ingredients.json."""
        with open(path, "r", encoding="utf-8") as file:
            ing_data: Dict[str, Any] = json.load(file)

        # Support both {"ingredients": {...}, "category_densities": {...}} and flat dicts
        raw_ingredients = ing_data.get("ingredients", ing_data) if isinstance(ing_data, dict) else {}
        if isinstance(raw_ingredients, dict):
            self.ingredients = {
                normalize_turkish(name): meta
                for name, meta in raw_ingredients.items()
                if isinstance(meta, dict)
            }
        raw_cats = ing_data.get("category_densities", {}) if isinstance(ing_data, dict) else {}
        if isinstance(raw_cats, dict):
            self.category_densities = {
                normalize_turkish(cat): float(val)
                for cat, val in raw_cats.items()
            }

    def parse_amount(self, raw_amount: AmountInput) -> Optional[float]:
        """Parse numeric, fraction, comma-decimal, or Turkish word amounts into float."""
        if raw_amount is None:
            return None
        if isinstance(raw_amount, (int, float)):
            return float(raw_amount)

        cleaned = normalize_turkish(str(raw_amount))
        if not cleaned:
            return None

        if cleaned in self.number_words:
            return self.number_words[cleaned]

        # Handle mixed fractions like "1 1/2"
        if " " in cleaned and "/" in cleaned:
            parts = cleaned.split()
            if len(parts) == 2:
                try:
                    return float(parts[0].replace(",", ".")) + float(Fraction(parts[1]))
                except (ValueError, ZeroDivisionError):
                    return None

        # Handle simple fractions like "1/2"
        if "/" in cleaned:
            try:
                return float(Fraction(cleaned))
            except (ValueError, ZeroDivisionError):
                return None

        # Handle Turkish decimal comma like "1,5"
        try:
            return float(cleaned.replace(",", "."))
        except ValueError:
            return None

    def _resolve_canonical(self, text: str) -> str:
        """Resolve direct alias or diacritic-insensitive match to canonical unit name."""
        norm = normalize_turkish(text)
        if norm in self.unit_aliases:
            return self.unit_aliases[norm]
        if (
            norm in self.mass_to_g
            or norm in self.volume_to_ml
            or norm in self.countable_units
            or norm in self.vague_units
        ):
            return norm
        folded = ascii_fold_turkish(norm)
        return self._folded_canonical.get(folded, norm)

    def _extract_embedded_modifier(
        self, raw_unit: str, explicit_modifier: Optional[str]
    ) -> Tuple[str, Optional[str]]:
        """Extract modifier prefix or suffix embedded inside a unit string."""
        norm = normalize_turkish(raw_unit)

        if (
            norm in self.volume_to_ml
            or norm in self.mass_to_g
            or norm in self.countable_units
            or norm in self.vague_units
            or norm in self.unit_aliases
        ):
            return norm, explicit_modifier

        if norm in self.size_only_units:
            mapped_unit, mapped_mod = self.size_only_units[norm]
            return mapped_unit, explicit_modifier or mapped_mod

        tokens = norm.split()
        if len(tokens) >= 2:
            if tokens[0] in self.modifiers:
                return " ".join(tokens[1:]), explicit_modifier or tokens[0]
            if tokens[-1] in self.modifiers:
                return " ".join(tokens[:-1]), explicit_modifier or tokens[-1]

        return norm, explicit_modifier

    def _convert_parenthetical_si(
        self, amount: float, raw_unit: str
    ) -> Optional[ConversionResult]:
        """Handle packaged units with explicit SI content like 'paket (200 ml)' or 'paket (80 gr)'."""
        match = PAREN_SI_PATTERN.search(raw_unit)
        if not match:
            return None

        inner_amount = float(match.group(1).replace(",", "."))
        inner_unit = self._resolve_canonical(match.group(2))
        total_amount = amount * inner_amount

        if inner_unit in self.mass_to_g:
            grams = round(total_amount * self.mass_to_g[inner_unit]["value"], 2)
            return ConversionResult(
                value=grams,
                si_unit="g",
                unit_kind="mass",
                canonical_unit=inner_unit,
                modifier_factor=1.0,
                is_estimated=False,
                range_min=grams,
                range_max=grams,
                explanation=f"Ambalaj içi açık kütle: {inner_amount:g} {inner_unit}.",
                note=f"Extracted from parenthetical unit '{raw_unit}'.",
            )

        if inner_unit in self.volume_to_ml:
            ml = round(total_amount * self.volume_to_ml[inner_unit]["value"], 2)
            return ConversionResult(
                value=ml,
                si_unit="ml",
                unit_kind="volume",
                canonical_unit=inner_unit,
                modifier_factor=1.0,
                is_estimated=False,
                range_min=ml,
                range_max=ml,
                explanation=f"Ambalaj içi açık hacim: {inner_amount:g} {inner_unit}.",
                note=f"Extracted from parenthetical unit '{raw_unit}'.",
            )

        return None

    def _convert_compound_add(
        self, amount: float, norm_unit: str
    ) -> Optional[ConversionResult]:
        """Handle additive volume idioms like 'su bardağı + 2 yemek kaşığı'."""
        match = COMPOUND_ADD_PATTERN.match(norm_unit)
        if not match:
            return None

        base_unit = self._resolve_canonical(match.group("base"))
        extra_amt = float(match.group("extra_amt").replace(",", "."))
        extra_unit = self._resolve_canonical(match.group("extra_unit"))

        if base_unit in self.volume_to_ml and extra_unit in self.volume_to_ml:
            base_entry = self.volume_to_ml[base_unit]
            extra_entry = self.volume_to_ml[extra_unit]
            total_ml = round(
                amount * base_entry["value"] + extra_amt * extra_entry["value"], 2
            )
            min_ml = round(
                amount * base_entry["range_ml"][0]
                + extra_amt * extra_entry["range_ml"][0],
                2,
            )
            max_ml = round(
                amount * base_entry["range_ml"][1]
                + extra_amt * extra_entry["range_ml"][1],
                2,
            )
            return ConversionResult(
                value=total_ml,
                si_unit="ml",
                unit_kind="volume",
                canonical_unit=f"{base_unit} + {extra_unit}",
                modifier_factor=1.0,
                is_estimated=True,
                range_min=min_ml,
                range_max=max_ml,
                explanation=f"Bileşik ölçü: {amount:g} {base_unit} + {extra_amt:g} {extra_unit}.",
            )
        return None

    def convert(
        self,
        amount: AmountInput,
        unit: Optional[str],
        modifier: Optional[str] = None,
    ) -> ConversionResult:
        """Convert (amount, unit, modifier) into SI grams/milliliters, countable pass-through, or vague."""
        parsed_amount = self.parse_amount(amount)

        if not unit or not str(unit).strip():
            return ConversionResult(
                value=None,
                si_unit=None,
                unit_kind="vague",
                canonical_unit=None,
                modifier_factor=1.0,
                is_estimated=True,
                note="Unit is empty or missing.",
            )

        raw_unit = normalize_turkish(str(unit))

        if parsed_amount is not None:
            paren_result = self._convert_parenthetical_si(parsed_amount, raw_unit)
            if paren_result is not None:
                return paren_result

        stripped_unit, resolved_mod = self._extract_embedded_modifier(raw_unit, modifier)
        canonical_unit = self._resolve_canonical(stripped_unit)

        mod_factor = 1.0
        if resolved_mod:
            norm_mod = normalize_turkish(resolved_mod)
            if norm_mod in self.modifiers:
                mod_factor = float(self.modifiers[norm_mod]["factor"])

        if canonical_unit in self.vague_units:
            return ConversionResult(
                value=None,
                si_unit=None,
                unit_kind="vague",
                canonical_unit=canonical_unit,
                modifier_factor=mod_factor,
                is_estimated=True,
                explanation=self.vague_units[canonical_unit],
                note="Vague culinary expression; exact quantity must not be fabricated.",
            )

        if parsed_amount is None:
            return ConversionResult(
                value=None,
                si_unit=None,
                unit_kind="vague",
                canonical_unit=canonical_unit,
                modifier_factor=mod_factor,
                is_estimated=True,
                note="Numeric amount is missing or unparseable.",
            )

        if parsed_amount < 0:
            raise ValueError(f"Amount cannot be negative: {parsed_amount}")

        compound_result = self._convert_compound_add(parsed_amount, canonical_unit)
        if compound_result is not None:
            return compound_result

        if canonical_unit in self.mass_to_g:
            entry = self.mass_to_g[canonical_unit]
            grams = round(parsed_amount * entry["value"], 2)
            return ConversionResult(
                value=grams,
                si_unit="g",
                unit_kind="mass",
                canonical_unit=canonical_unit,
                modifier_factor=1.0,
                is_estimated=False,
                range_min=grams,
                range_max=grams,
                explanation=entry["explanation"],
            )

        if canonical_unit in self.volume_to_ml:
            entry = self.volume_to_ml[canonical_unit]
            ml = round(parsed_amount * entry["value"] * mod_factor, 2)
            min_ml = round(parsed_amount * entry["range_ml"][0] * mod_factor, 2)
            max_ml = round(parsed_amount * entry["range_ml"][1] * mod_factor, 2)
            exact_si = canonical_unit in ("ml", "litre") and mod_factor == 1.0
            return ConversionResult(
                value=ml,
                si_unit="ml",
                unit_kind="volume",
                canonical_unit=canonical_unit,
                modifier_factor=mod_factor,
                is_estimated=not exact_si,
                range_min=min_ml,
                range_max=max_ml,
                explanation=entry["explanation"],
            )

        if canonical_unit in self.countable_units:
            adjusted_count = round(parsed_amount * mod_factor, 2)
            return ConversionResult(
                value=adjusted_count,
                si_unit=canonical_unit,
                unit_kind="countable",
                canonical_unit=canonical_unit,
                modifier_factor=mod_factor,
                is_estimated=mod_factor != 1.0,
                explanation=self.countable_units[canonical_unit],
                note="Countable unit; multiply by ingredient piece weight in ingredients.json.",
            )

        return ConversionResult(
            value=None,
            si_unit=None,
            unit_kind="unknown",
            canonical_unit=canonical_unit,
            modifier_factor=mod_factor,
            is_estimated=True,
            note=f"Unrecognized unit '{unit}'.",
        )

    def convert_to_grams(
        self,
        ingredient: str,
        amount: AmountInput,
        unit: Optional[str],
        modifier: Optional[str] = None,
        category: Optional[str] = None,
    ) -> GramConversionResult:
        """Convert (ingredient, amount, unit) to grams by pulling density/piece weights from ingredients.json."""
        norm_ing = normalize_turkish(ingredient)
        si = self.convert(amount, unit, modifier=modifier)

        if si.unit_kind in ("vague", "unknown") or si.value is None:
            return GramConversionResult(
                ingredient=norm_ing,
                grams=None,
                si_value=si.value,
                si_unit=si.si_unit,
                method=si.unit_kind,
                density_used=None,
                is_estimated=True,
                note=si.note,
            )

        # 1. Direct mass already in grams
        if si.unit_kind == "mass":
            return GramConversionResult(
                ingredient=norm_ing,
                grams=si.value,
                si_value=si.value,
                si_unit="g",
                method="direct_mass",
                density_used=None,
                is_estimated=False,
                range_min_g=si.range_min,
                range_max_g=si.range_max,
            )

        ing_meta = self.ingredients.get(norm_ing, {})

        # 2. Volume (ml) -> multiply by density from ingredients.json (or category fallback)
        if si.unit_kind == "volume":
            density = ing_meta.get("density_g_per_ml")
            if density is not None:
                density_val = float(density)
                grams = round(si.value * density_val, 2)
                min_g = round(si.range_min * density_val, 2) if si.range_min is not None else None
                max_g = round(si.range_max * density_val, 2) if si.range_max is not None else None
                return GramConversionResult(
                    ingredient=norm_ing,
                    grams=grams,
                    si_value=si.value,
                    si_unit="ml",
                    method="volume_exact_density",
                    density_used=density_val,
                    is_estimated=si.is_estimated,
                    range_min_g=min_g,
                    range_max_g=max_g,
                )

            norm_cat = normalize_turkish(category) if category else None
            if norm_cat and norm_cat in self.category_densities:
                cat_density = self.category_densities[norm_cat]
                grams = round(si.value * cat_density, 2)
                min_g = round(si.range_min * cat_density, 2) if si.range_min is not None else None
                max_g = round(si.range_max * cat_density, 2) if si.range_max is not None else None
                return GramConversionResult(
                    ingredient=norm_ing,
                    grams=grams,
                    si_value=si.value,
                    si_unit="ml",
                    method="volume_category_density",
                    density_used=cat_density,
                    is_estimated=True,
                    range_min_g=min_g,
                    range_max_g=max_g,
                    note=f"Exact density missing for '{norm_ing}'; used category '{norm_cat}' density.",
                )

            return GramConversionResult(
                ingredient=norm_ing,
                grams=None,
                si_value=si.value,
                si_unit="ml",
                method="missing_density",
                density_used=None,
                is_estimated=True,
                note=f"No density_g_per_ml for '{norm_ing}' in ingredients.json; SI volume returned in si_value.",
            )

        # 3. Countable unit -> multiply by piece_weights_g from ingredients.json
        piece_weights = ing_meta.get("piece_weights_g", {})
        if isinstance(piece_weights, dict) and si.canonical_unit in piece_weights:
            unit_weight = float(piece_weights[si.canonical_unit])
            grams = round(si.value * unit_weight, 2)
            return GramConversionResult(
                ingredient=norm_ing,
                grams=grams,
                si_value=si.value,
                si_unit=si.si_unit,
                method="piece_weight",
                density_used=None,
                is_estimated=si.is_estimated,
            )

        return GramConversionResult(
            ingredient=norm_ing,
            grams=None,
            si_value=si.value,
            si_unit=si.si_unit,
            method="missing_piece_weight",
            density_used=None,
            is_estimated=True,
            note=f"No piece weight for ({norm_ing}, {si.canonical_unit}) in ingredients.json.",
        )
