from collections import Counter
import json
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.unit_converter import UnitConverter, normalize_turkish

DICT_DIR = PROJECT_ROOT / "data" / "dictionaries"
UNITS_JSON = DICT_DIR / "units.json"
INGREDIENTS_JSON = DICT_DIR / "ingredients.json"
REAL_DATASET = PROJECT_ROOT / "data" / "raw" / "recipes_groq_cleaned.json"


class TestUnitConverter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.converter = UnitConverter(UNITS_JSON, INGREDIENTS_JSON)

    def test_turkish_normalization(self) -> None:
        self.assertEqual(normalize_turkish("İRMİK  ve   IHLAMUR"), "irmik ve ıhlamur")

    def test_direct_mass_units(self) -> None:
        r1 = self.converter.convert(500, "gr")
        self.assertEqual((r1.value, r1.si_unit, r1.unit_kind, r1.is_estimated), (500.0, "g", "mass", False))

        r2 = self.converter.convert(0.5, "kilo")
        self.assertEqual((r2.value, r2.si_unit, r2.unit_kind), (500.0, "g", "mass"))

        r3 = self.converter.convert(250, "mg")
        self.assertEqual((r3.value, r3.si_unit), (0.25, "g"))

    def test_turkish_volume_idioms(self) -> None:
        r_cup = self.converter.convert(1.5, "su bardağı")
        self.assertEqual((r_cup.value, r_cup.si_unit, r_cup.unit_kind), (300.0, "ml", "volume"))

        r_pinch = self.converter.convert(1, "çimdik")
        self.assertEqual((r_pinch.value, r_pinch.si_unit), (0.4, "ml"))

        r_fiske = self.converter.convert(2, "fiske")
        self.assertEqual((r_fiske.value, r_fiske.canonical_unit), (0.8, "çimdik"))

        r_tutam = self.converter.convert(1, "tutam")
        self.assertEqual((r_tutam.value, r_tutam.si_unit), (0.6, "ml"))

        r_ladle = self.converter.convert(2, "kepçe")
        self.assertEqual((r_ladle.value, r_ladle.si_unit), (200.0, "ml"))

        r_finger = self.converter.convert(1, "su bardağından 2 parmak az")
        self.assertEqual((r_finger.value, r_finger.si_unit), (150.0, "ml"))

    def test_modifiers_explicit_and_embedded(self) -> None:
        r1 = self.converter.convert(2, "yemek kaşığı", modifier="tepeleme")
        self.assertEqual((r1.value, r1.si_unit, r1.modifier_factor), (33.75, "ml", 1.35))

        r2 = self.converter.convert(1, "tepeleme yemek kaşığı")
        self.assertEqual((r2.value, r2.si_unit, r2.modifier_factor), (16.88, "ml", 1.35))

        r3 = self.converter.convert(1, "silme tatlı kaşığı")
        self.assertEqual((r3.value, r3.si_unit, r3.modifier_factor), (4.25, "ml", 0.85))

        r4 = self.converter.convert(1, "yemek kaşığı dolusu")
        self.assertEqual((r4.value, r4.si_unit, r4.modifier_factor), (16.25, "ml", 1.3))

    def test_aliases_typos_and_ascii_folding(self) -> None:
        self.assertEqual(self.converter.convert(2, "yk").value, 25.0)
        self.assertEqual(self.converter.convert(1, "yemek kasigi").value, 12.5)
        self.assertEqual(self.converter.convert(1, "SU BARDAGI").value, 200.0)
        self.assertEqual(self.converter.convert(1, "çay bardagi").value, 100.0)
        self.assertEqual(self.converter.convert(1, "tatl kaşığı").value, 5.0)
        self.assertEqual(self.converter.convert(3, "dış").canonical_unit, "diş")
        self.assertEqual(self.converter.convert(2, "ad").canonical_unit, "adet")

    def test_amount_parsing_variants(self) -> None:
        self.assertEqual(self.converter.convert("1/2", "su bardağı").value, 100.0)
        self.assertEqual(self.converter.convert("1,5", "yemek kaşığı").value, 18.75)
        self.assertEqual(self.converter.convert("yarım", "çay bardağı").value, 50.0)
        self.assertEqual(self.converter.convert("bir buçuk", "su bardağı").value, 300.0)
        self.assertEqual(self.converter.convert("1 1/2", "tatlı kaşığı").value, 7.5)

    def test_countable_and_size_only_units(self) -> None:
        r1 = self.converter.convert(3, "diş")
        self.assertEqual((r1.value, r1.si_unit, r1.unit_kind), (3.0, "diş", "countable"))

        r2 = self.converter.convert(2, "orta boy")
        self.assertEqual((r2.value, r2.si_unit, r2.unit_kind), (2.0, "adet", "countable"))

        r3 = self.converter.convert(2, "büyük boy")
        self.assertEqual((r3.value, r3.si_unit, r3.modifier_factor), (2.6, "adet", 1.3))

        r4 = self.converter.convert(1, "avuç")
        self.assertEqual((r4.value, r4.si_unit, r4.unit_kind), (1.0, "avuç", "countable"))

    def test_parenthetical_and_compound_units(self) -> None:
        r1 = self.converter.convert(1, "paket (200 ml)")
        self.assertEqual((r1.value, r1.si_unit, r1.unit_kind), (200.0, "ml", "volume"))

        r2 = self.converter.convert(2, "paket (80 gr)")
        self.assertEqual((r2.value, r2.si_unit, r2.unit_kind), (160.0, "g", "mass"))

        r3 = self.converter.convert(1, "su bardağı + 2 yemek kaşığı")
        self.assertEqual((r3.value, r3.si_unit, r3.unit_kind), (225.0, "ml", "volume"))

    def test_vague_and_unknown_units(self) -> None:
        r1 = self.converter.convert(None, "göz kararı")
        self.assertEqual((r1.value, r1.unit_kind, r1.is_estimated), (None, "vague", True))

        r2 = self.converter.convert(None, None)
        self.assertEqual((r2.value, r2.unit_kind), (None, "vague"))

        r3 = self.converter.convert(1, "uzay gemisi")
        self.assertEqual((r3.value, r3.unit_kind), (None, "unknown"))

    def test_negative_amount_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.converter.convert(-1, "su bardağı")

    def test_convert_to_grams_with_empty_ingredients_and_category_fallback(self) -> None:
        r_missing = self.converter.convert_to_grams("un", 1, "su bardağı")
        self.assertIsNone(r_missing.grams)
        self.assertEqual((r_missing.si_value, r_missing.si_unit, r_missing.method), (200.0, "ml", "missing_density"))

        r_cat = self.converter.convert_to_grams("tarçın", 1, "tatlı kaşığı", category="spice_powder")
        self.assertEqual((r_cat.grams, r_cat.method, r_cat.density_used), (2.4, "volume_category_density", 0.48))

        r_mass = self.converter.convert_to_grams("kıyma", 500, "gr")
        self.assertEqual((r_mass.grams, r_mass.method), (500.0, "direct_mass"))

    def test_convert_to_grams_when_ingredients_populated(self) -> None:
        conv = UnitConverter(UNITS_JSON, INGREDIENTS_JSON)
        conv.ingredients = {
            "un": {"density_g_per_ml": 0.58},
            "bal": {"density_g_per_ml": 1.42},
            "yumurta": {"density_g_per_ml": None, "piece_weights_g": {"adet": 55.0}},
        }
        r_flour = conv.convert_to_grams("un", 1, "su bardağı")
        self.assertEqual((r_flour.grams, r_flour.method, r_flour.density_used), (116.0, "volume_exact_density", 0.58))

        r_honey = conv.convert_to_grams("bal", 1, "su bardağı")
        self.assertEqual((r_honey.grams, r_honey.method), (284.0, "volume_exact_density"))

        r_egg = conv.convert_to_grams("yumurta", 2, "adet")
        self.assertEqual((r_egg.grams, r_egg.method), (110.0, "piece_weight"))

    def test_real_dataset_coverage(self) -> None:
        """Validate engine coverage across all 29,816 real rows in recipes_groq_cleaned.json."""
        if not REAL_DATASET.exists():
            self.skipTest("Real dataset not available locally.")

        with open(REAL_DATASET, "r", encoding="utf-8") as file:
            recipes = json.load(file)

        kinds = Counter()
        total = 0
        for recipe in recipes:
            for item in recipe.get("malzemeler") or []:
                total += 1
                res = self.converter.convert(item.get("miktar"), item.get("birim"))
                kinds[res.unit_kind] += 1

        known_ratio = (total - kinds["unknown"]) / total
        self.assertGreater(known_ratio, 0.99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
