# ar_utils.py
import re
from rapidfuzz import fuzz, process

# Basic Arabic normalization:
# - remove diacritics
# - unify forms of Alef/Ya/Ta marbuta
# - remove tatweel and punctuation
AR_DIAC = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
TATWEEL = "\u0640"
PUNCT = r"""!()-[]{};:'"\,<>./?@#$%^&*_~“”‘’،؛؟…"""

def normalize_ar(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = text.strip()
    t = AR_DIAC.sub("", t)
    t = t.replace(TATWEEL, "")
    # unify alef forms
    t = re.sub("[إأآا]", "ا", t)
    # unify yaa/alef maqsura
    t = re.sub("[ىی]", "ي", t)
    # unify ta marbuta
    t = t.replace("ة", "ه")
    # kill punctuation
    t = t.translate(str.maketrans("", "", PUNCT))
    # squash spaces
    t = re.sub(r"\s+", " ", t)
    return t

def best_city_or_region(query_norm: str, cities, regions):
    """Pick the most likely city/region mentioned in the query (if any)."""
    # rapidfuzz returns (match, score, idx)
    city_match = process.extractOne(query_norm, list(cities), scorer=fuzz.partial_ratio)
    region_match = process.extractOne(query_norm, list(regions), scorer=fuzz.partial_ratio)
    chosen_city = city_match[0] if city_match and city_match[1] >= 80 else None
    chosen_region = region_match[0] if region_match and region_match[1] >= 80 else None
    return chosen_city, chosen_region

def score_alert(query_norm: str, text_norm: str) -> float:
    """
    Fuzzy score (0..100) between normalized query and normalized alert text.
    """
    return max(
        fuzz.partial_ratio(query_norm, text_norm),
        fuzz.token_set_ratio(query_norm, text_norm),
    )
