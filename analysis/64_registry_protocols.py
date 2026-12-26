"""64 - programmatic implementation of the registry buffer rules: ACR Risk Tool v2.0 and Verra AFOLU NPR Tool v5.0.

Sec. 4.4 requires the buffer fraction the current protocols would set for the same projects; the two protocol documents are written here as functions taking the required assessments and returning the buffer fraction.

Files (../protocols/): ACR-Risk-Tool-v2.0-2024-11-19.pdf (v2.0, mandatory from 2024-11-19); Verra_Procedure_AFOLU_NPR_Tool_v5.0.pdf (v5.0, 2025-12-16); Verra_AFOLU_NPR_Calculation_Tool_v4.2.xlsx (the previous Excel tool; v5.0's "future climate amplification factor" only says "computed by a digital tool" without a formula, so the v4.2 table 3.1 algorithm is kept, see verra_climate_factor).

Structural difference (the part that matters): ACR buffer = 1 - Pi(1 - r_k), the r_k multiplied; Verra buffer = internal + external + natural summed, floor 12, ceiling 60 (above which a project fails). Both are per-project; ACR has only one term, the "diversification adjustment", related to between-project spread, and it only counts ecoregions, area and parcel count, not the spatial correlation of disturbance; Verra has no portfolio-level term at all."""
import math

PCT = 0.01


# ============================================================================
# ACR Risk Tool v2.0（2024-11）
# ============================================================================
# table 4: financial risk by credit rating (%)
ACR_CREDIT_RATING = {
    "Aaa": 3.000, "AAA": 3.000, "Aa1": 3.275, "AA+": 3.275, "Aa2": 3.550, "AA": 3.550,
    "Aa3": 3.825, "AA-": 3.825, "A1": 4.100, "A+": 4.100, "A2": 4.375, "A": 4.375,
    "A3": 4.650, "A-": 4.650, "Baa1": 4.925, "BBB+": 4.925, "Baa2": 5.200, "BBB": 5.200,
    "Baa3": 5.475, "BBB-": 5.475,
}
ACR_FIN_DEFAULT = 5.75          # Sec. 3.1 conservative default
ACR_FIN_LAND_TRUST = 3.5        # Sec. 3.1 accredited land trust
ACR_ILAT = {"US": 5.53, "CA": 3.39}   # footnote 10: ILAT risk score (2021-08 version)
# tables 5 / 7: WHP class to wildfire risk (%)
ACR_WHP_FOREST = {"very_low": 4, "low": 6, "moderate": 8, "high": 10, "very_high": 12,
                  "non_burnable": 0, "water": 0}
ACR_WHP_NONFOREST = {"very_low": 2, "low": 3, "moderate": 4, "high": 5, "very_high": 6,
                     "non_burnable": 0, "water": 0}
ACR_REGIONAL_FIRE = {"low": 5, "moderate": 7, "high": 11}        # table 6 (forestry outside the US)
# table 8: NFHL flood zone to hydrology risk (%)
ACR_NFHL = {"A_or_V": 5, "B_or_X_shaded": 1, "C_or_X_unshaded": 0}
ACR_FLOOD_TOLERANCE = {"OBL": 1.00, "FACW": 0.75, "FAC": 0.50, "FACU": 0.25, None: 0.0}


def acr_financial(option="default", credit_rating=None, business_score=None):
    """Sec. 3.1. option in default | rating | score | land_trust. Returns %."""
    if option == "default":
        return ACR_FIN_DEFAULT
    if option == "land_trust":
        return ACR_FIN_LAND_TRUST
    if option == "rating":
        return ACR_CREDIT_RATING[credit_rating]
    if option == "score":                        # eq. 1: (1 - score/100) 5.5% + 3%
        s = min(max(business_score, 0), 100)
        return (1 - s / 100) * 5.5 + 3.0
    raise ValueError(option)


def acr_social_political(avg_wgi):
    """Sec. 3.2 eq. 2: (1 - (WGI + 2.5)/5) 8%, WGI the five-year mean of six indicators, -2.5 to +2.5."""
    w = min(max(avg_wgi, -2.5), 2.5)
    return (1 - (w + 2.5) / 5) * 8.0


def acr_illegal_logging(ilat_score, financial_pct):
    """Sec. 3.3 eq. 3: ILAT/100 x financial risk x 0.5 (forestry only)."""
    return ilat_score / 100 * financial_pct * 0.5


def acr_wildfire(project_type="forest", in_us=True, whp_fractions=None, regional=None,
                 mitigation=False):
    """Sec. 3.4. whp_fractions: {WHP class: area share}, area-weighted within the project polygon (eq. 4).
    Forestry: base-risk floor 4%, less 25% with recent mitigation (eqs. 4, 5). Wetland: no floor; cropland,
    grassland, shrub: floor 2%; these three cannot use mitigation. Outside the US: forestry by table 6 regional classes;
    wetland default 2%, other non-forestry default 3%."""
    forest = project_type == "forest"
    if not in_us:
        if forest:
            base = ACR_REGIONAL_FIRE[regional]
        else:
            return 2.0 if project_type == "wetland" else 3.0
    else:
        table = ACR_WHP_FOREST if forest else ACR_WHP_NONFOREST
        tot = sum(whp_fractions.values())
        base = sum(table[k] * v for k, v in whp_fractions.items()) / tot
        if forest:
            base = max(base, 4.0)
        elif project_type != "wetland":
            base = max(base, 2.0)
        else:
            return base
    if not forest:
        return base
    return base * (1 - (0.25 if mitigation else 0.0))


def acr_biotic(in_us=True, nidrm_mean_pct=None, dead_wood_included=False, mitigation_adj=0.0):
    """Sec. 3.5 eqs. 6, 7 (forestry only).
    US: the area-weighted mean of NIDRM pct_tbaloss (percent basal-area loss over the next 15 years) within the project;
    halved when the standing-dead pool is included; the halved value floored at 4%; times (1 - mitigation and recent-mortality
    adjustment), capped at 25%. Outside the US: default 8%, halved with the standing-dead pool."""
    dw = 0.5 if dead_wood_included else 0.0
    if not in_us:
        return 8.0 * (1 - dw)
    base = max(nidrm_mean_pct * (1 - dw), 4.0)
    return base * (1 - min(mitigation_adj, 0.25))


def acr_hydrologic(project_type="forest", in_us=True, nfhl_fractions=None,
                   flood_tolerance=None, wetland_share=0.0):
    """Sec. 3.6. US: the NFHL flood-zone area-weighted share (table 8), reduced by the flood-tolerant-tree share of carbon stock;
    area without NFHL data counts 5% (forestry may self-attest lower; the conservative value is used).
    Outside the US: table 9; halvable with flood-tolerant trees. flood_tolerance: {class: carbon-stock share}."""
    if project_type not in ("forest", "wetland", "grassland"):
        return 0.0
    red = sum(ACR_FLOOD_TOLERANCE[k] * v for k, v in (flood_tolerance or {}).items())
    if not in_us:
        base = 5.0 if (project_type == "wetland" or wetland_share >= 0.60) else 0.0
        return base * (0.5 if red > 0 else 1.0)
    tot = sum(nfhl_fractions.values())
    base = sum(ACR_NFHL.get(k, 5) * v for k, v in nfhl_fractions.items()) / tot
    return base * (1 - red)


ACR_OTHER_NATURAL = 2.0                          # Sec. 3.7 default


def acr_conservation(commitment=None, area_share=1.0):
    """Sec. 3.8: legally binding protection commitment -2%, plus -3% with third-party annual monitoring; prorated by covered area."""
    adj = {None: 0.0, "legal": -2.0, "legal_monitored": -3.0}[commitment]
    return adj * area_share


def acr_diversified(aggregated, acres, parcels, eco_regions):
    """Sec. 3.9 eq. 8: only aggregated / PDA projects with area > 10,000 acres and > 5 non-contiguous parcels.
    Table 10: ecoregions 1/2/3 -> -1/-2/-3% (each ecoregion must hold >= 10% of the carbon stock);
    table 11: area 10-20k / 20-50k / >= 50k acres -> -0.5/-1.0/-1.5%;
    table 12: parcels 5-14 / 15-29 / >= 30 -> -0.5/-1.0/-1.5%."""
    if not (aggregated and acres > 10_000 and parcels > 5):
        return 0.0
    eco = -min(max(eco_regions, 1), 3) * 1.0
    area = -0.5 if acres < 20_000 else (-1.0 if acres < 50_000 else -1.5)
    par = -0.5 if parcels <= 14 else (-1.0 if parcels <= 29 else -1.5)
    return eco + area + par


def acr_buffer(p):
    """Sec. 4.1 eq. 9: buffer fraction = 100% - Pi(100% - r_k).
    p is a dict, keys below; missing entries take the protocol default or "not applicable". Return (buffer %, per-item detail).
    All projects: financial, social_political, wildfire, other_natural, conservation, diversified;
    forestry adds illegal_logging, biotic, hydrologic; wetland and grassland add hydrologic."""
    ptype = p.get("project_type", "forest")
    in_us = p.get("in_us", True)
    r = {}
    r["financial"] = acr_financial(**p.get("financial", {}))
    r["social_political"] = acr_social_political(p["avg_wgi"])
    if ptype == "forest":
        r["illegal_logging"] = acr_illegal_logging(p.get("ilat", ACR_ILAT["US"]), r["financial"])
    r["wildfire"] = acr_wildfire(ptype, in_us, **p.get("wildfire", {}))
    if ptype == "forest":
        r["biotic"] = acr_biotic(in_us, **p.get("biotic", {}))
    if ptype in ("forest", "wetland", "grassland"):
        r["hydrologic"] = acr_hydrologic(ptype, in_us, **p.get("hydrologic", {}))
    r["other_natural"] = ACR_OTHER_NATURAL
    r["conservation"] = acr_conservation(**p.get("conservation", {}))
    r["diversified"] = acr_diversified(**p.get("diversified", dict(aggregated=False, acres=0,
                                                                  parcels=0, eco_regions=1)))
    prod = math.prod(1 - v * PCT for v in r.values())
    return (1 - prod) * 100, r


# ============================================================================
# Verra AFOLU Non-Permanence Risk Tool v5.0（2025-12-16）
# ============================================================================
FAIL = "Risk Failed"
# table 10: historical natural-risk score; rows: significance (fraction of stock lost per event), columns: historical frequency
VERRA_SIGNIFICANCE = ["catastrophic", "devastating", "major", "minor", "insignificant"]
VERRA_LIKELIHOOD = ["lt10", "10to25", "25to50", "50to100", "ge100"]   # mean return interval (years)
VERRA_T10 = {
    "catastrophic": [FAIL, 30, 20, 5, 4],
    "devastating": [30, 20, 5, 4, 3],
    "major": [20, 5, 4, 3, 2],
    "minor": [5, 4, 3, 2, 1],
    "insignificant": [4, 3, 2, 1, 1],
}
VERRA_MITIGATION = {None: 1.0, "prevention": 0.5, "history": 0.5, "both": 0.25}
# table 13's SLR score matrix has the same values as table 10, columns the SLR impact levels 5 (high) ... 1 (negligible)
VERRA_SLR_ADAPT = {None: 1.0, "eba": 0.5, "planning": 0.5, "barriers": 0.6, "two_or_more": 0.25}


def verra_significance(loss_fraction, transient=False):
    """Single-event loss fraction of carbon stock to the significance class (table 10 rows); full recovery within 10 years is insignificant."""
    if transient or loss_fraction < 0.05:
        return "insignificant"
    if loss_fraction < 0.25:
        return "minor"
    if loss_fraction < 0.50:
        return "major"
    if loss_fraction < 0.70:
        return "devastating"
    return "catastrophic"


def verra_likelihood(return_period_years):
    """Mean return interval to the frequency class (table 10 columns). Sec. 2.4.2: by the average count over the last 100 years."""
    t = return_period_years
    if t < 10:
        return "lt10"
    if t < 25:
        return "10to25"
    if t < 50:
        return "25to50"
    if t < 100:
        return "50to100"
    return "ge100"


def verra_natural_score(significance, likelihood, mitigation=None):
    """Table 10 x the mitigation factor (Sec. 2.4.3). 'catastrophic' and once within ten years -> fail."""
    if significance is None:
        return 0.0
    s = VERRA_T10[significance][VERRA_LIKELIHOOD.index(likelihood)]
    return FAIL if s == FAIL else s * VERRA_MITIGATION[mitigation]


VERRA_CID_CONFIDENCE = {"high_increase": 1.0, "medium_increase": 0.75, "low": 0.5,
                        "medium_decrease": 0.75, "high_decrease": 1.0}


def verra_climate_factor(cid_regions, adaptive_criteria=0):
    """The future-climate amplification factor (Sec. 2.4.4, table 11's 1-1.4).
    v5.0 only says "computed by a digital tool"; here the v4.2 Excel "3.1 Future Climate Impact" formula is used:
    1 within each IPCC reference region, for each CID take impact level x direction-confidence weight (high 1, medium 0.75, low 0.5)
    2 average only the CIDs that are negative for the project with weighted score >= 2 (AVERAGEIFS(..., ">=2", "Negative"))
    3 weight by the project-area share of each reference region, giving the combined CID score
    4 combined >= 4 -> 1.4, >= 3 -> 1.3, >= 2 -> 1.2, >= 1 -> 1.1, else 1.0
    5 with at least 5 adaptation-capacity criteria met the amplification is reduced 40%: 1 + 0.6 (factor - 1)
    cid_regions: [(area share, [(impact level, confidence key, negative), ...]), ...]"""
    total = 0.0
    for share, cids in cid_regions:
        w = [lvl * VERRA_CID_CONFIDENCE[conf] for lvl, conf, neg in cids if neg]
        w = [x for x in w if x >= 2]
        total += share * (sum(w) / len(w) if w else 0.0)
    f = 1.4 if total >= 4 else 1.3 if total >= 3 else 1.2 if total >= 2 else 1.1 if total >= 1 else 1.0
    if adaptive_criteria >= 5 and f > 1:
        f = 1 + 0.6 * (f - 1)
    return f


def verra_natural(hazards, climate_factor=1.0, slr=None):
    """Sec. 2.4, table 11. hazards: [{name, significance, likelihood, mitigation, climate}].
    Return (natural-risk total or FAIL, detail). A total > 35 fails."""
    nr_c = nr_nc = 0.0
    det = {}
    for h in hazards:
        s = verra_natural_score(h["significance"], h["likelihood"], h.get("mitigation"))
        det[h["name"]] = s
        if s == FAIL:
            return FAIL, det
        if h.get("climate", h["name"] in ("fire", "pest", "weather")):
            nr_c += s
        else:
            nr_nc += s
    slr_score = 0.0
    if slr:
        lvl = {5: 0, 4: 1, 3: 2, 2: 3, 1: 4}[slr["impact_level"]]
        s = VERRA_T10[slr["significance"]][lvl]
        if s == FAIL:
            return FAIL, det
        slr_score = s * VERRA_SLR_ADAPT[slr.get("adaptation")]
    total = nr_c * climate_factor + nr_nc + slr_score
    det.update(NR_c=nr_c * climate_factor, NR_nc=nr_nc, SLR=slr_score)
    return (FAIL if total > 35 else max(total, 0.0)), det


def verra_internal(pm, fv, oc, pl):
    """Sec. 2.2, table 5: internal risk = PM + FV + OC + PL, each clipped to >= 0; > 35 fails.
    Each term comes from the tables 1-4 questions; this accepts the precomputed sub-scores (FAIL passes through).
    Table 4 project lifetime: no legal constraint 25 - lifetime/5; legal constraint 25 - lifetime/4; >= 100-year legal constraint 0."""
    parts = [pm, fv, oc, pl]
    if FAIL in parts:
        return FAIL
    t = sum(max(x, 0) for x in parts)
    return FAIL if t > 35 else t


def verra_project_longevity(years, legal=False, legal_100yr=False, registered_2024_on=True):
    if legal_100yr:
        return 0.0
    if years < (40 if registered_2024_on else 30):
        return FAIL
    return max(25 - years / (4 if legal else 5), 0.0)


def verra_external(lt, se, pc):
    """Sec. 2.3, table 9: external risk = LT + SE + PC; > 20 fails."""
    parts = [lt, se, pc]
    if FAIL in parts:
        return FAIL
    t = sum(max(x, 0) for x in parts)
    return FAIL if t > 20 else t


def verra_political(avg_wgi, ndc_mitigation=False):
    """Table 8: WGI < -0.79 -> 6, < -0.32 -> 4, < 0.19 -> 2, < 0.82 -> 1, else 0; NDC mitigation -2, floor 0."""
    s = 6 if avg_wgi < -0.79 else 4 if avg_wgi < -0.32 else 2 if avg_wgi < 0.19 else 1 if avg_wgi < 0.82 else 0
    return max(s - (2 if ndc_mitigation else 0), 0)


def verra_buffer(internal, external, natural):
    """Sec. 2.5, table 15: total = internal + external + natural, rounded up, floor 12, > 60 fails; the percentage is the buffer fraction."""
    if FAIL in (internal, external, natural):
        return FAIL
    t = math.ceil(round(internal + external + natural, 9))
    if t > 60:
        return FAIL
    return max(t, 12)
