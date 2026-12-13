import re
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from openpyxl.styles import Font, PatternFill
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="BOQ Rate Filler", page_icon="📋", layout="wide")

HERE = Path(__file__).parent
VAT = 0.15
FILL_FROM, CHECK_FROM = 90, 40          # Match %: 90+ fill the rate, 40-89 please check, below 40 not available
RATE_LIMIT = 2.0                        # a rate is OK between 0.5x and 2x of the expected rate
CITIES = ["Riyadh", "Jeddah", "Dammam", "Makkah", "Madinah"]
BUILDING_TYPES = ["Villa", "Residential", "Office", "Retail", "Hotel", "Mixed-use"]

# ---------------- Text cleaning (same as the notebook) ----------------
FILLER = [
    "supply, installation, testing and commissioning of", "supply and install", "supply & install",
    "supply and fix", "s&i", "complete with all accessories", "as per specifications",
    "as per drawings", "approved make or equal", "complete as required",
]
SAME_MEANING = {"core": "c", "watt": "w", "amp": "a", "pole": "p", "ways": "way",
                "galvanised": "galvanized", "fibre": "fiber"}


def clean_text(text):
    text = str(text).lower()
    for v in ["mm²", "sq.mm", "sqmm", "mm2"]:
        text = text.replace(v, " sqmm ")
    for phrase in FILLER:
        text = text.replace(phrase, " ")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", text)
    words = text.replace(" cx ", " c x ").split()
    return " ".join(SAME_MEANING.get(w, w) for w in words)


# ---------------- Learn everything from the library and the 400 past BOQs ----------------
@st.cache_resource
def load_engine():
    library = pd.read_csv(HERE / "rate_library.csv")
    boqs = pd.read_csv(HERE / "past_boqs.csv")
    boqs["clean"] = boqs["description"].apply(clean_text)

    # 1. Matching memory: library + every past BOQ line (letter pieces, TF-IDF)
    memory = pd.concat([
        pd.DataFrame({"text": library["description"].apply(clean_text), "code": library["item_code"]}),
        boqs[["clean", "item_code"]].rename(columns={"clean": "text", "item_code": "code"}),
    ]).drop_duplicates()
    letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    memory_vectors = letters.fit_transform(memory["text"])

    # 2. Price factor for every city and year (normal rates only)
    lib_rate = library.set_index("item_code")["rate"]
    normal = boqs[boqs["is_anomaly"] == 0].copy()
    normal["ratio"] = normal["rate"] / normal["item_code"].map(lib_rate)
    factor = normal.pivot_table(index="city", columns="year", values="ratio", aggfunc="mean")
    by_year = normal.groupby("year")["ratio"].mean()
    growth = (by_year.iloc[-1] / by_year.iloc[0]) ** (1 / (len(by_year) - 1)) - 1      # average yearly increase

    # 3. Which items each past BOQ has (for missing item suggestions)
    has = pd.crosstab(boqs["boq_id"], boqs["item_code"]).clip(upper=1).reindex(columns=library["item_code"], fill_value=0)
    return library, letters, memory_vectors, memory["code"].values, factor, growth, has.values


library, letters, memory_vectors, memory_codes, factor, growth, has_matrix = load_engine()
lib = library.set_index("item_code")
codes_all = library["item_code"].tolist()


def price_factor(city, year):
    last = factor.columns.max()
    if year in factor.columns:
        return factor.loc[city, year]
    return factor.loc[city, last] * (1 + growth) ** (year - last)


def status_of(pct):
    if pct >= FILL_FROM:
        return "Filled"
    if pct >= CHECK_FROM:
        return "Please check"
    return "Not available"


def rate_message(ratio):
    if 1 / RATE_LIMIT <= ratio <= RATE_LIMIT:
        return "OK"
    if ratio < 0.2:
        return "Too low - missing zero?"
    if ratio < 1:
        return "Too low"
    if ratio > 5:
        return "Too high - extra zero?"
    return "Too high"


def fill_boq(boq, city, year):
    """Match every line to the library, suggest a rate, and check the contractor's rate (if given)."""
    scores = letters.transform(boq["Description"].apply(clean_text)) @ memory_vectors.T
    best = np.asarray(scores.argmax(axis=1)).ravel()
    pct = np.round(np.asarray(scores.max(axis=1).todense()).ravel() * 100).astype(int)
    f = price_factor(city, year)

    out = boq.copy()
    out["Item code"] = memory_codes[best]
    out["Library item"] = out["Item code"].map(lib["description"])
    out["Library unit"] = out["Item code"].map(lib["unit"])
    out["Match %"] = pct
    out["Status"] = [status_of(p) for p in pct]
    out["Suggested rate"] = (out["Item code"].map(lib["rate"]) * f).round(0)
    not_found = out["Status"] == "Not available"
    for col in ["Item code", "Library item", "Library unit"]:
        out.loc[not_found, col] = None
    out.loc[not_found, "Suggested rate"] = np.nan
    out["Amount"] = out["Qty"] * out["Suggested rate"]
    if "Rate" in out.columns:
        ratio = out["Rate"] / out["Suggested rate"]
        out["Rate check"] = [rate_message(r) if pd.notna(r) else ("-" if pd.isna(q) else "Cannot check")
                             for r, q in zip(ratio, out["Rate"])]
    return out


def missing_items(codes_in_boq, k_similar=20, min_share=0.6, top_n=5):
    """Items that most of the 20 most similar past BOQs have, but this BOQ does not."""
    row = np.array([1 if c in codes_in_boq else 0 for c in codes_all])
    if row.sum() == 0:
        return pd.DataFrame(columns=["Item code", "Library item", "Similar past BOQs with it"])
    same = (has_matrix @ row) / np.sqrt(has_matrix.sum(axis=1) * row.sum())
    nearest = np.argsort(-same)[:k_similar]
    share = has_matrix[nearest].mean(axis=0)
    share[row == 1] = -1
    top = [i for i in np.argsort(-share)[:top_n] if share[i] >= min_share]
    return pd.DataFrame({"Item code": [codes_all[i] for i in top],
                         "Library item": [lib.loc[codes_all[i], "description"] for i in top],
                         "Similar past BOQs with it": [f"{share[i] * 100:.0f}%" for i in top]})


def read_boq(file):
    """Read an uploaded BOQ (Excel or CSV) and find the Description, Unit, Qty and Rate columns."""
    data = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
    names = {c: str(c).strip().lower() for c in data.columns}
    pick = {}
    for col, low in names.items():
        if "desc" in low and "Description" not in pick:
            pick["Description"] = col
        elif low in ("unit", "uom", "units") and "Unit" not in pick:
            pick["Unit"] = col
        elif low in ("qty", "quantity", "qty.", "quantities") and "Qty" not in pick:
            pick["Qty"] = col
        elif low in ("rate", "unit rate", "rate (sar)", "unit rate (sar)") and "Rate" not in pick:
            pick["Rate"] = col
    if "Description" not in pick:
        return None
    boq = data[list(pick.values())].rename(columns={v: k for k, v in pick.items()})
    boq = boq[boq["Description"].notna() & (boq["Description"].astype(str).str.strip() != "")].reset_index(drop=True)
    boq["Description"] = boq["Description"].astype(str)
    if "Unit" not in boq.columns:
        boq["Unit"] = ""
    boq["Qty"] = pd.to_numeric(boq["Qty"], errors="coerce").fillna(0) if "Qty" in boq.columns else 0
    if "Rate" in boq.columns:
        boq["Rate"] = pd.to_numeric(boq["Rate"], errors="coerce")
        if boq["Rate"].isna().all():
            boq = boq.drop(columns="Rate")
    return boq


@st.cache_data
def sample_boq():
    """Sample: a past hotel BOQ with the exit sign line left out, 2 rates spoiled (x10 and /10)
    and one item that is not in the library (chandelier)."""
    boqs = pd.read_csv(HERE / "past_boqs.csv")
    hotels = boqs[(boqs["building_type"] == "Hotel") & (boqs["is_anomaly"] == 0)]
    good = hotels.groupby("boq_id")["item_code"].apply(lambda s: {"LGT-05", "LGT-06"} <= set(s))
    one = hotels[(hotels["boq_id"] == good[good].index[0]) & (hotels["item_code"] != "LGT-06")]
    sample = one[["description", "unit", "qty", "rate"]].rename(
        columns={"description": "Description", "unit": "Unit", "qty": "Qty", "rate": "Rate"}).reset_index(drop=True)
    sample["Rate"] = sample["Rate"].astype(float)
    sample.loc[1, "Rate"] *= 10
    sample.loc[4, "Rate"] = round(sample.loc[4, "Rate"] / 10)
    extra = pd.DataFrame({"Description": ["Chandelier crystal 12 arms"], "Unit": ["No."], "Qty": [2], "Rate": [2500.0]})
    return pd.concat([sample, extra], ignore_index=True)


def make_excel(filled, summary, missing, info):
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        filled.to_excel(writer, sheet_name="Filled BOQ", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        missing.to_excel(writer, sheet_name="Possibly missing", index=False)
        info.to_excel(writer, sheet_name="Project", index=False)

        sheet = writer.sheets["Filled BOQ"]
        widths = {"Description": 60, "Library item": 45, "Status": 15, "Rate check": 26}
        orange = PatternFill("solid", fgColor="FFE5CC")
        for i, col in enumerate(filled.columns, start=1):
            letter = sheet.cell(row=1, column=i).column_letter
            sheet.column_dimensions[letter].width = widths.get(col, 14)
            sheet.cell(row=1, column=i).font = Font(bold=True)
            if col in ("Suggested rate", "Amount", "Rate", "Qty"):
                for row in sheet.iter_rows(min_row=2, min_col=i, max_col=i):
                    row[0].number_format = "#,##0"
        status_col = list(filled.columns).index("Status") + 1
        check_col = list(filled.columns).index("Rate check") + 1 if "Rate check" in filled.columns else None
        for r in range(2, len(filled) + 2):
            bad = sheet.cell(row=r, column=status_col).value != "Filled"
            if check_col:
                bad = bad or sheet.cell(row=r, column=check_col).value not in ("OK", "-")
            if bad:
                for c in range(1, len(filled.columns) + 1):
                    sheet.cell(row=r, column=c).fill = orange
        s = writer.sheets["Summary"]
        s.column_dimensions["A"].width = 28
        s.column_dimensions["B"].width = 18
        for row in s.iter_rows(min_row=2, min_col=2, max_col=2):
            row[0].number_format = "#,##0"
        for cell in s[len(summary) + 1]:
            cell.font = Font(bold=True)
        writer.sheets["Possibly missing"].column_dimensions["B"].width = 50
        writer.sheets["Possibly missing"].column_dimensions["C"].width = 24
        writer.sheets["Project"].column_dimensions["A"].width = 20
        writer.sheets["Project"].column_dimensions["B"].width = 24
    return buffer.getvalue()


# ---------------- Page ----------------
st.title("📋 BOQ Rate Filler (Electrical, KSA)")
st.write("Upload a BOQ. The app finds each line in the rate library, fills the rate for your city and year, "
         "checks the contractor's rates (if given) and suggests items that may be missing.")

with st.container(border=True):
    st.subheader("1. Project")
    c1, c2, c3 = st.columns(3)
    building_type = c1.selectbox("Building type", BUILDING_TYPES, index=4)
    city = c2.selectbox("City", CITIES)
    years = list(range(int(factor.columns.min()), int(factor.columns.max()) + 3))
    year = c3.selectbox("Year", years, index=years.index(int(factor.columns.max())))
    if year not in factor.columns:
        st.caption(f"{year} is after the past BOQs, so the rate is projected with the average yearly increase "
                   f"({growth * 100:.1f}% per year).")

    st.subheader("2. BOQ")
    c1, c2 = st.columns([2, 1])
    file = c1.file_uploader("Upload BOQ (Excel or CSV) with columns: Description, Unit, Qty, and Rate (optional)",
                            type=["xlsx", "xls", "csv"])
    c2.write("")
    c2.write("No file? Try the sample BOQ.")
    use_sample = c2.checkbox("Use the sample BOQ", value=file is None)
    template = BytesIO()
    sample_boq().to_excel(template, index=False)
    c2.download_button("Download sample BOQ (Excel)", template.getvalue(), file_name="sample_boq.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    c1, c2 = st.columns(2)
    discount = c1.number_input("Discount (%)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
    c2.metric("VAT", f"{VAT * 100:.0f}%")

if file is not None and not use_sample:
    boq = read_boq(file)
    if boq is None:
        st.error("No 'Description' column found. Please name the columns: Description, Unit, Qty, Rate.")
        st.stop()
elif use_sample:
    boq = sample_boq()
else:
    st.info("Upload a BOQ or tick 'Use the sample BOQ'.")
    st.stop()

filled = fill_boq(boq, city, year)

# ---------------- Results ----------------
st.header("Result")
n = len(filled)
n_fill = (filled["Status"] == "Filled").sum()
n_check = (filled["Status"] == "Please check").sum()
n_na = (filled["Status"] == "Not available").sum()
n_flag = (~filled["Rate check"].isin(["OK", "-", "Cannot check"])).sum() if "Rate check" in filled.columns else 0
c1, c2, c3, c4 = st.columns(4)
c1.metric("Lines filled", f"{n_fill} of {n}")
c2.metric("Please check (item)", n_check)
c3.metric("Not in library", n_na)
c4.metric("Contractor rates flagged", n_flag)

subtotal = filled["Amount"].sum()
after_discount = subtotal * (1 - discount / 100)
vat_amount = after_discount * VAT
grand_total = after_discount + vat_amount
summary = pd.DataFrame({
    "Item": ["Subtotal", f"Discount ({discount:g}%)", "After discount", f"VAT ({VAT * 100:.0f}%)", "Grand total"],
    "Amount (SAR)": [subtotal, -(subtotal - after_discount), after_discount, vat_amount, grand_total],
})

st.subheader("Filled BOQ")
show_cols = ["Description", "Unit", "Qty", "Item code", "Library item", "Match %", "Status", "Suggested rate", "Amount"]
if "Rate" in filled.columns:
    show_cols += ["Rate", "Rate check"]


def highlight(row):
    bad = row["Status"] != "Filled" or ("Rate check" in row and row["Rate check"] not in ("OK", "-"))
    return ["background-color: #ffe5cc" if bad else "" for _ in row]


st.dataframe(filled[show_cols].style.apply(highlight, axis=1).format(
    {"Qty": "{:,.0f}", "Suggested rate": "{:,.0f}", "Amount": "{:,.0f}", "Rate": "{:,.0f}"}, na_rep="-"),
    hide_index=True, width="stretch")
st.caption(f"Status: Filled = Match {FILL_FROM}% or more. Please check = Match {CHECK_FROM}–{FILL_FROM - 1}% "
           f"(confirm the item). Not available = item not in the library. Suggested rate = library rate x "
           f"price factor for {city} {year} ({price_factor(city, year):.2f}).")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Summary")
    st.dataframe(summary.style.format({"Amount (SAR)": "{:,.0f}"}), hide_index=True, width="stretch")
    if n_check or n_na:
        st.warning(f"The total includes only lines with a rate. {n_na} line(s) have no rate, "
                   f"and {n_check} line(s) should be checked.")
with c2:
    st.subheader("Possibly missing items")
    missing = missing_items(set(filled["Item code"].dropna()))
    if len(missing):
        st.dataframe(missing, hide_index=True, width="stretch")
        st.caption("Items that most of the 20 most similar past BOQs have, but this BOQ does not. "
                   "These are suggestions only.")
    else:
        st.success("No missing items found.")

if "Rate check" in filled.columns and n_flag:
    st.subheader("Contractor rates to look at")
    flags = filled[~filled["Rate check"].isin(["OK", "-", "Cannot check"])]
    st.dataframe(flags[["Description", "Qty", "Rate", "Suggested rate", "Rate check"]].style.format(
        {"Qty": "{:,.0f}", "Rate": "{:,.0f}", "Suggested rate": "{:,.0f}"}), hide_index=True, width="stretch")

info = pd.DataFrame({"Field": ["Building type", "City", "Year", "Discount (%)", "VAT (%)", "Price factor"],
                     "Value": [building_type, city, year, discount, VAT * 100, round(price_factor(city, year), 3)]})
st.download_button("Download filled BOQ (Excel)", data=make_excel(filled[show_cols], summary, missing, info),
                   file_name="filled_boq.xlsx", type="primary",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.caption("Rate library and past BOQs are synthetic (made for this learning project). On 100 unseen BOQs the item "
           "was found correctly for about 98% of lines (99.5% when Match is 90% or more), and every wrong rate was flagged.")
