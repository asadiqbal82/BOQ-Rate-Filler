import re
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.feature_extraction.text import TfidfVectorizer
from xml.sax.saxutils import escape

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
    if file.name.lower().endswith(".csv"):
        sheets = {"csv": pd.read_csv(file, header=None)}
    else:
        sheets = pd.read_excel(file, sheet_name=None, header=None)

    # The header row may not be the first row (title rows above it): find the row that has "Description"
    data = None
    for sheet in sheets.values():
        for r in range(min(len(sheet), 30)):
            if sheet.iloc[r].astype(str).str.lower().str.contains("desc").any():
                data = sheet.iloc[r + 1:].copy()
                data.columns = [str(c).strip() for c in sheet.iloc[r]]
                break
        if data is not None:
            break
    if data is None:
        return None

    pick = {}
    for col in data.columns:
        low = col.lower()
        if "desc" in low and "Description" not in pick:
            pick["Description"] = col
        elif ("unit" == low or "uom" in low or low.startswith("unit")) and "rate" not in low and "Unit" not in pick:
            pick["Unit"] = col
        elif ("qty" in low or "quant" in low) and "Qty" not in pick:
            pick["Qty"] = col
        elif "rate" in low and "amount" not in low and "Rate" not in pick:
            pick["Rate"] = col
    boq = data[list(pick.values())].rename(columns={v: k for k, v in pick.items()})
    boq = boq[boq["Description"].notna() & (boq["Description"].astype(str).str.strip() != "")]
    if "Qty" in boq.columns:                                    # rows with no quantity are section titles
        boq = boq[pd.to_numeric(boq["Qty"], errors="coerce").notna()]
    boq = boq.reset_index(drop=True)
    boq["Description"] = boq["Description"].astype(str).str.replace("\n", " ").str.strip()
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

    c1, c2, c3 = st.columns(3)
    discount = c1.number_input("Discount (%)", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
    c2.metric("VAT", f"{VAT * 100:.0f}%")
    include_check = c3.checkbox("Include 'Please check' lines in the total", value=False,
                                help="Tick this only after you have confirmed the items of the 'Please check' lines.")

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

if n_fill < n / 2:
    st.error(f"Only {n_fill} of {n} lines were found in the rate library with confidence. This BOQ has many items "
             "that the library does not cover (for example fire alarm, CCTV, AV or special light fittings). "
             "Add these items to the library to get rates for them.")

filled_total = filled.loc[filled["Status"] == "Filled", "Amount"].sum()
check_total = filled.loc[filled["Status"] == "Please check", "Amount"].sum()
subtotal = filled_total + (check_total if include_check else 0)
discount_amount = subtotal * discount / 100
after_discount = subtotal - discount_amount
vat_amount = after_discount * VAT
grand_total = after_discount + vat_amount
summary = pd.DataFrame({
    "Item": ["Filled lines", "Please check lines" + ("" if include_check else " (not included)"), "Subtotal",
             f"Discount ({discount:g}%)", "After discount", f"VAT ({VAT * 100:.0f}%)", "Grand total"],
    "Amount (SAR)": [filled_total, check_total, subtotal, -discount_amount if discount else 0.0,
                     after_discount, vat_amount, grand_total],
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
        st.warning(f"{n_na} line(s) have no rate (not in the library). {n_check} line(s) need checking"
                   + (" and are included in the total." if include_check else " and are NOT included in the total."))
with c2:
    st.subheader("Possibly missing items")
    enough = n_fill >= n / 2
    missing = missing_items(set(filled.loc[filled["Status"] == "Filled", "Item code"])) if enough else \
        pd.DataFrame(columns=["Item code", "Library item", "Similar past BOQs with it"])
    if not enough:
        st.info("Not shown: too few lines were found in the library to compare this BOQ with past BOQs.")
    elif len(missing):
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
def make_pdf(filled, summary, missing, info):
    """A4 landscape PDF: project details, summary, the filled BOQ and possibly missing items."""
    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("small", fontSize=7.5, leading=9)
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=12 * mm, title="Filled BOQ")
    header_style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b7c3")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    money = lambda v: "-" if pd.isna(v) else f"{v:,.0f}"

    story = [Paragraph("BOQ Rate Filler - Filled BOQ", styles["Title"])]
    project = ", ".join(f"{f}: {v}" for f, v in zip(info["Field"], info["Value"]))
    story += [Paragraph(escape(project), styles["BodyText"]), Spacer(1, 4 * mm)]

    # Summary
    rows = [["Item", "Amount (SAR)"]] + [[i, money(a)] for i, a in zip(summary["Item"], summary["Amount (SAR)"])]
    t = Table(rows, colWidths=[70 * mm, 35 * mm], hAlign="LEFT")
    t.setStyle(TableStyle(header_style + [("ALIGN", (1, 0), (1, -1), "RIGHT"),
                                          ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold")]))
    story += [Paragraph("Summary", styles["Heading2"]), t, Spacer(1, 4 * mm)]

    # Filled BOQ
    has_rate = "Rate" in filled.columns
    head = ["No.", "Description", "Unit", "Qty", "Item", "Library item", "Match", "Status", "Rate", "Amount"]
    widths = [9, 78, 12, 14, 15, 55, 13, 21, 17, 21]
    if has_rate:
        head += ["BOQ rate", "Rate check"]
        widths = [9, 62, 11, 13, 15, 45, 12, 20, 15, 19, 15, 27]
    rows = [head]
    orange = []
    for k, (_, r) in enumerate(filled.iterrows(), start=1):
        row = [str(k), Paragraph(escape(r["Description"]), small), "" if pd.isna(r["Unit"]) else str(r["Unit"]), money(r["Qty"]),
               r["Item code"] or "-", Paragraph(escape(r["Library item"] or "-"), small), f"{r['Match %']}%",
               r["Status"], money(r["Suggested rate"]), money(r["Amount"])]
        if has_rate:
            row += [money(r["Rate"]), Paragraph(escape(r["Rate check"]), small)]
        rows.append(row)
        if r["Status"] != "Filled" or (has_rate and r["Rate check"] not in ("OK", "-")):
            orange.append(("BACKGROUND", (0, k), (-1, k), colors.HexColor("#ffe5cc")))
    t = Table(rows, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle(header_style + orange + [("ALIGN", (3, 1), (3, -1), "RIGHT"),
                                                   ("ALIGN", (8, 1), (-1, -1), "RIGHT")]))
    story += [Paragraph("Filled BOQ", styles["Heading2"]),
              Paragraph("Orange lines need attention: the item must be checked, the item is not in the library, "
                        "or the contractor's rate looks wrong.", small), Spacer(1, 2 * mm), t]

    # Possibly missing items
    if len(missing):
        rows = [list(missing.columns)] + missing.astype(str).values.tolist()
        t = Table(rows, colWidths=[22 * mm, 90 * mm, 40 * mm], hAlign="LEFT")
        t.setStyle(TableStyle(header_style))
        story += [Spacer(1, 4 * mm), Paragraph("Possibly missing items (suggestions only)", styles["Heading2"]), t]

    def footer(canvas, doc_):
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.grey)
        canvas.drawString(12 * mm, 7 * mm, "Generated by BOQ Rate Filler (learning project, synthetic rate library)")
        canvas.drawRightString(landscape(A4)[0] - 12 * mm, 7 * mm, f"Page {doc_.page}")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


c1, c2, _ = st.columns([1, 1, 3])
c1.download_button("Download filled BOQ (Excel)", data=make_excel(filled[show_cols], summary, missing, info),
                   file_name="filled_boq.xlsx", type="primary", width="stretch",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
c2.download_button("Download filled BOQ (PDF)", data=make_pdf(filled[show_cols], summary, missing, info),
                   file_name="filled_boq.pdf", type="primary", width="stretch", mime="application/pdf")

st.caption("Rate library and past BOQs are synthetic (made for this learning project). On 100 unseen BOQs the item "
           "was found correctly for about 98% of lines (99.5% when Match is 90% or more), and every wrong rate was flagged.")
