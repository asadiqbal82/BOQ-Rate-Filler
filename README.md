# 📋 BOQ Rate Filler (Electrical, KSA)

**Upload an unpriced electrical BOQ and get every line priced in seconds: the app finds the matching item in a rate library, fills a city- and year-adjusted rate, flags suspicious contractor rates and suggests items that may be missing.**

🔗 **[Live App](https://boq-rate-filler-by-asad.streamlit.app/)**

---

## 📌 The Problem

Pricing an electrical BOQ is slow, repetitive work. Every consultant writes the same item differently:

| Consultant A | Consultant B |
|---|---|
| Cable XLPE/SWA 4Cx16mm2 - approved make or equal | 16 mm² 4 core copper armoured cable, complete with all accessories |

An estimator has to read each line, find the right item in the company's rate list, adjust the rate for the city and year, and check the contractor's rates for mistakes such as a missing zero. On a BOQ with hundreds of lines this takes hours, and errors are easy to miss.

This project asks: **Can text matching and simple statistics do this first pass automatically, and say clearly which lines still need a human?**

---

## 🗂️ Data

| Item | Details |
|---|---|
| Rate library | 91 standard electrical items (DBs, MCBs, cables, conduits, wiring points, lights, data, earthing) |
| Past BOQs | 400 priced BOQs, 19,790 lines |
| Building types | Villa, Residential, Office, Retail, Hotel, Mixed-use |
| Cities | Riyadh, Jeddah, Dammam, Makkah, Madinah |
| Years | 2024 to 2026 |
| Writing styles | 8 consultants, each describing items in its own way |

> ⚠️ **Note:** The data is **synthetic**. It was generated to look like real KSA electrical BOQs (different wording, units, typos, city and year price differences, and some deliberately wrong rates). The same pipeline should be rebuilt on a company's own rate library and past BOQs before practical use.

---

## ⚙️ How It Works

1. **Clean the text:** lowercase, unify units (mm², sq mm → sqmm), remove filler phrases ("approved make or equal"), split numbers from letters and map words with the same meaning.
2. **Match the item:** each line is turned into TF-IDF letter pieces (3 to 5 characters) and compared with the library and all past BOQ lines. The closest one gives the item code, and the similarity becomes the **Match %**.
3. **Decide what to trust:**

   | Match % | Status | What the app does |
   |---|---|---|
   | 90% or more | Filled | Fills the rate |
   | 40% to 89% | Please check | Suggests an item; a person must confirm |
   | Below 40% | Not available | Leaves the rate empty |

4. **Suggest the rate:** library rate × a **price factor** for the city and year, learnt from past BOQs. Years after the data are projected with the average yearly increase.
5. **Check contractor rates:** if the BOQ already has rates, any rate below **0.5×** or above **2×** the suggested rate is flagged (for example "Too high - extra zero?").
6. **Find missing items:** the BOQ is compared with the 20 most similar past BOQs; items that at least 60% of them contain, but this BOQ does not, are suggested.

---

## 📊 Results (100 unseen test BOQs)

| Task | Result |
|---|---|
| Item matched correctly | **97.8%** of lines |
| Item matched correctly when Match is 90% or more | **99.5%** |
| Rate error (library rate × price factor) | **6.0%** vs 7.1% for the library rate alone |
| Wrong rates caught | **91 of 91** (the false alarms came from wrong item matches) |
| Missing item found in the top 5 suggestions | **80.3%** vs 63.4% (most common items) and 76.5% (same building type) |

![Match bands](images/04_better_matching/04_match_bands.png)

![Rate error](images/05_suggest_rate/03_error.png)

![Wrong rate test](images/06_find_wrong_rates/03_test.png)

![Missing items test](images/07_missing_items/03_test.png)

---

## 🖥️ The App

The [Streamlit app](https://boq-rate-filler-by-asad.streamlit.app/) lets a user:
- Choose the **building type, city and year**
- **Upload a BOQ** (Excel or CSV). The header row is found automatically, even below title rows. Columns: Description, Unit, Qty and Rate (optional)
- Or tick **Use the sample BOQ** to try it at once
- See every line with its **item code, Match %, status, suggested rate and amount**. Lines that need attention are highlighted
- See a **summary** with discount, VAT 15% and grand total. "Please check" lines are added to the total only when the user ticks a box after confirming them
- See **flagged contractor rates** and **possibly missing items**
- **Download** the filled BOQ as **Excel** or **PDF**

### Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · scikit-learn (TF-IDF, cosine similarity) · Matplotlib · Streamlit · openpyxl · ReportLab · Google Colab · GitHub

## 📁 Project Structure

```
├── app.py               # Streamlit web app
├── rate_library.csv     # 91-item rate library (synthetic)
├── past_boqs.csv        # 400 past priced BOQs (synthetic)
├── requirements.txt     # Python dependencies
└── images/              # Charts from the notebook, one folder per section
    ├── 01_data_exploration/
    ├── 02_data_cleaning/
    ├── 03_tfidf_matching/
    ├── 04_better_matching/
    ├── 05_suggest_rate/
    ├── 06_find_wrong_rates/
    └── 07_missing_items/
```

---

## ⚠️ Limitations & Next Steps

- The data is synthetic; the next step is to rebuild the library and past BOQs from real company data.
- The app can only price items that are in the library. Specialist systems (fire alarm, CCTV, AV, KNX, decorative light fittings) come out as "Not available" until they are added.
- Matching works on letters, not meaning, so very different wording for the same item can get a low Match %.
- Future work: a larger library, matching by meaning (sentence embeddings), and letting the user correct a match so the app learns from it.

---

## 👤 About Me

**Asad Iqbal**, Mechanical Engineer (8+ years in project engineering across Pakistan, UAE and KSA), applying Machine Learning to construction and engineering problems.

💻 [GitHub](https://github.com/asadiqbal82) · 🏗️ [Project 1: Construction Delay Predictor](https://github.com/asadiqbal82/Construction-Project-Delay-Predictor) · ⚡ [Project 2: Electrical Cost Estimator](https://electrical-cost-estimator-by-asad.streamlit.app/)
