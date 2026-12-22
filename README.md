# Zippto Night Owl Analytics

**Decision:** *End free delivery immediately; keep Bengaluru & Mumbai at the ₹25 delivery fee; consolidate Gurugram & Hyderabad from 4 to 2 night dark stores.*

Independent, dual-engine verified analytics settling the CFO vs. Growth debate on Zippto's midnight–04:00 IST dark-store delivery pilot (Weeks 9–16: **28 September – 22 November 2026**). Every number in this repository, report, and dashboard is computed directly from the raw CSV/JSON inputs with **zero hardcoding** and cross-verified **300/300 assertions passing** across DuckDB SQL and vectorized Python (Pandas/NumPy/SciPy).

---

## Key Links

- **Executive PDF Report (Page 1 = Standalone 1-Page CFO Memo):** [`report/Zippto_Night_Owl_Report.pdf`](report/Zippto_Night_Owl_Report.pdf)
- **Live Interactive Dashboard Source:** [`app.py`](app.py) (Streamlit + Plotly + Read-Only DuckDB "Ask the Data" tab; ready for one-click Streamlit Community Cloud deployment)
- **Dual-Engine Pipelines:** [`sql/01_clean_pipeline.sql`](sql/01_clean_pipeline.sql) · [`sql/02_12_questions.sql`](sql/02_12_questions.sql) · [`src/pipeline.py`](src/pipeline.py) · [`src/analysis.py`](src/analysis.py)
- **Verification Suite:** [`tests/verify_benchmarks.py`](tests/verify_benchmarks.py) (`300 PASSED | 0 FAILED`)

---

## Executive Summary (Claim–Evidence Linked)

| Pillar | Verified Finding | Key Evidence & Statistical Test | Source |
| :--- | :--- | :--- | :--- |
| **1. Free Delivery Destroys Margin & Evaporated** | Waiving ₹25 slashes variable CM/order by **-39.89%** (₹61.99 → ₹37.26), requiring a **+66.4%** lift (**4.5×** realized +14.86%). | Total Day+Night CM/user: **-₹14.16 (-4.34%)**, 95% CI [-₹20.39, -₹7.93], *p* = 8.43e-06. Weekly lift decayed from **+36.57%** (Wk 9, *p* = 5.61e-17) to **-0.03%** (Wk 16, *p* = 0.994). | `sql/02_12_questions.sql` (Q6, Q12) · `src/analysis.py` (M4) |
| **2. Density Problem, Not Universal Failure** | Break-even at ₹25 fee = **37.1 orders/store-night** (61.7 at ₹0 fee). Bengaluru & Mumbai already make money at ₹25. | Control ₹25 fee: Bengaluru (45.0 ord/night) **+₹10.58/ord (+₹50,076)**; Mumbai (40.1) **+₹4.31/ord (+₹17,513)**; Gurugram (23.4) **-₹37.14/ord (-₹88,580)**; Hyderabad (22.6) **-₹38.24/ord (-₹92,000)**. | `src/analysis.py` (M2) · `Q7` |
| **3. Zero Daytime Habit Halo** | Despite **85.72%** raw night repeat rate (7,687 / 8,968 buyers), neither causal test detects daytime spillover. | Randomized ITT day orders/user: **3.4539 vs 3.4213** (+0.0326, *p* = 0.275, NS). DiD (Night Buyers vs Day-Only, Post − Pre): **-0.0530** (95% CI [-0.1141, +0.0081], *p* = 0.089, NS). | `src/analysis.py` (M4, Bonus #1) |
| **4. Projected Steady-State Turnaround** | Restoring ₹25 fee + consolidating Gurugram & Hyderabad (4 → 2 stores) turns every city profitable. | Night CM swings **+₹873,337 / 8 weeks** from **-₹631,513** actual to **+₹241,823** (+₹1.58M annualized) at steady-state **3,605.2 orders/wk** (95% PI [3,489.3, 3,721.0]). | `src/analysis.py` (M2, Bonus #2) |

---

## Visual Highlights

| Unit Economics Waterfall | City Viability & Break-Even |
| :---: | :---: |
| ![Margin Waterfall](outputs/charts/01_margin_waterfall.png) | ![City Breakeven](outputs/charts/02_city_breakeven.png) |
| **Weekly Novelty Decay (Wk 9–16)** | **Bonus #1 DiD & Bonus #2 Forecast** |
| ![Novelty Decay](outputs/charts/03_novelty_decay.png) | ![DiD and Forecast](outputs/charts/04_bonus_did_forecast.png) |

---

## Verified Summary of the 12 Business Questions (M3)

| # | Question | Verified Answer |
| :-: | :--- | :--- |
| Q1 | Delivered orders (all 16 weeks, cleaned) | **316,981** (Pre Wk 1–8: 143,255 · Post Wk 9–16: 173,726) |
| Q2 | Net GMV (GMV − refunds) by city since launch | **1. Bengaluru:** ₹32,123,771.74 · **2. Mumbai:** ₹29,164,027.49 · **3. Gurugram:** ₹17,017,372.66 · **4. Hyderabad:** ₹16,815,852.52 |
| Q3 | Share of orders since launch at night | **16.89%** (29,343 / 173,726) |
| Q4 | Average Order Value (GMV) since launch | Night **₹475.08** · Day **₹575.30** |
| Q5 | On-time % (`delivered_min <= promised_min`) | Night **80.31%** (23,566 / 29,343; **15-min SLA**) · Day **66.58%** (96,136 / 144,383; **10-min SLA**) |
| Q6 | Contribution Margin / order since launch | Night **-₹21.52** (total -₹631,513.43) · Day **+₹97.17** *(Full cash-refund sensitivity: Night -₹34.44 · Day +₹86.76)* |
| Q7 | City with most negative night CM / order | **Hyderabad (-₹52.14)** · Gurugram -₹50.65 · Mumbai -₹9.41 · Bengaluru -₹1.77 |
| Q8 | Night repeat rate (2+ among night buyers) | **85.72%** (7,687 / 8,968) |
| Q9 | Refund rate (refunded GMV / GMV) | Night **2.72%** · Day **1.81%** |
| Q10 | Duplicate order rows removed | **3,702** (1,133 exact full-row + 2,569 disguised across raw city / `source_system`) |
| Q11 | Raw rows with UTC timestamps (`...Z`) | **102,224** (100% `legacy_pos`) |
| Q12 | Night orders / assigned user & lift | Free Delivery **0.7467** (15,754 / 21,098) vs Control **0.6501** (13,589 / 20,902) → **+14.86%** (+0.0966) |

---

## Repository Structure

```text
zippto-night-owl/
├── data/
│   ├── cleaned_post.parquet          # Compact zstd parquet (~8.5 MB) for instant Streamlit Cloud boot
│   ├── orders.csv                    # Raw 340,249 rows (16 weeks)
│   ├── customers.csv                 # 42,000 customers
│   ├── stores.csv                    # 28 stores (16 night-enabled)
│   ├── riders.csv                    # 240 riders
│   ├── experiment_assignment.csv     # 42,000 randomized assignments (50/50)
│   ├── cost_rider_by_hour.csv        # Hourly rider cost (₹34–₹58/order)
│   └── cost_sheet.json               # 22% goods margin, ₹7 packaging, ₹2,300/store-night
├── sql/
│   ├── 01_clean_pipeline.sql         # DuckDB cleaning, normalization, dedup & enrichment views
│   └── 02_12_questions.sql           # Standalone verified SQL queries for Q1–Q12
├── src/
│   ├── pipeline.py                   # Vectorized Pandas/NumPy ETL + DuckDB runner
│   ├── analysis.py                   # M1–M4 + Bonus #1 & #2 statistical engine + chart generator
│   └── build_report.py               # Dynamic ReportLab PDF builder (8 pages; Page 1 = CFO Memo)
├── tests/
│   └── verify_benchmarks.py          # 300-assertion dual-engine parity & benchmark verification
├── outputs/
│   ├── metrics.json                  # Single source of truth consumed by report & dashboard
│   └── charts/                       # 4 high-DPI (300 DPI) executive PNG charts
├── report/
│   └── Zippto_Night_Owl_Report.pdf   # Executive report (M1–M7 + Bonus #1 & #2)
├── app.py                            # M5 + Bonus #3 Streamlit dashboard ("Ask the Data" tab)
└── requirements.txt
```

---

## Data Hygiene & 3 Naive-AI Failure Traps (M1 & M7)

1. **Disguised Duplicates (2,569 missed rows):** Naive `drop_duplicates()` catches only **1,133** exact raw duplicates; normalizing `city` + UTC→IST timestamps and deduplicating on `order_id` catches all **3,702** (1,022 differ on raw city, 775 on `source_system`/UTC, 772 on both).
2. **Invisible Trailing Whitespace (20,665 corrupted rows):** `'bengaluru '` (11,624) and `'hyderabad '` (9,041) silently map to `NaN` without `TRIM(LOWER(city))` prior to alias lookup.
3. **+6.0h Refund Timestamp Offset (2,816 swaps + 33 pre-launch leaks):** Refund rows (`<parent>-R`) are stamped exactly **+6.0h** after their parent order. Filtering refunds by their own timestamp misattributes **33** pre-launch refunds into launch and **2,816** post-launch Day/Night swaps (1,459 day→night; 1,357 night→day; 2,946 all-16w day→night).

---

## Reproduce End-to-End

```bash
pip install -r requirements.txt

# 1. Verify dual-engine parity (DuckDB SQL == Vectorized Python == Benchmarks: 300/300 PASS)
python tests/verify_benchmarks.py

# 2. Export cleaned_post.parquet, metrics.json, and 4 high-DPI charts
python -m src.analysis

# 3. Build the 8-page executive PDF report (Page 1 = standalone CFO Memo)
python src/build_report.py

# 4. Launch the interactive Streamlit dashboard locally (works without API keys)
streamlit run app.py
```

### Deploy `app.py` to Streamlit Community Cloud

1. Visit <https://share.streamlit.io> and sign in with GitHub (`PravarP11`).
2. Click **Create app** → choose repository **`PravarP11/zippto-night-owl`**, branch **`main`**, main file path **`app.py`**.
3. Click **Deploy** — the app boots directly from `data/cleaned_post.parquet` (~8.5 MB) with zero login required and works in incognito.
4. *(Optional)* In **Settings → Secrets**, add `GEMINI_API_KEY = "..."` to upgrade the **Ask the Data** tab from the built-in local keyword→SQL fallback to Gemini NL→SQL.
