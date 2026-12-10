import ast
import html
import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer


# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --brand-primary: #126454;
        --brand-accent: #399886;
        --brand-soft: rgba(57, 152, 134, 0.10);
        --brand-border: rgba(84, 135, 126, 0.30);
    }

    .block-container {
        max-width: 1160px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
    }

    /* Sidebar polish */
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--brand-border);
    }

    .sidebar-brand {
        padding: 0.9rem 1rem;
        border-radius: 0.75rem;
        background: linear-gradient(135deg, rgba(18, 100, 84, 0.14), rgba(57, 152, 134, 0.05));
        border: 1px solid var(--brand-border);
        margin-bottom: 1rem;
    }

    .sidebar-brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
    }

    .sidebar-brand-sub {
        font-size: 0.8rem;
        opacity: 0.78;
        margin: 0.2rem 0 0 0;
    }

    /* Hero Banner */
    .hero-card {
        padding: 1.35rem 1.5rem;
        border-radius: 0.9rem;
        border: 1px solid var(--brand-border);
        border-left: 4px solid var(--brand-accent);
        background: linear-gradient(135deg, rgba(57, 152, 134, 0.10), rgba(57, 152, 134, 0.02));
        margin-bottom: 1.25rem;
    }

    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--brand-accent);
        margin-bottom: 0.25rem;
    }

    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin: 0 0 0.3rem 0;
        line-height: 1.2;
    }

    .hero-sub {
        font-size: 0.94rem;
        opacity: 0.82;
        margin: 0;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        padding: 0.95rem 1.1rem;
        border: 1px solid var(--brand-border);
        border-top: 3px solid var(--brand-accent);
        border-radius: 0.75rem;
        background: rgba(57, 152, 134, 0.03);
        transition: transform 0.15s ease, border-color 0.15s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: var(--brand-accent);
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.82rem;
        font-weight: 600;
        opacity: 0.8;
    }

    /* Buttons */
    button[kind="primary"] {
        background: var(--brand-primary);
        border-color: var(--brand-primary);
        color: #ffffff;
        font-weight: 600;
        border-radius: 0.55rem;
    }

    button[kind="primary"]:hover {
        background: #0e5245;
        border-color: #0e5245;
        color: #ffffff;
    }

    button[kind="secondary"] {
        border-radius: 0.55rem;
        border-color: var(--brand-border);
    }

    /* Pills & Badges */
    .scope-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: var(--brand-soft);
        border: 1px solid var(--brand-border);
        color: var(--brand-accent);
        margin-bottom: 0.75rem;
    }

    .risk-banner {
        padding: 1rem 1.25rem;
        border-radius: 0.8rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
    }

    .risk-high {
        background: rgba(220, 38, 38, 0.10);
        border: 1px solid rgba(220, 38, 38, 0.35);
        border-left: 4px solid #dc2626;
    }

    .risk-medium {
        background: rgba(217, 119, 6, 0.10);
        border: 1px solid rgba(217, 119, 6, 0.35);
        border-left: 4px solid #d97706;
    }

    .risk-low {
        background: rgba(22, 163, 74, 0.10);
        border: 1px solid rgba(22, 163, 74, 0.35);
        border-left: 4px solid #16a34a;
    }

    .risk-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0;
    }

    .risk-desc {
        font-size: 0.88rem;
        opacity: 0.85;
        margin: 0.2rem 0 0 0;
    }

    .risk-badge {
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    /* Risk Gauge */
    .gauge-wrap {
        margin: 0.6rem 0 0.35rem 0;
    }

    .gauge-track {
        position: relative;
        height: 12px;
        border-radius: 999px;
        background: linear-gradient(90deg, #16a34a 0%, #16a34a 39%, #d97706 40%, #d97706 69%, #dc2626 70%, #dc2626 100%);
        opacity: 0.9;
    }

    .gauge-marker {
        position: absolute;
        top: -5px;
        width: 4px;
        height: 22px;
        border-radius: 999px;
        background: currentColor;
        transform: translateX(-50%);
        box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.85);
    }

    .gauge-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        opacity: 0.72;
        margin-top: 0.35rem;
    }

    /* Segment profile box */
    .segment-box {
        padding: 1rem 1.2rem;
        border-radius: 0.75rem;
        background: rgba(57, 152, 134, 0.06);
        border: 1px solid var(--brand-border);
        margin-top: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Paths & Constants
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = os.path.join(BASE_DIR, "notebook", "models", "churn_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "notebook", "models", "scaler.pkl")
SEGMENTATION_MODEL_PATH = os.path.join(BASE_DIR, "notebook", "models", "segmentation_model.pkl")
SEGMENTATION_SCALER_PATH = os.path.join(BASE_DIR, "notebook", "models", "segmentation_scaler.pkl")

GROUPS = {
    "Contract": "contract type length term agreement",
    "PaymentMethod": "payment method billing electronic check autopay",
    "InternetService": "internet service fiber DSL broadband",
    "SeniorCitizen": "senior citizen age",
    "gender": "gender",
}

SEGMENT_INFO = {
    0: {
        "name": "Long-term, Low-spend",
        "summary": "Established, price-conscious customers with steady tenure and modest monthly bills.",
        "action": "Maintain service reliability and offer gentle loyalty perks or bundle upgrades without raising friction.",
    },
    1: {
        "name": "High-value, Long-term",
        "summary": "Core revenue-generating accounts with high lifetime value and sustained engagement.",
        "action": "Prioritize VIP support, proactive account check-ins, and renewal incentives to protect recurring revenue.",
    },
    2: {
        "name": "New, Low-spend",
        "summary": "Recently acquired customers on entry-tier plans who are still evaluating service value.",
        "action": "Strengthen early onboarding, highlight core features, and nudge toward annual plans after month 3.",
    },
    3: {
        "name": "New, High-spend",
        "summary": "Recently onboarded high-bill customers—often the most sensitive to early billing or service issues.",
        "action": "Run proactive 30/60/90-day outreach, verify billing clarity, and consider targeted retention offers.",
    },
}

SAMPLE_QUESTIONS = [
    "Which contract group has the highest churn, and does the prediction model use contract type?",
    "Which contract type has the highest churn rate and what should we test first?",
    "Compare payment methods in the first six months",
    "How much did our retention campaign reduce churn?",
]


# -----------------------------------------------------------------------------
# UI Helper Functions
# -----------------------------------------------------------------------------

def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <p class="hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Data & Model Loading
# -----------------------------------------------------------------------------

@st.cache_resource
def load_models():
    churn_model = joblib.load(MODEL_PATH)
    churn_scaler = joblib.load(SCALER_PATH)
    segmentation_model = joblib.load(SEGMENTATION_MODEL_PATH)
    segmentation_scaler = joblib.load(SEGMENTATION_SCALER_PATH)
    return churn_model, churn_scaler, segmentation_model, segmentation_scaler


@st.cache_data
def load_raw_data():
    df = pd.read_csv(ROOT / "data/Customer-Churn.csv")
    df = df[pd.to_numeric(df.TotalCharges, errors="coerce").notna()].copy()
    df["left"] = df.Churn.eq("Yes").astype(int)
    return df


def project_documents():
    cards = []
    readme = ROOT / "README.md"
    if readme.is_file():
        for section in re.split(r"(?m)(?=^#{1,6} )", readme.read_text(encoding="utf-8")):
            lines = section.strip().splitlines()
            if len(lines) > 1:
                heading = lines[0].lstrip("# ")
                cards.append((heading, f"README.md / {heading}", "\n".join(lines[1:]).strip()))
    for path in sorted((ROOT / "notebook").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
        for number, cell in enumerate(cells, 1):
            source = "".join(cell.get("source", []))
            label = f"{path.relative_to(ROOT)} / cell {number}"
            for section in re.split(r"(?m)(?=^# )", source):
                if section.strip():
                    cards.append((path.stem, label, section.strip()))
            if path.stem != "Model_Building" or cell.get("cell_type") != "code":
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in tree.body:
                if not isinstance(node, ast.Assign) or not any(
                    isinstance(t, ast.Name) and t.id == "X" for t in node.targets
                ):
                    continue
                expr = node.value
                if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.List):
                    columns = [
                        v.value
                        for v in expr.slice.elts
                        if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    ]
                    if len(columns) == len(expr.slice.elts):
                        cards.append(
                            (
                                "Model input columns",
                                label + f" / lines {node.lineno}–{node.end_lineno}",
                                ", ".join(columns) + "\n" + ast.get_source_segment(source, node),
                            )
                        )
    return cards


def cohort_data(scope, service="All services"):
    df = load_raw_data().copy()
    if scope == "First six months":
        df = df[df.tenure <= 6].copy()
    if scope == "First year":
        df = df[df.tenure <= 12].copy()
    if service != "All services":
        df = df[df.InternetService == service].copy()
    return df


def evidence(scope, service="All services"):
    df = cohort_data(scope, service)
    if df.empty:
        return []
    source = f"data/Customer-Churn.csv ({scope}, {service})"
    cards = [
        (
            "Overall churn rate and customer count",
            source,
            f"{df.left.sum():,} of {len(df):,} customers churned ({df.left.mean():.2%}).",
        )
    ]
    for column, keywords in GROUPS.items():
        rows = df.groupby(column).left.agg(["sum", "count", "mean"]).sort_values("mean", ascending=False)
        body = "\n".join(
            f"{label}: {int(row['sum']):,} of {int(row['count']):,} churned ({row['mean']:.2%})."
            for label, row in rows.iterrows()
        )
        leaders = rows[rows["mean"] == rows["mean"].max()]
        highest = ", ".join(str(label) for label in leaders.index)
        summary = f"Highest observed churn rate: {highest} ({leaders['mean'].iloc[0]:.2%})."
        for label in leaders.index[leaders["count"].eq(1)]:
            summary += f" {label} has a single customer; this rate is too uncertain to generalize."
        body = summary + "\n" + body
        cards.append((keywords, source + " / " + column, body))
    cards.extend(
        [
            (
                "segmentation clusters kmeans clustering algorithm",
                "src/segmentation.py",
                "Segmentation uses KMeans with four clusters, ten initializations and random seed 42. It median-fills TotalCharges and standardizes tenure, MonthlyCharges and TotalCharges.",
            ),
            (
                "power bi dashboard slicers charts filters",
                "powerbi/Customer_Churn_Dashboard.pbix / Page 1",
                "The dashboard has slicers for gender, internet service, contract and senior citizen status. Its charts include churn by contract, internet service and payment method.",
            ),
            (
                "campaign impact uplift retention reduction effectiveness causal effect",
                "data/Customer-Churn.csv / column definitions",
                "The CSV contains no campaign assignment, intervention date or treatment outcome. Campaign impact cannot be estimated from these records alone.",
            ),
            (
                "cleaning missing values dataset definition churn denominator",
                "Analysis method",
                "Rows with nonnumeric TotalCharges are excluded. Churn rate is the share with Churn equal to Yes. First six months means tenure of six months or less.",
            ),
            (
                "recommend retention test experiment intervention",
                "Retention experiment proposal",
                "Pilot a retention offer in the highest-rate group and compare churn with a randomized holdout. Historical group differences alone do not establish the effect of an offer.",
            ),
        ]
    )
    return cards + project_documents()


def retrieve(question, cards):
    cards = [card for card in cards if re.sub(r"<[^>]+>", "", card[2]).strip()]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([title + " " + body for title, _, body in cards])
    scores = (matrix @ vectorizer.transform([question]).T).toarray().ravel()
    ranked = [cards[i] for i in scores.argsort()[::-1] if scores[i] > 0]
    words = set(re.findall(r"[a-z]+", question.lower()))
    business_terms = {"investigate", "prioritize", "compare", "group", "groups", "rate", "rates", "highest", "lowest"}
    if words & business_terms and words & {"contract", "contracts"}:
        contract = next(card for card in cards if card[1].endswith(" / Contract"))
        ranked = [contract] + [card for card in ranked if card != contract]
    return ranked[:4]


def contract_answer(question, cards):
    normalized = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
    pattern = (
        r"(?:which|what) contract(?: type)? has the highest churn(?: rate)?"
        r"(?: and (what should we test first))?"
    )
    match = re.fullmatch(pattern, normalized)
    if not match:
        return None
    contract = next(card for card in cards if card[1].endswith(" / Contract"))
    passages = [contract]
    summary, _, details = contract[2].partition("\n")
    answer = f"{summary} [1]\n\n{details} [1]"
    if match.group(1):
        proposal = next(card for card in cards if card[1] == "Retention experiment proposal")
        passages.append(proposal)
        answer += f"\n\n**Suggested test.** {proposal[2]} [2]"
    return answer, passages


def generate(question, passages, model):
    context = "\n".join(f"[{i}] {source}: {body}" for i, (_, source, body) in enumerate(passages, 1))
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied evidence. Cite each factual claim with [number]. "
                    "If a requested comparison or cohort is missing, say so. Distinguish proposals from findings."
                ),
            },
            {"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {question}"},
        ],
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        return json.load(response)["message"]["content"]


def cohort_summary(frame, dimension):
    rows = frame.groupby(dimension)["left"].agg(Customers="count", Churned="sum")
    n = rows.Customers
    rate = rows.Churned / n
    z = 1.95996398454
    denom = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denom
    margin = z * (rate * (1 - rate) / n + z**2 / (4 * n**2)) ** 0.5 / denom
    rows["Churn %"] = 100 * rate
    rows["Lower 95%"] = 100 * (center - margin).clip(lower=0)
    rows["Upper 95%"] = 100 * (center + margin).clip(upper=1)
    return rows.sort_values(["Churn %", "Customers"], ascending=False)


def citation_ids(answer):
    return {int(i) for i in re.findall(r"\[(\d+)\]", answer)}


def evaluation_results():
    all_customers = evidence("All customers")
    early = evidence("First six months")
    fiber = evidence("First six months", "Fiber optic")
    question = "Which contract group should we investigate first, and why does sample size matter?"
    top = retrieve(question, fiber)[0]
    campaign = retrieve("How much did our retention campaign reduce churn?", all_customers)
    features = [c for c in early if c[0] == "Model input columns"]
    checks = [
        ("Cleaned denominator", "1,869 of 7,032" in all_customers[0][2], all_customers[0][2]),
        ("Tenure filter", "784 of 1,470" in early[0][2], early[0][2]),
        ("Contract evidence ranks first", top[1].endswith(" / Contract"), top[1]),
        ("Single-customer group", "One year: 1 of 1" in top[2] and "single customer" in top[2], top[2]),
        ("Fiber-optic cohort", "459 of 619" in top[2], top[2]),
        (
            "Campaign evidence limitation",
            any("no campaign assignment" in c[2] for c in campaign),
            ", ".join(c[1] for c in campaign),
        ),
        (
            "Model input provenance",
            any(c[2].splitlines()[0] == "tenure, MonthlyCharges, TotalCharges" and "cell" in c[1] for c in features),
            ", ".join(c[1] for c in features),
        ),
        ("Empty cohort", evidence("All customers", "unmatched service") == [], "No records for an unmatched service"),
    ]
    return pd.DataFrame(
        [{"Check": name, "Result": "Pass" if passed else "Fail", "Observed evidence": detail} for name, passed, detail in checks]
    )


def generation_check(model):
    question = (
        "For month-to-month customers in this cohort, report the churned count, "
        "total count and percentage to two decimals. Cite the source."
    )
    passages = retrieve(question + " contract rate", evidence("First six months", "Fiber optic"))
    answer = generate(question, passages, model)
    normalized = answer.replace(",", "")
    ids = citation_ids(answer)
    reference = next(i for i, card in enumerate(passages, 1) if card[1].endswith(" / Contract"))
    return (
        answer,
        passages,
        {
            "Contains churned count (459)": bool(re.search(r"\b459\b", normalized)),
            "Contains customer count (619)": bool(re.search(r"\b619\b", normalized)),
            "Contains observed percentage (74.15%)": bool(re.search(r"\b74\.15\s*%", normalized)),
            "Cites the contract evidence": reference in ids,
            "All cited numbers exist": bool(ids) and ids <= set(range(1, len(passages) + 1)),
        },
    )


# -----------------------------------------------------------------------------
# Workspace 1: Ask About Churn
# -----------------------------------------------------------------------------

def _set_assistant_question(text: str) -> None:
    st.session_state["assistant_question"] = text


def show_assistant():
    render_hero(
        "Evidence-Backed Assistant",
        "Ask about churn",
        "Query customer cohorts, inspect training notebook provenance, and optionally synthesize findings with local Ollama.",
    )

    baseline = load_raw_data()
    baseline_rate = baseline.left.mean()

    with st.container(border=True):
        left, right = st.columns(2)
        scope = left.selectbox("Customer group", ["First six months", "All customers", "First year"])
        service = right.selectbox("Internet service", ["All services", "Fiber optic", "DSL", "No"])

        preview = cohort_data(scope, service)
        if not preview.empty:
            rate_val = preview.left.mean()
            diff_pp = (rate_val - baseline_rate) * 100
            c1, c2, c3 = st.columns(3)
            c1.metric("Selected customers", f"{len(preview):,}", f"{len(preview) / len(baseline):.1%} of dataset")
            c2.metric("Churned customers", f"{preview.left.sum():,}")
            c3.metric(
                "Observed churn",
                f"{rate_val:.2%}",
                delta=f"{diff_pp:+.2f} pp vs overall",
                delta_color="inverse",
            )
        else:
            st.info("No customers match the currently selected filters.")

    st.session_state.setdefault("assistant_question", SAMPLE_QUESTIONS[0])

    with st.container(border=True):
        st.markdown("**Quick prompts**")
        chip_cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            short_label = sample if len(sample) <= 68 else sample[:65] + "..."
            chip_cols[idx % 2].button(
                short_label,
                key=f"sample_q_{idx}",
                on_click=_set_assistant_question,
                args=(sample,),
                width="stretch",
            )

        st.markdown("")
        q_col, btn_col = st.columns([5, 1], vertical_alignment="bottom")
        question = q_col.text_input("Question", key="assistant_question")
        ask_clicked = btn_col.button("Ask", type="primary", width="stretch")

        with st.expander("Local LLM explanation settings (Ollama)", expanded=False):
            opt_left, opt_right = st.columns([1, 2])
            use_llm = opt_left.toggle("Explain with local Ollama", value=False)
            model = opt_right.text_input(
                "Installed Ollama model",
                "llama3.2:3b",
                disabled=not use_llm,
                help="Requires Ollama running locally at http://127.0.0.1:11434",
            )

    if ask_clicked and question.strip():
        selected_controls = (scope, service)
        query = question.lower()
        if re.search(r"first (six|6) months", query):
            scope = "First six months"
        elif "first year" in query:
            scope = "First year"
        if re.search(r"fiber[ -]optic", query):
            service = "Fiber optic"
        if query.strip(" ?.").startswith(("what about ", "how about ")) and "previous_analysis" in st.session_state:
            previous, old_scope, old_service, controls = st.session_state.previous_analysis
            if controls == selected_controls:
                if scope == selected_controls[0]:
                    scope = old_scope
                if service == selected_controls[1] and "fiber" not in query:
                    service = old_service
            if re.fullmatch(r"(?:what|how) about fiber[ -]optic(?: customers)?(?: only)?[ ?.]*", query):
                question = previous
                query = question.lower()
        st.session_state.previous_analysis = question, scope, service, selected_controls

        st.markdown(
            f'<div class="scope-pill">Active cohort: {html.escape(scope)} · {html.escape(service)}</div>',
            unsafe_allow_html=True,
        )

        cards = evidence(scope, service)
        if not cards:
            st.info("No customers match these filters. Try a broader group.")
            return

        ranking = contract_answer(question, cards)
        dimension = next(
            (
                column
                for term, column in [
                    ("payment", "PaymentMethod"),
                    ("contract", "Contract"),
                    ("internet service", "InternetService"),
                ]
                if term in query
            ),
            None,
        )
        grouped = next((card for card in cards if card[1].endswith(" / " + str(dimension))), None)
        mixed = grouped and ("highest" in query or "compare" in query) and not ranking

        with st.container(border=True):
            st.subheader("Findings")
            if mixed:
                passages = [grouped]
                st.markdown(grouped[2].splitlines()[0] + " [1]")
                counts = cohort_summary(cohort_data(scope, service), dimension)
                st.dataframe(
                    counts[["Customers", "Churned", "Churn %"]].round(2),
                    column_config={
                        "Customers": st.column_config.NumberColumn(format="%d"),
                        "Churned": st.column_config.NumberColumn(format="%d"),
                        "Churn %": st.column_config.ProgressColumn(
                            "Churn %", format="%.2f%%", min_value=0, max_value=100
                        ),
                    },
                    width="stretch",
                )

                if "model" in query or "predictor" in query:
                    feature = next((card for card in cards if card[0] == "Model input columns"), None)
                    if feature:
                        passages.append(feature)
                        columns = feature[2].splitlines()[0].split(", ")
                        uses_column = dimension in columns
                        st.info(
                            f"**Model input check:** `{dimension}` is "
                            f"{'included in' if uses_column else 'absent from'} the training inputs. "
                            f"Model inputs: `{', '.join(columns)}`. [2]"
                        )
                    else:
                        st.info("Could not verify the model inputs from the training notebook.")
            elif ranking:
                answer, passages = ranking
                st.markdown(answer)
                st.caption("Calculated directly from the selected customer group.")
            else:
                passages = retrieve(question, cards)

            if not passages:
                st.info("No matching evidence. Try asking about contracts, payment methods or internet service.")
                return

            if not use_llm and not ranking:
                st.caption("Showing retrieved evidence only. Enable **Explain with local Ollama** above to synthesize a narrative answer.")

            if use_llm and not ranking:
                try:
                    with st.spinner("Generating explanation with local Ollama..."):
                        answer = generate(question, passages, model)
                    st.markdown(answer)
                    refs = citation_ids(answer)
                    if not refs or any(i < 1 or i > len(passages) for i in refs):
                        st.warning("Missing or out-of-range source citation. Check the retrieved evidence below.")
                except (OSError, ValueError, KeyError):
                    st.warning(
                        "Local model unavailable. Check that Ollama is running and the model is installed. "
                        "Retrieved evidence is shown below."
                    )

        st.subheader(f"Retrieved evidence ({len(passages)})")
        for i, (_, source, body) in enumerate(passages, 1):
            with st.expander(f"[{i}] {source}", expanded=(i == 1)):
                if source.startswith("notebook/") and " / lines " in source:
                    inputs, _, excerpt = body.partition("\n")
                    st.caption("Model inputs: " + inputs)
                    st.code(excerpt, language="python")
                else:
                    st.text(body)


# -----------------------------------------------------------------------------
# Workspace 2: Compare Cohorts
# -----------------------------------------------------------------------------

def explorer():
    render_hero(
        "Cohort Explorer",
        "Compare customer cohorts",
        "Inspect observed churn proportions and approximate 95% Wilson confidence intervals across customer segments.",
    )

    with st.container(border=True):
        left, middle, right = st.columns(3)
        scope = left.selectbox("Tenure", ["First six months", "First year", "All customers"])
        service = middle.selectbox("Internet service", ["All services", "Fiber optic", "DSL", "No"])
        dimension = right.selectbox("Group by", list(GROUPS))

    frame = cohort_data(scope, service)
    if frame.empty:
        st.info("No customers match the selected filters.")
        return

    rows = cohort_summary(frame, dimension)
    top_group = str(rows.index[0])
    top_rate = rows["Churn %"].iloc[0]

    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(frame):,}")
    b.metric("Churned", f"{frame.left.sum():,}")
    c.metric("Observed churn", f"{frame.left.mean():.2%}")
    d.metric("Highest-risk group", top_group, f"{top_rate:.2f}% churn", delta_color="inverse")

    st.write("")
    tab_chart, tab_table = st.tabs(["Visual Comparison", "Detailed Table & Intervals"])

    with tab_chart:
        with st.container(border=True):
            metric = st.radio("Chart metric", ["Churn %", "Churned", "Customers"], horizontal=True)
            st.bar_chart(rows[metric], color="#399886", height=360)
            st.caption(
                "Differences shown are observational across historical Telco records. "
                "Switch to Detailed Table & Intervals to review 95% Wilson uncertainty bounds."
            )

    with tab_table:
        with st.container(border=True):
            st.dataframe(
                rows.round(2),
                column_config={
                    "Customers": st.column_config.NumberColumn(format="%d"),
                    "Churned": st.column_config.NumberColumn(format="%d"),
                    "Churn %": st.column_config.ProgressColumn(
                        "Churn %", format="%.2f%%", min_value=0, max_value=100
                    ),
                    "Lower 95%": st.column_config.NumberColumn("Lower 95%", format="%.2f%%"),
                    "Upper 95%": st.column_config.NumberColumn("Upper 95%", format="%.2f%%"),
                },
                width="stretch",
            )
            st.caption(
                "Intervals are approximate 95% Wilson intervals for each group's churn proportion. "
                "Wider intervals reflect greater sampling uncertainty."
            )
            st.download_button(
                "Download cohort CSV",
                rows.to_csv().encode(),
                f"cohort_{dimension.lower()}_summary.csv",
                "text/csv",
            )


# -----------------------------------------------------------------------------
# Workspace 3: Evaluate Assistant
# -----------------------------------------------------------------------------

def show_evaluation():
    render_hero(
        "Quality & Grounding",
        "Evaluate assistant",
        "Run deterministic regression checks on calculations and retrieval, or verify grounded numerical citations with local Ollama.",
    )

    tab_det, tab_llm = st.tabs(["Deterministic Regression Checks", "Live Ollama Answer Check"])

    with tab_det:
        with st.container(border=True):
            st.write(
                "Validate dataset cleaning, cohort filters, TF-IDF ranking, sample-size warnings, "
                "campaign causality caveats, and notebook feature provenance."
            )
            if st.button("Run regression checks", type="primary"):
                results = evaluation_results()
                passed_count = int(results.Result.eq("Pass").sum())
                total_count = len(results)
                failed_count = total_count - passed_count

                m1, m2, m3 = st.columns(3)
                m1.metric("Checks passed", f"{passed_count} / {total_count}")
                m2.metric("Failed", f"{failed_count}")
                m3.metric("Pass rate", f"{(passed_count / total_count) * 100:.0f}%")

                display_df = results.copy()
                display_df["Result"] = display_df["Result"].map(
                    lambda val: "✅ Pass" if val == "Pass" else "❌ Fail"
                )
                st.write("")
                st.dataframe(display_df, hide_index=True, width="stretch")

    with tab_llm:
        with st.container(border=True):
            st.write(
                "Tests one fixed factual prompt against your local Ollama model to verify exact figures "
                "and valid `[n]` evidence citations."
            )
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            test_model = c1.text_input("Ollama model", "llama3.2:3b")
            run_live = c2.button("Test generated answer", type="primary", width="stretch")

        if run_live:
            try:
                with st.spinner("Querying the local model..."):
                    answer, sources, checks = generation_check(test_model)

                with st.container(border=True):
                    st.subheader("Generated response")
                    st.markdown(answer)

                check_df = pd.DataFrame(
                    {
                        "Verification check": list(checks.keys()),
                        "Status": ["✅ Pass" if v else "❌ Fail" for v in checks.values()],
                    }
                )
                st.dataframe(check_df, hide_index=True, width="stretch")

                st.subheader("Supplied evidence")
                for i, (_, source, body) in enumerate(sources, 1):
                    with st.expander(f"[{i}] {source}"):
                        st.text(body)
            except (ValueError, OSError, KeyError) as error:
                st.error(f"Local generation check could not finish: {error}")


# -----------------------------------------------------------------------------
# Workspace 4: Predict a Customer
# -----------------------------------------------------------------------------

def _apply_customer_preset(tenure: int, monthly: float, total: float) -> None:
    st.session_state["pred_tenure"] = tenure
    st.session_state["pred_monthly"] = monthly
    st.session_state["pred_total"] = total


def show_predictor():
    try:
        model, scaler, segmentation_model, segmentation_scaler = load_models()
    except Exception as e:
        st.error("Unable to load model files.")
        st.code(str(e))
        st.stop()

    render_hero(
        "ML Inference & Segmentation",
        "Smart Customer Churn Prediction System",
        "Estimate individual churn probability and assign a K-Means behavioral segment from tenure and billing signals.",
    )

    st.session_state.setdefault("pred_tenure", 12)
    st.session_state.setdefault("pred_monthly", 70.0)
    st.session_state.setdefault("pred_total", 840.0)

    with st.container(border=True):
        st.markdown("**Quick sample profiles**")
        p1, p2, p3 = st.columns(3)
        p1.button(
            "New High-Spend (2 mo · $95/mo)",
            on_click=_apply_customer_preset,
            args=(2, 95.0, 190.0),
            width="stretch",
        )
        p2.button(
            "Mid-Tenure Standard (12 mo · $70/mo)",
            on_click=_apply_customer_preset,
            args=(12, 70.0, 840.0),
            width="stretch",
        )
        p3.button(
            "Loyal High-Value (60 mo · $105/mo)",
            on_click=_apply_customer_preset,
            args=(60, 105.0, 6300.0),
            width="stretch",
        )

        st.divider()
        st.subheader("Customer Information")

        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=100,
                step=1,
                key="pred_tenure",
                help="Number of months the customer has stayed with the company.",
            )
        with col2:
            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=1000.0,
                step=1.0,
                key="pred_monthly",
                help="Current recurring monthly charge billed to the customer.",
            )
        with col3:
            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                step=10.0,
                key="pred_total",
                help=f"Cumulative charges to date (approx. tenure × monthly = ${tenure * monthly:,.2f}).",
            )

        st.write("")
        analyze_clicked = st.button("🔍 Analyze Customer", type="primary", width="stretch")

    if analyze_clicked:
        data = pd.DataFrame(
            [[tenure, monthly, total]],
            columns=["tenure", "MonthlyCharges", "TotalCharges"],
        )

        # Churn Prediction
        churn_scaled = scaler.transform(data)
        prediction = model.predict(churn_scaled)
        probability = model.predict_proba(churn_scaled)

        churn_probability = float(probability[0][1] * 100)
        stay_probability = float(probability[0][0] * 100)

        if churn_probability >= 70:
            risk_level = "High"
            risk_css = "risk-high"
            risk_color = "#dc2626"
            risk_advice = "High churn risk. Prioritize proactive retention outreach or contract upgrade offers."
        elif churn_probability >= 40:
            risk_level = "Medium"
            risk_css = "risk-medium"
            risk_color = "#d97706"
            risk_advice = "Moderate churn risk. Monitor engagement closely and resolve any billing or service friction."
        else:
            risk_level = "Low"
            risk_css = "risk-low"
            risk_color = "#16a34a"
            risk_advice = "Low churn risk. Customer shows healthy retention signals."

        verdict_title = "⚠️ Customer is likely to churn" if prediction[0] == 1 else "✅ Customer is likely to stay"

        # Customer Segmentation
        segmentation_scaled = segmentation_scaler.transform(data)
        cluster = int(segmentation_model.predict(segmentation_scaled)[0])
        seg_meta = SEGMENT_INFO.get(
            cluster,
            {
                "name": f"Customer Segment {cluster}",
                "summary": "Behavioral cluster derived from tenure, monthly charges, and total charges.",
                "action": "Tailor outreach based on billing tier and account longevity.",
            },
        )

        # Churn Analysis Card
        with st.container(border=True):
            st.subheader("Churn Analysis")
            st.markdown(
                f"""
                <div class="risk-banner {risk_css}">
                    <div>
                        <p class="risk-title">{verdict_title}</p>
                        <p class="risk-desc">{html.escape(risk_advice)}</p>
                    </div>
                    <span class="risk-badge" style="color: {risk_color}; border: 1px solid {risk_color};">
                        {risk_level} Risk
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Churn Probability", f"{churn_probability:.2f}%")
            m2.metric("Stay Probability", f"{stay_probability:.2f}%")
            m3.metric("Churn Risk Level", risk_level)

            marker_pos = max(0.0, min(churn_probability, 100.0))
            st.markdown(
                f"""
                <div class="gauge-wrap">
                    <div style="font-size: 0.85rem; font-weight: 600; margin-bottom: 0.35rem;">
                        Risk Spectrum ({churn_probability:.2f}%)
                    </div>
                    <div class="gauge-track">
                        <div class="gauge-marker" style="left: {marker_pos:.2f}%;"></div>
                    </div>
                    <div class="gauge-labels">
                        <span>0% · Low (&lt;40%)</span>
                        <span>40% · Medium</span>
                        <span>70% · High</span>
                        <span>100%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Segmentation Card
        with st.container(border=True):
            st.subheader("Customer Segmentation")
            s1, s2 = st.columns(2)
            s1.metric("Customer Segment", seg_meta["name"])
            s2.metric("K-Means Cluster", f"Cluster {cluster}")

            st.markdown(
                f"""
                <div class="segment-box">
                    <strong>Profile summary:</strong> {html.escape(seg_meta["summary"])}<br><br>
                    <strong>Recommended focus:</strong> {html.escape(seg_meta["action"])}
                </div>
                """,
                unsafe_allow_html=True,
            )


# -----------------------------------------------------------------------------
# Sidebar Navigation & Routing
# -----------------------------------------------------------------------------

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <p class="sidebar-brand-title">📊 Churn Analytics</p>
        <p class="sidebar-brand-sub">Telco Churn, Segmentation &amp; Evidence Assistant</p>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Workspace",
    ["Ask about churn", "Compare cohorts", "Predict a customer", "Evaluate assistant"],
)

st.sidebar.divider()

with st.sidebar.expander("How the assistant works"):
    st.markdown("**Retrieval** · TF-IDF searches cohort summaries and project documents.")
    st.markdown("**Generation** · Ollama runs Llama 3.2 locally by default to explain retrieved evidence.")
    st.caption("Enable local explanation inside Ask about churn to use the LLM.")

with st.sidebar.expander("Project technology"):
    st.markdown(
        "**Interface** · Streamlit  \n"
        "**Analysis** · Python & Pandas  \n"
        "**Models & Retrieval** · scikit-learn  \n"
        "**Local LLM** · Ollama"
    )

if page == "Predict a customer":
    with st.sidebar.expander("Prediction reference", expanded=True):
        st.write("Inputs: tenure, monthly charges, and total charges.")
        st.write("Risk tiers: Low (<40%), Medium (40–69.9%), High (≥70%).")
        st.markdown(
            "- **0** · Long-term, low-spend\n"
            "- **1** · High-value, long-term\n"
            "- **2** · New, low-spend\n"
            "- **3** · New, high-spend"
        )

if page == "Ask about churn":
    show_assistant()
elif page == "Compare cohorts":
    explorer()
elif page == "Evaluate assistant":
    show_evaluation()
else:
    show_predictor()
