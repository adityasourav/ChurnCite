import streamlit as st
import re
import joblib
import pandas as pd
import os


st.set_page_config(
    page_title="Churn Analytics",
    page_icon="📊",
    layout="wide"
)


st.markdown("""
<style>
[data-testid="stSidebar"] {border-right: 1px solid #54877e55;}
.block-container {max-width: 1120px; padding-bottom: 4rem;}
h1, h2 {letter-spacing: -.035em;}
[data-testid="stMetric"] {padding: .8rem 1rem; border: 1px solid #54877e55;
    border-top: 3px solid #399886; border-radius: .65rem;}
button[kind="primary"] {background: #126454; border-color: #126454; color: white;}
button[kind="primary"]:hover {background: #0e5245; color: white;}
</style>
""", unsafe_allow_html=True)


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "notebook",
    "models",
    "churn_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "notebook",
    "models",
    "scaler.pkl"
)

SEGMENTATION_MODEL_PATH = os.path.join(
    BASE_DIR,
    "notebook",
    "models",
    "segmentation_model.pkl"
)

SEGMENTATION_SCALER_PATH = os.path.join(
    BASE_DIR,
    "notebook",
    "models",
    "segmentation_scaler.pkl"
)


@st.cache_resource
def load_models():

    churn_model = joblib.load(
        MODEL_PATH
    )

    churn_scaler = joblib.load(
        SCALER_PATH
    )

    segmentation_model = joblib.load(
        SEGMENTATION_MODEL_PATH
    )

    segmentation_scaler = joblib.load(
        SEGMENTATION_SCALER_PATH
    )

    return (
        churn_model,
        churn_scaler,
        segmentation_model,
        segmentation_scaler
    )


from pathlib import Path
import ast
import json
from urllib.request import Request, urlopen

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "Contract": "contract type length term agreement",
    "PaymentMethod": "payment method billing electronic check autopay",
    "InternetService": "internet service fiber DSL broadband",
    "SeniorCitizen": "senior citizen age",
    "gender": "gender",
}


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
                if not isinstance(node, ast.Assign) or not any(isinstance(t, ast.Name) and t.id == "X" for t in node.targets):
                    continue
                expr = node.value
                if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.List):
                    columns = [v.value for v in expr.slice.elts if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                    if len(columns) == len(expr.slice.elts):
                        cards.append(("Model input columns", label + f" / lines {node.lineno}–{node.end_lineno}",
                                      ", ".join(columns) + "\n" + ast.get_source_segment(source, node)))
    return cards


def cohort_data(scope, service="All services"):
    df = pd.read_csv(ROOT / "data/Customer-Churn.csv")
    df = df[pd.to_numeric(df.TotalCharges, errors="coerce").notna()].copy()
    if scope == "First six months":
        df = df[df.tenure <= 6].copy()
    if scope == "First year":
        df = df[df.tenure <= 12].copy()
    if service != "All services":
        df = df[df.InternetService == service].copy()
    df["left"] = df.Churn.eq("Yes").astype(int)
    return df


def evidence(scope, service="All services"):
    df = cohort_data(scope, service)
    if df.empty:
        return []
    source = f"data/Customer-Churn.csv ({scope}, {service})"
    cards = [("Overall churn rate and customer count", source,
              f"{df.left.sum():,} of {len(df):,} customers churned ({df.left.mean():.2%}).")]
    for column, keywords in GROUPS.items():
        rows = df.groupby(column).left.agg(["sum", "count", "mean"]).sort_values("mean", ascending=False)
        body = "\n".join(f"{label}: {int(row['sum']):,} of {int(row['count']):,} churned ({row['mean']:.2%})."
                         for label, row in rows.iterrows())
        leaders = rows[rows["mean"] == rows["mean"].max()]
        highest = ", ".join(str(label) for label in leaders.index)
        summary = f"Highest observed churn rate: {highest} ({leaders['mean'].iloc[0]:.2%})."
        for label in leaders.index[leaders["count"].eq(1)]:
            summary += f" {label} has a single customer; this rate is too uncertain to generalize."
        body = summary + "\n" + body
        cards.append((keywords, source + " / " + column, body))
    cards.extend([
        ("segmentation clusters kmeans clustering algorithm", "src/segmentation.py",
         "Segmentation uses KMeans with four clusters, ten initializations and random seed 42. It median-fills TotalCharges and standardizes tenure, MonthlyCharges and TotalCharges."),
        ("power bi dashboard slicers charts filters", "powerbi/Customer_Churn_Dashboard.pbix / Page 1",
         "The dashboard has slicers for gender, internet service, contract and senior citizen status. Its charts include churn by contract, internet service and payment method."),
        ("campaign impact uplift retention reduction effectiveness causal effect", "data/Customer-Churn.csv / column definitions",
         "The CSV contains no campaign assignment, intervention date or treatment outcome. Campaign impact cannot be estimated from these records alone."),
        ("cleaning missing values dataset definition churn denominator", "Analysis method",
         "Rows with nonnumeric TotalCharges are excluded. Churn rate is the share with Churn equal to Yes. First six months means tenure of six months or less."),
        ("recommend retention test experiment intervention", "Retention experiment proposal",
         "Pilot a retention offer in the highest-rate group and compare churn with a randomized holdout. Historical group differences alone do not establish the effect of an offer.")
    ])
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
    # Handle the supported overall ranking for the selected cohort.
    normalized = " ".join(re.findall(r"[a-z0-9]+", question.lower()))
    pattern = (r"(?:which|what) contract(?: type)? has the highest churn(?: rate)?"
               r"(?: and (what should we test first))?")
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
    payload = {"model": model, "stream": False, "messages": [
        {"role": "system", "content": "Answer using only the supplied evidence. Cite each factual claim with [number]. If a requested comparison or cohort is missing, say so. Distinguish proposals from findings."},
        {"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {question}"}]}
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)["message"]["content"]


def show_assistant():
    st.title("Ask about churn")
    st.caption("Explore customer records and the evidence behind your prediction model.")
    left, right = st.columns(2)
    scope = left.selectbox("Customer group", ["First six months", "All customers", "First year"])
    service = right.selectbox("Internet service", ["All services", "Fiber optic", "DSL", "No"])
    preview = cohort_data(scope, service)
    if not preview.empty:
        customers, churned, rate = st.columns(3)
        customers.metric("Selected customers", f"{len(preview):,}")
        churned.metric("Churned customers", f"{preview.left.sum():,}")
        rate.metric("Observed churn", f"{preview.left.mean():.2%}")
    st.divider()
    question = st.text_input("Question", "Which contract group has the highest churn, and does the prediction model use contract type?")
    use_llm = st.checkbox("Explain the evidence with local Ollama", value=False)
    model = st.text_input("Installed Ollama model", "llama3.2:3b") if use_llm else ""
    if st.button("Ask", type="primary") and question.strip():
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
        st.caption(f"Analyzing {scope.lower()} · {service}")
        cards = evidence(scope, service)
        if not cards:
            st.info("No customers match these filters. Try a broader group.")
            return
        ranking = contract_answer(question, cards)
        dimension = next((column for term, column in [("payment", "PaymentMethod"), ("contract", "Contract"), ("internet service", "InternetService")] if term in query), None)
        grouped = next((card for card in cards if card[1].endswith(" / " + str(dimension))), None)
        mixed = grouped and ("highest" in query or "compare" in query) and not ranking
        if mixed:
            passages = [grouped]
            st.markdown(grouped[2].splitlines()[0] + " [1]")
            counts = cohort_summary(cohort_data(scope, service), dimension)
            st.dataframe(counts[["Customers", "Churned", "Churn %"]].round(2), use_container_width=True)

            if "model" in query or "predictor" in query:
                feature = next((card for card in cards if card[0] == "Model input columns"), None)
                if feature:
                    passages.append(feature)
                    columns = feature[2].splitlines()[0].split(", ")
                    uses_column = dimension in columns
                    st.write(f"{dimension} is {'included in' if uses_column else 'absent from'} the training inputs. Model inputs: {', '.join(columns)}. [2]")
                else:
                    st.info("Could not verify the model inputs from the training notebook.")
        elif ranking:
            answer, passages = ranking
            st.markdown(answer)
            st.caption("Calculated from the selected customer group.")
        else:
            passages = retrieve(question, cards)
        if not passages:
            st.info("No matching evidence. Try asking about contracts, payment methods or internet service.")
            return
        if not use_llm and not ranking:
            st.caption("Retrieved evidence only. Enable the Ollama explanation and click Ask to generate an answer.")
        if use_llm and not ranking:
            try:
                with st.spinner("Generating explanation"):
                    answer = generate(question, passages, model)
                st.markdown(answer)
                refs = citation_ids(answer)
                if not refs or any(i < 1 or i > len(passages) for i in refs):
                    st.warning("Missing or out-of-range source citation. Check the retrieved evidence below.")
            except (OSError, ValueError, KeyError):
                st.warning("Local model unavailable. Check that Ollama is running and the model is installed. Retrieved evidence is shown below.")
        st.subheader("Retrieved evidence")
        for i, (_, source, body) in enumerate(passages, 1):
            with st.expander(f"[{i}] {source}"):
                if source.startswith("notebook/") and " / lines " in source:
                    inputs, _, excerpt = body.partition("\n")
                    st.caption("Model inputs: " + inputs)
                    st.code(excerpt, language="python")
                else:
                    st.text(body)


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
        ("Campaign evidence limitation", any("no campaign assignment" in c[2] for c in campaign), ", ".join(c[1] for c in campaign)),
        ("Model input provenance", any(c[2].splitlines()[0] == "tenure, MonthlyCharges, TotalCharges" and "cell" in c[1] for c in features), ", ".join(c[1] for c in features)),
        ("Empty cohort", evidence("All customers", "unmatched service") == [], "No records for an unmatched service"),
    ]
    return pd.DataFrame([{"Check": name, "Result": "Pass" if passed else "Fail", "Observed evidence": detail}
                         for name, passed, detail in checks])


def cohort_summary(frame, dimension):
    rows = frame.groupby(dimension)["left"].agg(Customers="count", Churned="sum")
    n = rows.Customers
    rate = rows.Churned / n
    z = 1.95996398454
    denom = 1 + z**2 / n
    center = (rate + z**2 / (2*n)) / denom
    margin = z * (rate*(1-rate)/n + z**2/(4*n**2))**0.5 / denom
    rows["Churn %"] = 100 * rate
    rows["Lower 95%"] = 100 * (center - margin).clip(lower=0)
    rows["Upper 95%"] = 100 * (center + margin).clip(upper=1)
    return rows.sort_values(["Churn %", "Customers"], ascending=False)


def explorer():
    st.title("Compare customer cohorts")
    left, middle, right = st.columns(3)
    scope = left.selectbox("Tenure", ["First six months", "First year", "All customers"])
    service = middle.selectbox("Internet service", ["All services", "Fiber optic", "DSL", "No"])
    dimension = right.selectbox("Group by", list(GROUPS))
    frame = cohort_data(scope, service)
    if frame.empty:
        st.info("No customers match the selected filters.")
        return
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(frame):,}")
    b.metric("Churned", f"{frame.left.sum():,}")
    c.metric("Observed churn", f"{frame.left.mean():.2%}")
    rows = cohort_summary(frame, dimension)
    st.dataframe(rows.round(2), use_container_width=True)
    metric = st.radio("Chart metric", ["Churn %", "Churned", "Customers"], horizontal=True)
    st.bar_chart(rows[metric])
    st.caption("Intervals are approximate 95% Wilson intervals for each group's churn proportion. Wider intervals reflect greater sampling uncertainty. Differences are observational.")
    st.download_button("Download cohort table", rows.to_csv().encode(), "cohort_summary.csv", "text/csv")


def citation_ids(answer):
    return {int(i) for i in re.findall(r"\[(\d+)\]", answer)}


def generation_check(model):
    question = "For month-to-month customers in this cohort, report the churned count, total count and percentage to two decimals. Cite the source."
    passages = retrieve(question + " contract rate", evidence("First six months", "Fiber optic"))
    answer = generate(question, passages, model)
    normalized = answer.replace(",", "")
    ids = citation_ids(answer)
    reference = next(i for i, card in enumerate(passages, 1) if card[1].endswith(" / Contract"))
    return answer, passages, {
        "Contains churned count (459)": bool(re.search(r"\b459\b", normalized)),
        "Contains customer count (619)": bool(re.search(r"\b619\b", normalized)),
        "Contains observed percentage (74.15%)": bool(re.search(r"\b74\.15\s*%", normalized)),
        "Cites the contract evidence": reference in ids,
        "All cited numbers exist": bool(ids) and ids <= set(range(1, len(passages)+1)),
    }


st.sidebar.title("Churn Analytics")
page = st.sidebar.radio("Workspace", ["Ask about churn", "Compare cohorts", "Predict a customer", "Evaluate assistant"])
with st.sidebar.expander("How the assistant works"):
    st.markdown("**Retrieval** · TF-IDF searches cohort summaries and project documents.")
    st.markdown("**Generation** · Ollama runs Llama 3.2 locally by default to explain retrieved evidence.")
    st.caption("Enable the local explanation in Ask about churn to use the LLM.")
with st.sidebar.expander("Project technology"):
    st.markdown("**Interface** · Streamlit  \n**Analysis** · Python and Pandas  \n**Models and retrieval** · scikit-learn  \n**Local LLM** · Ollama")
if page == "Predict a customer":
    with st.sidebar.expander("Prediction reference"):
        st.write("Inputs: tenure, monthly charges and total charges.")
        st.write("Risk: low below 40%, medium from 40% to below 70%, high from 70%.")
        st.markdown("- **0** · Long-term, low-spend\n- **1** · High-value, long-term\n- **2** · New, low-spend\n- **3** · New, high-spend")

if page == "Compare cohorts":
    explorer()
    st.stop()

if page == "Evaluate assistant":
    st.title("Evaluate assistant")
    st.write("Run regression checks against the bundled Telco dataset and training notebook. These checks exercise calculations and retrieval locally.")
    if st.button("Run checks", type="primary"):
        results = evaluation_results()
        st.metric("Checks passed", f"{results.Result.eq('Pass').sum()} / {len(results)}")
        st.dataframe(results, hide_index=True)
    st.subheader("Live Ollama answer check")
    st.caption("One fixed question checks the presence of expected figures and source numbers. Read the response to assess its interpretation.")
    test_model = st.text_input("Ollama model", "llama3.2:3b")
    if st.button("Test generated answer"):
        try:
            with st.spinner("Querying the local model"):
                answer, sources, checks = generation_check(test_model)
            st.write(answer)
            st.table(pd.DataFrame({"Check": checks.keys(), "Passed": checks.values()}))
            for i, (_, source, body) in enumerate(sources, 1):
                with st.expander(f"[{i}] {source}"):
                    st.text(body)
        except (ValueError, OSError, KeyError) as error:
            st.error(f"Local generation check could not finish: {error}")
    st.stop()

if page == "Ask about churn":
    show_assistant()
    st.stop()

try:

    (
        model,
        scaler,
        segmentation_model,
        segmentation_scaler
    ) = load_models()

except Exception as e:

    st.error(
        "Unable to load model files."
    )

    st.code(str(e))

    st.stop()


st.title(
    "Smart Customer Churn Prediction System"
)

st.markdown(
    "Predict customer churn probability and identify "
    "customer segments using machine learning."
)

st.divider()


st.subheader(
    "Customer Information"
)


col1, col2, col3 = st.columns(3)


with col1:

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=12,
        step=1
    )


with col2:

    monthly = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=1000.0,
        value=70.0,
        step=1.0
    )


with col3:

    total = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=100000.0,
        value=840.0,
        step=10.0
    )


st.divider()


if st.button(
    "🔍 Analyze Customer",
    use_container_width=True
):

    data = pd.DataFrame(
        [[tenure, monthly, total]],
        columns=[
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]
    )


    # -------------------------
    # Churn Prediction
    # -------------------------

    churn_scaled = scaler.transform(
        data
    )

    prediction = model.predict(
        churn_scaled
    )

    probability = model.predict_proba(
        churn_scaled
    )

    churn_probability = (
        probability[0][1] * 100
    )

    stay_probability = (
        probability[0][0] * 100
    )


    if churn_probability >= 70:

        risk_level = "High"

    elif churn_probability >= 40:

        risk_level = "Medium"

    else:

        risk_level = "Low"


    st.subheader(
        "Churn Analysis"
    )


    if prediction[0] == 1:

        st.error(
            "⚠️ Customer is likely to churn"
        )

    else:

        st.success(
            "✅ Customer is likely to stay"
        )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Churn Probability",
            f"{churn_probability:.2f}%"
        )


    with col2:

        st.metric(
            "Stay Probability",
            f"{stay_probability:.2f}%"
        )


    with col3:

        st.metric(
            "Churn Risk Level",
            risk_level
        )


    st.write("")


    st.markdown(
        "**Churn Probability**"
    )


    st.progress(
        min(
            int(churn_probability),
            100
        )
    )


    st.caption(
        "This bar visualizes the likelihood of the "
        "customer churning. Higher values indicate "
        "greater churn risk."
    )


    if risk_level == "High":

        st.warning(
            "High churn risk. Consider taking proactive "
            "customer retention measures."
        )

    elif risk_level == "Medium":

        st.info(
            "Moderate churn risk. The customer may require "
            "additional attention."
        )

    else:

        st.success(
            "Low churn risk. The customer is likely to remain."
        )


    st.divider()


    # -------------------------
    # Customer Segmentation
    # -------------------------

    st.subheader(
        "Customer Segmentation"
    )


    segmentation_scaled = segmentation_scaler.transform(
        data
    )

    cluster = segmentation_model.predict(
        segmentation_scaled
    )[0]


    segment_names = {

        0: "Long-term, Low-spend",

        1: "High-value, Long-term",

        2: "New, Low-spend",

        3: "New, High-spend"
    }


    segment_name = segment_names.get(
        cluster,
        f"Customer Segment {cluster}"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Customer Segment",
            segment_name
        )


    with col2:

        st.metric(
            "Cluster",
            f"Cluster {cluster}"
        )


    st.write("")


    st.markdown(
        f"""
        **Customer Profile**

        This customer belongs to the **{segment_name}**
        segment based on tenure, monthly charges and
        total charges.
        """
    )
