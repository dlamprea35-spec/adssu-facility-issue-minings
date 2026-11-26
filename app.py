import pandas as pd
import plotly.express as px
import streamlit as st

import mining as m

st.set_page_config(page_title="Classroom Facility Issue Dashboard - ADSSU", page_icon="🏫", layout="wide")

DATA_PATH = "data/classroom_issues.csv"


# ------------------------------------------------------------------ data
@st.cache_data
def load_and_prepare(source):
    """Load the bundled CSV (or an uploaded one), clean it automatically, add helper columns."""
    raw = pd.read_csv(source if source is not None else DATA_PATH)
    missing = m.validate_columns(raw)
    if missing:
        return None, missing, None
    clean, check = m.clean_data(raw)
    return m.prepare_data(clean), [], check


@st.cache_data
def run_classifier(df, model_name):
    return m.train_classifier(df, model_name)


@st.cache_data
def run_rules(df, basket_by, min_support, min_conf, min_lift):
    baskets = m.build_baskets(df, basket_by)
    return len(baskets), m.apriori_rules(baskets, min_support, min_conf, min_lift)


# ---------------------------------------------------------------- header
st.title("Classroom Facility Issue Patterns at ADSSU")
st.markdown(
    "Classroom facility issue reports of Agusan del Sur State University, analysed with **text classification** "
    "and **association rule mining** to prioritize maintenance. This dashboard supports planning decisions. "
    "It does not replace on-site inspection.")

# -------------------------------------------------------------- sidebar
st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Use your own CSV (optional)", type="csv",
                                    help="Optional. The dashboard already loads the built-in dataset and cleans it automatically.")
full, missing_cols, check = load_and_prepare(uploaded)
if missing_cols:
    st.error(f"The CSV is missing required columns: {', '.join(missing_cols)}")
    st.stop()
is_sample = uploaded is None
st.sidebar.caption("Source: sample dataset for prototype purposes" if is_sample else "Source: uploaded file")

st.sidebar.header("Filters")
colleges = sorted(full["building_name"].unique())
sel_col = st.sidebar.multiselect("College / Building", colleges, colleges)
cats = sorted(full["category"].unique())
sel_cat = st.sidebar.multiselect("Category", cats, cats)
urg = [u for u in m.URGENCY_ORDER if u in set(full["urgency_level"].astype(str))]
sel_urg = st.sidebar.multiselect("Urgency level", urg, urg)
stat = sorted(full["resolution_status"].unique())
sel_stat = st.sidebar.multiselect("Status", stat, stat)
dmin, dmax = full["timestamp"].min().date(), full["timestamp"].max().date()
date_range = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
st.sidebar.caption("Filters apply to the charts, rankings and association rules. "
                   "The text classification model is always trained on all data.")

df = full[full["building_name"].isin(sel_col) & full["category"].isin(sel_cat)
          & full["urgency_level"].astype(str).isin(sel_urg) & full["resolution_status"].isin(sel_stat)]
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    df = df[(df["timestamp"].dt.date >= date_range[0]) & (df["timestamp"].dt.date <= date_range[1])]
if df.empty:
    st.warning("No records match the current filters.")
    st.stop()

tabs = st.tabs(["Overview", "Trends", "Text Classification", "Association Rules",
                "Priority Rooms", "Recommendations", "Report and data"])

# priority + rules used by several tabs
prio_default = m.priority_table(df)
n_baskets_default, rules_default = run_rules(df, "Room + Month", 0.10, 0.5, 1.2)

# ----------------------------------------------------------- Overview
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", len(df))
    c2.metric("Colleges", df["building_name"].nunique())
    c3.metric("Months covered", df["month"].nunique())
    req_missing = int(df[["report_id", "timestamp", "building_name", "room_number", "issue_description",
                          "category", "urgency_level", "resolution_status"]].isna().sum().sum())
    c4.metric("Missing values", req_missing)

    if check["passed"]:
        st.success(f"Data check passed: {check['records_clean']} records, no duplicates, no missing values in "
                   f"required fields, all categories standardized. The data is cleaned automatically when the app loads.")
    else:
        fixes = []
        if check["duplicates_removed"]: fixes.append(f"{check['duplicates_removed']} duplicate report(s) removed")
        if check["invalid_removed"]: fixes.append(f"{check['invalid_removed']} incomplete row(s) removed")
        if check["values_standardized"]: fixes.append(f"{check['values_standardized']} value(s) standardized")
        if check["resolved_without_days"]: fixes.append(f"{check['resolved_without_days']} resolved report(s) have no days_to_resolve")
        st.warning("Data check: cleaned automatically — " + "; ".join(fixes) + f". {check['records_clean']} records are used.")

    monthly = df.groupby("month").size()
    if len(monthly) >= 2:
        last, prev = monthly.iloc[-1], monthly.iloc[-2]
        delta = (last - prev) / prev * 100 if prev else 0
        st.metric(f"Reports in {monthly.index[-1]} (month to date, filtered)", int(last),
                  f"{delta:+.1f}% vs {monthly.index[-2]}", delta_color="inverse")

    c1, c2, c3 = st.columns(3)
    c1.metric("Open reports", int(df["is_open"].sum()))
    c2.metric("Critical reports", int((df["urgency_level"].astype(str) == "Critical").sum()))
    c3.metric("Avg days to resolve", f"{df['days_to_resolve'].mean():.1f}")

    st.subheader("Summary statistics (selected filters)")
    summ = (df.groupby("category").agg(reports=("report_id", "count"), open_reports=("is_open", "sum"),
                                       avg_days=("days_to_resolve", "mean"), median_days=("days_to_resolve", "median"),
                                       max_days=("days_to_resolve", "max")).round(1)
            .sort_values("reports", ascending=False).reset_index())
    st.dataframe(summ)

    a, b = st.columns(2)
    with a:
        cc = df["category"].value_counts().reset_index()
        cc.columns = ["category", "reports"]
        st.plotly_chart(px.bar(cc, x="reports", y="category", orientation="h", title="Reports by category"))
    with b:
        st.plotly_chart(px.pie(df, names="urgency_level", title="Urgency distribution",
                               category_orders={"urgency_level": m.URGENCY_ORDER}))

    with st.expander("Missing-value analysis and dataset columns"):
        miss = df[m.REQUIRED_COLUMNS].isna().sum().reset_index()
        miss.columns = ["column", "missing_values"]
        st.dataframe(miss)
        st.caption("Blank `days_to_resolve` is expected for reports that are still Pending or In Progress.")
    with st.expander("About this system (title, objectives and decisions supported)"):
        st.markdown(
            "**Title:** Classroom Facility Issue Pattern Mining and Maintenance Prioritization Using Text "
            "Classification and Association Rule Mining with an Interactive Decision Support Dashboard for "
            "Agusan del Sur State University\n\n"
            "**Decision-makers:** campus maintenance / physical plant office, college deans and facility coordinators.\n\n"
            "**Decisions supported:** which rooms to inspect first, which problem types need preventive maintenance, "
            "which problems should be repaired together, and how to allocate repair budget and staff.")
    if is_sample:
        st.info("Using the **sample dataset for prototype purposes**. Replace `data/classroom_issues.csv` with real "
                "ADSSU records before drawing conclusions.")

# -------------------------------------------------------------- Trends
with tabs[1]:
    a, b = st.columns(2)
    with a:
        wk = df.groupby("week").size().reset_index(name="reports")
        st.plotly_chart(px.line(wk, x="week", y="reports", markers=True, title="Weekly number of reports"))
    with b:
        mc = df.groupby(["month", "category"]).size().reset_index(name="reports")
        st.plotly_chart(px.bar(mc, x="month", y="reports", color="category", title="Monthly reports by category"))
    a, b = st.columns(2)
    with a:
        uu = df.groupby(["building_name", "urgency_level"], observed=True).size().reset_index(name="reports")
        st.plotly_chart(px.bar(uu, x="building_name", y="reports", color="urgency_level",
                               category_orders={"urgency_level": m.URGENCY_ORDER},
                               title="Reports by college and urgency"))
    with b:
        ad = df.groupby("category")["days_to_resolve"].mean().round(1).reset_index()
        st.plotly_chart(px.bar(ad, x="category", y="days_to_resolve", title="Average days to resolve by category"))
    heat = pd.crosstab(df["building_name"], df["category"])
    st.plotly_chart(px.imshow(heat, text_auto=True, aspect="auto", title="Heatmap: college vs. category"))
    rr = df.groupby("reporter_role").size().reset_index(name="reports")
    st.plotly_chart(px.bar(rr, x="reporter_role", y="reports", title="Reports by reporter role"))

    st.subheader("Drill-down")
    col_pick = st.selectbox("Choose a college", sorted(df["building_name"].unique()))
    sub = df[df["building_name"] == col_pick]
    room_pick = st.selectbox("Choose a room", ["All rooms"] + sorted(sub["room_number"].unique()))
    if room_pick != "All rooms":
        sub = sub[sub["room_number"] == room_pick]
    st.dataframe(sub[["report_id", "timestamp", "room_number", "reporter_role", "issue_description",
                      "category", "urgency_level", "resolution_status", "days_to_resolve"]]
                 .sort_values("timestamp", ascending=False))

# ---------------------------------------------------- Text Classification
with tabs[2]:
    st.markdown("**Question:** can a new issue report be categorized automatically from its text, "
                "so it reaches the right maintenance unit faster?")
    model_name = st.selectbox("Algorithm", ["Logistic Regression", "Linear SVM", "Naive Bayes"])
    res = run_classifier(full, model_name)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy (test set)", f"{res['accuracy']:.1%}")
    c2.metric("Macro precision", f"{res['precision']:.3f}")
    c3.metric("Macro recall", f"{res['recall']:.3f}")
    c4.metric("Macro F1", f"{res['f1']:.3f}")
    st.caption(f"Train/test split: {res['n_train']} / {res['n_test']} reports (80/20, stratified).")
    if res["cv"]:
        cv = res["cv"]
        st.write(f"**{cv['folds']}-fold cross-validation:** accuracy {cv['accuracy_mean']:.1%} "
                 f"(± {cv['accuracy_std']:.1%}), macro F1 {cv['f1_mean']:.3f} (± {cv['f1_std']:.3f})")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.imshow(res["confusion"], text_auto=True, aspect="auto",
                                  labels=dict(x="Predicted", y="Actual"), title="Confusion matrix (test set)"))
    with b:
        st.write("**Per-category results**")
        st.dataframe(res["report"])

    st.subheader("Interpretation: words that signal each category")
    st.dataframe(pd.DataFrame({k: ", ".join(v) for k, v in res["top_terms"].items()}.items(),
                              columns=["Category", "Most influential words"]))

    st.subheader("Try it: classify a new report")
    txt = st.text_area("Issue description", "Projector shows no signal and the Wi-Fi keeps disconnecting")
    if txt.strip():
        pred = res["model"].predict([txt])[0]
        st.success(f"Predicted category: **{pred}**")
        st.write("Suggested action:", m.CATEGORY_ACTIONS.get(pred, "-"))
    with st.expander("Why this method?"):
        st.markdown("Reports are short free-text descriptions, so **TF-IDF** turns words into weighted features and "
                    "**Logistic Regression / Linear SVM / Naive Bayes** are fast, interpretable classifiers for text. "
                    "Models are compared using accuracy, macro precision/recall/F1, a confusion matrix and k-fold cross-validation.")
    if is_sample:
        st.warning("With the sample dataset, accuracy looks very high because the descriptions are template-based. "
                   "Expect lower, more realistic scores with real reports.")

# ------------------------------------------------------ Association Rules
with tabs[3]:
    st.markdown("**Question:** which facility problems tend to appear together in the same room, "
                "so they can be inspected and repaired in one visit?")
    c1, c2, c3, c4 = st.columns(4)
    basket_by = c1.selectbox("A basket is…", ["Room + Month", "Room", "Report"],
                             help="Items reported together in the same room and month (or the room overall, or a single report).")
    min_sup = c2.slider("Min support", 0.01, 0.5, 0.10, 0.01)
    min_conf = c3.slider("Min confidence", 0.1, 1.0, 0.5, 0.05)
    min_lift = c4.slider("Min lift", 1.0, 5.0, 1.2, 0.1)
    n_baskets, rules = run_rules(df, basket_by, min_sup, min_conf, min_lift)
    st.caption(f"{n_baskets} baskets analysed. Facility items are extracted from the issue descriptions by keyword matching.")
    if rules.empty:
        st.info("No rules found. Lower the minimum support, confidence or lift.")
    else:
        top = rules.head(25)
        st.dataframe(top)
        st.plotly_chart(px.scatter(top, x="support", y="confidence", size="lift", color="lift",
                                   hover_data=["if_reported", "then_also_reported"],
                                   title="Rules: support vs. confidence (bubble size = lift)"))
        st.subheader("Interpretation of the strongest rules")
        for _, r in top.head(5).iterrows():
            st.markdown("- " + m.explain_rule(r))
        st.caption("Support = share of baskets with the items; confidence = how often the second item appears when the "
                   "first does; lift > 1 means the items appear together more than by chance.")

# ------------------------------------------------------- Priority Rooms
with tabs[4]:
    st.markdown("**Question:** which rooms should maintenance visit first?")
    st.write("Priority score (0–100) combines urgency points, open reports, report frequency and average days to "
             "resolve. Adjust the weights to match office policy.")
    w1, w2, w3, w4 = st.columns(4)
    wu = w1.slider("Urgency", 0.0, 1.0, 0.35, 0.05)
    wo = w2.slider("Open reports", 0.0, 1.0, 0.30, 0.05)
    wf = w3.slider("Report frequency", 0.0, 1.0, 0.20, 0.05)
    wd = w4.slider("Avg days to resolve", 0.0, 1.0, 0.15, 0.05)
    tot = wu + wo + wf + wd
    weights = (wu / tot, wo / tot, wf / tot, wd / tot) if tot > 0 else (0.35, 0.30, 0.20, 0.15)
    prio = m.priority_table(df, weights=weights)

    lv = prio["priority_level"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("Immediate", int(lv.get("Immediate", 0)))
    c2.metric("Schedule soon", int(lv.get("Schedule soon", 0)))
    c3.metric("Routine", int(lv.get("Routine", 0)))
    top_n = st.slider("Show top N rooms", 5, min(30, len(prio)), min(10, len(prio))) if len(prio) > 5 else len(prio)
    st.plotly_chart(px.bar(prio.head(top_n), x="priority_score", y="room_number", color="priority_level",
                           orientation="h", hover_data=["building_name", "reports", "open_reports", "main_category"],
                           title="Top priority rooms").update_yaxes(autorange="reversed"))
    st.dataframe(prio.head(top_n)[["room_number", "building_name", "reports", "open_reports", "critical",
                                   "avg_days", "main_category", "priority_score", "priority_level",
                                   "recommended_action"]])

# ------------------------------------------------------ Recommendations
with tabs[5]:
    st.subheader("1. What patterns can be discovered from the data?")
    for line in m.build_insights(df, prio_default, rules_default):
        st.markdown("- " + line)

    st.subheader("2. What do these findings mean for ADSSU?")
    topcat = df["category"].value_counts().idxmax()
    st.markdown(
        f"- Most maintenance demand comes from **{topcat}** problems, so planning for this category has the largest effect.\n"
        "- Rooms with many open or Critical reports are where unresolved problems accumulate, which can disrupt classes and create safety risks.\n"
        "- Problems that appear together (association rules) can be inspected in one visit, reducing repeat trips.\n"
        "- Automatic classification can route new reports to the correct unit and reduce delays in sorting.")

    st.subheader("3. How can the findings support decisions?")
    st.markdown("**Rooms to act on first**")
    for _, r in prio_default.head(5).iterrows():
        st.markdown(f"- **{r['room_number']}** ({r['building_name']}), score {r['priority_score']} — "
                    f"{r['reports']} reports, {r['open_reports']} open. Main issue: *{r['main_category']}*. "
                    f"{r['recommended_action']}")
    st.markdown("**Category-level planning**")
    cat_prio = (df.groupby("category").agg(reports=("report_id", "count"), open_reports=("is_open", "sum"),
                                           avg_days=("days_to_resolve", "mean")).round(1)
                .sort_values("reports", ascending=False).reset_index())
    cat_prio["suggested_decision"] = cat_prio["category"].map(m.CATEGORY_ACTIONS)
    st.dataframe(cat_prio)
    if len(rules_default):
        st.markdown("**Bundle repairs that occur together**")
        for _, r in rules_default.head(3).iterrows():
            st.markdown(f"- Inspect **{r['then_also_reported']}** whenever **{r['if_reported']}** is reported.")
    st.caption("These are decision-support suggestions. Final decisions remain with the maintenance office.")

# ----------------------------------------------------- Report and data
with tabs[6]:
    clf_res = run_classifier(full, "Logistic Regression")
    text = m.build_report_text(df, prio_default, clf_res, rules_default)
    st.subheader("Downloadable summary")
    st.text(text)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download summary (.txt)", text, "classroom_issue_summary.txt")
    c2.download_button("Download priority rooms (.csv)", prio_default.to_csv(index=False), "priority_rooms.csv")
    c3.download_button("Download filtered data (.csv)",
                       df.drop(columns=["items", "date", "month", "week", "is_open"]).to_csv(index=False),
                       "filtered_reports.csv")
    st.subheader("Data (selected filters)")
    st.dataframe(df.drop(columns=["items", "date", "month", "week", "is_open"]))
