"""Streamlit analytical console. Live scoring exclusively uses the HTTP service."""

import json
import os
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError

from credit_risk.api.schemas import EXAMPLE, MAX_BATCH, Batch, Record
from credit_risk.data import BILLS, FINANCE, PAYS, STATUS

REPORTS = Path(os.environ.get("CREDIT_REPORTS", "reports"))
EVAL = REPORTS / "evaluation"
API = os.environ.get("CREDIT_API", "http://127.0.0.1:8000").rstrip("/")
PAGES = [
    "Overview",
    "Exploratory analysis",
    "Model comparison",
    "Individual assessment",
    "Batch analysis",
    "Threshold analysis",
    "Explainability & fairness",
]
st.set_page_config(page_title="Credit Risk Intelligence", page_icon="◈", layout="wide")
st.sidebar.title("Credit Risk Intelligence")
page = st.sidebar.radio("Workspace", PAGES)
st.sidebar.caption("Taiwan · April–September 2005\n\nEducational research prototype")
st.title(page)


def read(name):
    return json.loads((EVAL / name).read_text())


def csv(name):
    return pd.read_csv(EVAL / name)


def api(route, body):
    try:
        reply = httpx.post(API + route, json=body, timeout=30)
        reply.raise_for_status()
        return reply.json()
    except httpx.HTTPStatusError as err:
        detail = err.response.json().get("detail", err.response.status_code)
        st.error(f"API rejected the request ({err.response.status_code}). {detail}")
    except httpx.RequestError:
        st.error("Could not reach the prediction API. Check its address and service health.")
    return None


def chart(fig):
    fig.update_layout(
        margin={"l": 10, "r": 15, "t": 35, "b": 12},
        font_family="Inter, sans-serif",
        colorway=["#087b76", "#c25835", "#4d68a2", "#ad9436"],
    )
    st.plotly_chart(fig, width="stretch")


def assessment():
    preset = st.selectbox("Synthetic example", ["Regular payments", "Recent repayment delays"])
    record = EXAMPLE.copy()
    if preset.startswith("Recent"):
        record.update(LIMIT_BAL=60000, PAY_0=2, PAY_2=2, PAY_AMT1=0, BILL_AMT1=58000)
    with st.form("individual"):
        record["LIMIT_BAL"] = st.number_input(
            "Credit limit (NT$)", min_value=1, value=int(record["LIMIT_BAL"]), key=preset + "limit"
        )
        st.markdown("#### Six-month payment history")
        cols = st.columns(6)
        for i, (col, month) in enumerate(
            zip(cols, ["September", "August", "July", "June", "May", "April"])
        ):
            with col:
                st.markdown(f"**{month}**")
                for keys, label, kwargs in [
                    (STATUS, "Status code", {"min_value": -2, "max_value": 9}),
                    (BILLS, "Statement (NT$)", {}),
                    (PAYS, "Payment (NT$)", {"min_value": 0}),
                ]:
                    key = keys[i]
                    record[key] = st.number_input(
                        label, value=int(record[key]), key=preset + key, **kwargs
                    )
        submitted = st.form_submit_button("Assess example", type="primary")
    if submitted:
        response = api("/explain", Record.model_validate(record).model_dump())
        if response:
            pred = response["prediction"]
            cols = st.columns(3)
            cols[0].metric("Default probability", f"{pred['probability']:.1%}")
            cols[1].metric("Illustrative band", pred["risk_band"])
            cols[2].metric("Binary class", pred["predicted_class"])
            st.caption(f"Live release {pred['model_version']} · {response['interpretation']}")
            values = response["contributions"]
            top = values[:10]
            fig = go.Figure(
                go.Waterfall(
                    orientation="v",
                    x=["Base", "Other features", *[r["feature"] for r in reversed(top)], "Output"],
                    measure=["absolute", "relative", *(["relative"] * len(top)), "total"],
                    y=[
                        response["baseline"],
                        sum(r["contribution"] for r in values[10:]),
                        *[r["contribution"] for r in reversed(top)],
                        0,
                    ],
                )
            )
            fig.update_yaxes(title=response["units"])
            chart(fig)
            for col, key, title in zip(
                st.columns(2),
                ["increasing", "decreasing"],
                ["Risk-increasing factors", "Risk-decreasing factors"],
            ):
                col.subheader(title)
                col.dataframe(pd.DataFrame(response[key]), hide_index=True)


def batch_page():
    st.caption(
        f"Upload up to {MAX_BATCH} rows with the 19 original financial columns. Inputs stay in memory."
    )
    st.download_button(
        "Download example CSV", pd.DataFrame([EXAMPLE]).to_csv(index=False), "financial_example.csv"
    )
    file = st.file_uploader("Financial records", type="csv", max_upload_size=1)
    if file is None:
        return
    try:
        table = pd.read_csv(file)
        if sorted(table) != sorted(FINANCE):
            raise ValueError("The CSV must contain exactly the fields in the example.")
        payload = Batch.model_validate({"records": table.to_dict("records")}).model_dump()
    except (ValueError, ValidationError, pd.errors.ParserError, UnicodeError) as err:
        st.error(f"Invalid CSV. {str(err)[:500]}")
        return
    if st.button("Run batch", type="primary"):
        results = api("/predict/batch", payload)
        if results:
            frame = pd.DataFrame(results)
            st.dataframe(frame, hide_index=True)
            st.dataframe(frame.probability.describe().rename("Probability summary"))
            a, b = st.columns(2)
            with a:
                chart(
                    px.histogram(
                        frame, x="probability", nbins=20, title="Estimated default probability"
                    )
                )
            with b:
                chart(
                    px.bar(
                        frame.risk_band.value_counts()
                        .rename_axis("band")
                        .reset_index(name="customers"),
                        x="band",
                        y="customers",
                        title="Illustrative risk bands",
                    )
                )
            st.download_button("Download predictions", frame.to_csv(index=False), "predictions.csv")


if page == "Individual assessment":
    assessment()
elif page == "Batch analysis":
    batch_page()
elif not (EVAL / "metrics.json").exists():
    st.info("Run the full training and evaluation workflow to generate analytical reports.")
else:
    report = read("metrics.json")
    study = read("study.json")
    scores = report["metrics"]
    st.caption(f"Evaluated release {report['version']}")
    if page == "Overview":
        st.subheader("Next-payment default in a historical card portfolio")
        st.write(
            "Six monthly statements, payments and repayment codes describe a customer before the outcome window. The system estimates the probability of default on the next payment."
        )
        for col, (label, val) in zip(
            st.columns(4),
            [
                ("Test customers", f"{report['test_n']:,}"),
                ("ROC-AUC", f"{scores['roc_auc']:.3f}"),
                ("Average precision", f"{scores['average_precision']:.3f}"),
                ("Brier score", f"{scores['brier']:.3f}"),
            ],
        ):
            col.metric(label, val)
        bands = csv("bands.csv")
        a, b = st.columns([2, 1])
        with a:
            chart(
                px.bar(
                    bands,
                    x="band",
                    y=["observed", "mean_probability"],
                    barmode="group",
                    labels={"value": "Fraction", "band": "Illustrative band"},
                    title="Observed defaults and mean estimated probability",
                )
            )
        with b:
            st.subheader("Study design")
            st.write(
                f"{study['customers']:,} Taiwan card customers · {study['inputs']} financial inputs · {study['folds']} stratified training folds · separate selection, calibration and policy cohorts."
            )
            st.write(
                "UCI workbook → validated splits → CPU experiments → frozen package → FastAPI → dashboard."
            )
        st.info(
            "A single historical cohort cannot establish future performance or represent contemporary Indian borrowers. Financial features can encode demographic proxies. These scores are unsuitable for lending decisions."
        )
    elif page == "Exploratory analysis":
        st.markdown((REPORTS / "eda.md").read_text().split("\n\n", 1)[1])
        a, b = st.columns(2)
        with a:
            count = pd.read_csv(REPORTS / "training_target.csv")
            chart(px.bar(count, x="outcome", y="customers", title="Training outcome distribution"))
        with b:
            groups = pd.read_csv(REPORTS / "eda_groups.csv")
            key = st.selectbox("Financial grouping", groups.feature.unique())
            chart(
                px.bar(
                    groups[groups.feature.eq(key)],
                    x="group",
                    y="default_rate",
                    hover_data=["count"],
                    title="Observed default rate",
                )
            )
        tab1, tab2, tab3 = st.tabs(["Distributions", "Correlations", "Monthly histories"])
        for tab, img in zip([tab1, tab2, tab3], ["distributions", "correlation", "history"]):
            tab.image(str(REPORTS / "figures" / (img + ".png")), width="stretch")
    elif page == "Model comparison":
        df = csv("comparison.csv")
        st.dataframe(
            df[
                [
                    "label",
                    "cv_roc_auc_mean",
                    "cv_roc_auc_std",
                    "cv_average_precision_mean",
                    "val_brier",
                    "val_f1",
                    "fit_seconds",
                    "single_ms",
                    "size_bytes",
                ]
            ],
            hide_index=True,
        )
        selected = df.set_index("label").loc[
            st.selectbox("Selection-set confusion matrix at 0.50", df.label)
        ]
        chart(
            px.imshow(
                [[selected.val_tn, selected.val_fp], [selected.val_fn, selected.val_tp]],
                text_auto=True,
                x=["Predict 0", "Predict 1"],
                y=["Actual 0", "Actual 1"],
                color_continuous_scale="Teal",
            )
        )
        for tab, name in zip(
            st.tabs(
                ["ROC & precision–recall", "Cross-validation", "Calibration", "Frozen test policy"]
            ),
            ["ranking", "cross_validation", "calibration", "confusion"],
        ):
            tab.image(str(EVAL / (name + ".png")), width="stretch")
    elif page == "Threshold analysis":
        st.write(
            f"Explore the {study['split_sizes']['policy']:,}-customer policy validation cohort. Hypothetical costs per outcome are {study['cost']['fn']} per missed default, {study['cost']['fp']} per false alarm, {study['cost']['tp']} per true positive and {study['cost']['tn']} per true negative."
        )
        grid = csv("thresholds.csv")
        threshold = st.slider(
            "Classification threshold", 0.0, 1.0, float(scores["threshold"]), 0.005, format="%.3f"
        )
        row = grid.iloc[(grid.threshold - threshold).abs().argmin()]
        for col, key in zip(st.columns(6), ["precision", "recall", "f1", "fp", "fn", "cost"]):
            col.metric(
                key.upper() if key in ["fp", "fn", "f1"] else key.title(),
                f"{row[key]:.3f}" if key in ["precision", "recall", "f1"] else f"{row[key]:.0f}",
            )
        fig = px.line(
            grid, x="threshold", y=["precision", "recall", "f1"], labels={"value": "Score"}
        )
        fig.add_vline(x=threshold, line_dash="dot")
        chart(fig)
        chart(px.line(grid, x="threshold", y="cost", labels={"cost": "Hypothetical cost units"}))
    else:
        st.write(
            f"Attributions explain {report['explanation_units']}. They describe model behaviour and carry no causal interpretation."
        )
        for tab, name in zip(
            st.tabs(["Importance", "Beeswarm", "Dependence", "False positive", "False negative"]),
            ["importance", "beeswarm", "dependence", "false_positive", "false_negative"],
        ):
            if (EVAL / (name + ".png")).exists():
                tab.image(str(EVAL / (name + ".png")), width="stretch")
        st.subheader("Subgroup performance")
        fair = csv("fairness.csv")
        selected = st.selectbox("Audit attribute", fair.attribute.unique())
        st.dataframe(fair[fair.attribute.eq(selected)], hide_index=True)
        st.caption(
            "Rates are suppressed for groups below 50 customers or with only one outcome. Sampling uncertainty, historical coding and correlated financial proxies limit these comparisons."
        )
