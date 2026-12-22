"""Local dashboard: run streamlit run app.py after training."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sentinel.model import explain, benchmark

st.set_page_config(page_title="SentinelFlow", page_icon="🛡️", layout="wide")
st.title("SentinelFlow")
st.caption("Network flow anomaly detection · research prototype")
artifact_dir = Path(st.sidebar.text_input("Local artifacts directory", "artifacts"))
st.sidebar.caption("Only use artifacts you trained yourself. Never load an untrusted model file.")
model_path = artifact_dir / "detector.joblib"
report_path = artifact_dir / "report.json"
if not model_path.is_file():
    st.info("Train a model first: python cli.py train --data data/demo.csv --holdout unseen_pattern")
    st.stop()
@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)
det = load_model(str(model_path), model_path.stat().st_mtime_ns)
tabs = st.tabs(["Model evaluation", "Analyze flows", "System benchmark"])
with tabs[0]:
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        m = report["test"]["hybrid"]
        a,b,c,d = st.columns(4)
        a.metric("Test precision", f"{m['precision']:.1%}")
        b.metric("Test recall", f"{m['recall']:.1%}")
        c.metric("Test F1", f"{m['f1']:.3f}")
        d.metric("Test false positives", f"{m['false_positive_rate']:.1%}")
        st.subheader("Model comparison")
        comp = pd.DataFrame(report["test"]).T
        st.dataframe(comp[["precision","recall","f1","false_positive_rate"]],use_container_width=True)
        st.bar_chart(comp[["precision","recall","f1"]])
        left,right = st.columns(2)
        with left:
            st.subheader("Hybrid confusion matrix")
            st.dataframe(pd.DataFrame([[m["tn"],m["fp"]],[m["fn"],m["tp"]]],
                      index=["Actual benign","Actual suspicious"],
                      columns=["Predicted benign","Predicted suspicious"]))
        with right:
            if "unseen_attack_recall" in report:
                st.subheader("Held-out category recall")
                st.bar_chart(pd.DataFrame.from_dict(report["unseen_attack_recall"],orient="index",columns=["Recall"]))
            else:
                st.caption("No attack category was held out during training.")
        with st.expander("Training configuration and full report"):
            st.json(report)
        if report["metadata"]["held_out_category"] == "unseen_pattern":
            st.warning("Synthetic demonstration results do not establish performance on real network traffic.")
    else:
        st.info("No report.json found in the selected artifact directory.")
with tabs[1]:
    st.subheader("Score network-flow CSV")
    st.caption("Upload a CSV with the trained feature schema. Label column is optional.")
    with st.expander("Required columns"):
        st.write(det.features)
    uploaded = st.file_uploader("Network-flow CSV",type=["csv"],key="flows")
    use_demo = st.checkbox("Use bundled synthetic demo",value=False)
    df = None
    try:
        if uploaded is not None: df = pd.read_csv(uploaded)
        elif use_demo: df = pd.read_csv("data/demo.csv")
        if df is not None and len(df):
            scored = det.predict(df)
            a,b,c = st.columns(3)
            a.metric("Flows",len(scored))
            b.metric("Flagged",int(scored.prediction.sum()))
            c.metric("Alert rate",f"{scored.prediction.mean():.1%}")
            st.dataframe(scored,use_container_width=True)
            st.download_button("Download predictions",scored.to_csv(index_label="row"),"predictions.csv","text/csv")
            st.subheader("Explain a prediction")
            n = st.number_input("Row number (zero-based)",min_value=0,max_value=len(df)-1,value=0,step=1)
            st.write(scored.iloc[int(n)].to_dict())
            st.dataframe(explain(det,df.iloc[[int(n)]]),use_container_width=True)
            st.caption("Signed score changes after replacing each feature separately with its training median. Positive drops suggest support for the original score; this is sensitivity analysis, not causal attribution.")
    except (ValueError, OSError) as error:
        st.error(str(error))
with tabs[2]:
    st.subheader("Inference performance")
    st.caption("Measures this Python process on your current hardware; it excludes flow capture.")
    batch = st.number_input("Batch size",min_value=1,max_value=4096,value=128,step=1)
    if df is None or not len(df):
        st.info("Select data in Analyze flows to run a benchmark.")
    elif st.button("Run benchmark",type="primary"):
        try:
            result = benchmark(det,df,int(batch))
            a,b,c = st.columns(3)
            a.metric("Flows / second", f"{result['throughput_rows_per_second']:,.0f}")
            b.metric("p95 batch delay", f"{result['p95_batch_latency_ms']:.2f} ms")
            c.metric("Sampled peak RSS", f"{result['sampled_peak_rss_mb']:.1f} MB")
            st.json(result)
        except ValueError as error:
            st.error(str(error))
