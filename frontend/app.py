"""DataMind AI interface.

Run from the project root:
    streamlit run frontend/app.py --server.maxUploadSize 20
"""

import io
import os

import pandas as pd
import streamlit as st
from api_client import ApiClient, ApiError, new_session_id
from formatting import profile_columns, step_tables

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
SUGGESTIONS = (
    "How many records are there?",
    "Are there any missing values?",
    "Are there duplicate rows?",
)

st.set_page_config(page_title="DataMind AI", page_icon="📊", layout="wide")

# session_state survives reruns. Streamlit reruns this whole script on every interaction.
state = st.session_state
state.setdefault("session_id", new_session_id())
state.setdefault("chats", {})  # dataset_id -> list of messages
api = ApiClient(API_URL, state.session_id)


def upload_panel() -> None:
    upload = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
    if upload is None:
        return
    if upload.size > 20 * 1024 * 1024:
        st.error("This file is larger than 20 MB. Choose a smaller file.")
        return

    content = upload.getvalue()
    sheet = None
    if upload.name.lower().endswith(".xlsx"):
        try:
            sheets = pd.ExcelFile(io.BytesIO(content), engine="openpyxl").sheet_names
        except Exception:  # openpyxl raises several types for corrupted files
            st.error("This Excel file cannot be opened. Save it again and re-upload.")
            return
        sheet = st.selectbox("Worksheet", sheets)

    if st.button("Upload dataset", type="primary"):
        try:
            created = api.upload(upload.name, content, sheet)
        except ApiError as exc:
            st.error(str(exc))
        else:
            state.selected = created["dataset_id"]
            st.success("Dataset uploaded.")


def dataset_picker(datasets: list[dict]) -> dict:
    by_id = {item["dataset_id"]: item for item in datasets}
    if state.get("selected") not in by_id:
        state.pop("selected", None)
    chosen = st.selectbox(
        "Dataset",
        list(by_id),
        format_func=lambda key: by_id[key]["name"],
        key="selected",
    )
    return by_id[chosen]


def show_answer(message: dict) -> None:
    reply = message["reply"]
    if reply["fallback_used"]:
        st.caption("The local model was unavailable or invalid, so keyword rules chose the tool.")
    if not reply["steps"]:
        st.text(reply["answer"])
    for step in reply["steps"]:
        if step["status"] != "ok":
            st.text(f"{step['tool_name']} failed: {step['error']}")
            continue
        # st.dataframe shows dataset values as plain data, never as Markdown or HTML
        for table in step_tables(step["data"]):
            st.dataframe(table, hide_index=True, use_container_width=True)
        if "executed_sql" in step["data"]:
            with st.expander("SQL query"):
                st.code(step["data"]["executed_sql"], language="sql")
    if reply["steps"]:
        with st.expander("How this was calculated"):
            st.json(
                [
                    {key: step[key] for key in ("tool_name", "arguments", "status")}
                    for step in reply["steps"]
                ]
            )
        with st.expander("Copy answer"):
            st.code(reply["answer"], language=None)
    for note in reply["notes"]:
        st.text(note)


def chat_view(dataset_id: str) -> None:
    history = state.chats.setdefault(dataset_id, [])
    typed = st.chat_input("Ask a question about this dataset")
    clicked = None
    if not history:
        st.write("Ask a question, or start with one of these.")
        for column, text in zip(st.columns(len(SUGGESTIONS)), SUGGESTIONS):
            if column.button(text, use_container_width=True):
                clicked = text

    question = typed or clicked
    if question:
        try:
            with st.spinner("Calculating. The first model response can take a minute."):
                reply = api.chat(dataset_id, question)
        except ApiError as exc:
            st.error(str(exc))
        else:
            history.append({"question": question, "reply": reply})

    for message in history:
        with st.chat_message("user"):
            st.text(message["question"])
        with st.chat_message("assistant"):
            show_answer(message)

    if history and st.button("Clear conversation"):
        history.clear()
        st.rerun()


def data_view(dataset_id: str) -> None:
    profile = api.profile(dataset_id)
    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{profile['row_count']:,}")
    metrics[1].metric("Columns", profile["column_count"])
    metrics[2].metric("Missing cells", f"{profile['missing_cell_count']:,}")
    metrics[3].metric("Duplicate rows", f"{profile['duplicate_row_count']:,}")

    st.subheader("Data quality observations")
    if not profile["warnings"]:
        st.write("No quality warnings were triggered.")
    for warning in profile["warnings"]:
        st.text(warning)

    st.subheader("Preview")
    n_rows = st.slider("Rows to show", 5, 50, 10)
    rows = api.preview(dataset_id, n_rows)["rows"]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.subheader("Column statistics")
    st.dataframe(profile_columns(profile), hide_index=True, use_container_width=True)

    if profile["correlations"]:
        st.subheader("Correlations (Pearson)")
        st.dataframe(pd.DataFrame(profile["correlations"]), use_container_width=True)


with st.sidebar:
    st.title("DataMind AI")
    if st.button("New conversation", use_container_width=True):
        state.chats = {}
    upload_panel()

try:
    datasets = api.list_datasets()
    if not datasets:
        st.header("Start with a dataset")
        st.write("Upload a CSV or Excel file in the sidebar to see its profile and ask questions.")
        st.stop()

    with st.sidebar:
        current = dataset_picker(datasets)
        st.caption(
            f"{current['row_count']:,} rows, {current['column_count']} columns, "
            f"{current['size_bytes'] / 1024:,.1f} KB"
        )
        if st.button("Delete dataset", use_container_width=True):
            api.delete(current["dataset_id"])
            state.chats.pop(current["dataset_id"], None)
            st.rerun()

    view = st.radio("View", ["Chat", "Data"], horizontal=True, label_visibility="collapsed")
    if view == "Chat":
        chat_view(current["dataset_id"])
    else:
        data_view(current["dataset_id"])
except ApiError as exc:
    st.error(str(exc))
