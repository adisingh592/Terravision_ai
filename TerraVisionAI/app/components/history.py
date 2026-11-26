"""
history.py
TerraVision AI - Generation History Browser Component
"""

import os
from PIL import Image
import streamlit as st
from app.utils.database import list_generations, delete_generation_record, DEFAULT_DB_PATH
from app.components.image_comparison import render_comparison_view


def render_history_view(settings, db_path=DEFAULT_DB_PATH):
    """Displays stored SQLite generation records with comparison and download support."""
    st.markdown("#### Generation History")
    st.caption("Browse, inspect, compare, and download previously generated satellite-style visuals.")

    try:
        records = list_generations(limit=100, db_path=db_path)
    except Exception as exc:
        print(f"[ERROR] Database read failure: {exc}", flush=True)
        st.error(f"Failed to read generation history database: {exc}")
        return

    if not records:
        st.info("No generation history recorded yet. Generate an image in the Single or Batch tab to populate history.")
        return

    # Summary selection table
    options = {
        r["id"]: (
            f"#{r['id']} — {r['original_filename']} | "
            f"{r['timestamp']} | {r['duration_sec']:.2f}s | {r['device_used']}"
        )
        for r in records
    }

    selected_id = st.selectbox(
        "Select a previous generation to inspect",
        options=list(options.keys()),
        format_func=lambda rid: options[rid],
        key="history_selected_id",
    )

    selected = next((r for r in records if r["id"] == selected_id), records[0])

    # Action bar + details
    info_col, del_col = st.columns([4, 1])
    with info_col:
        st.markdown(
            f"**Record #{selected['id']}** &nbsp;|&nbsp; "
            f"**Timestamp:** `{selected['timestamp']}` &nbsp;|&nbsp; "
            f"**Duration:** `{selected['duration_sec']:.2f}s` &nbsp;|&nbsp; "
            f"**Device:** `{selected['device_used']}` &nbsp;|&nbsp; "
            f"**Checkpoint:** `{os.path.basename(selected['checkpoint_path'])}`"
        )
    with del_col:
        if st.button("Delete Record", key=f"del_hist_{selected['id']}", width="stretch"):
            try:
                delete_generation_record(selected["id"], db_path=db_path)
                print(f"[DATABASE] Deleted generation record #{selected['id']}", flush=True)
                st.success(f"Deleted record #{selected['id']}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not delete record: {exc}")

    orig_path = selected["original_path"]
    gen_path = selected["generated_path"]

    if not os.path.isfile(orig_path) or not os.path.isfile(gen_path):
        st.warning(
            "One or both image files for this history entry are missing on disk:\n"
            f"- Original: `{orig_path}`\n- Generated: `{gen_path}`"
        )
        return

    try:
        with Image.open(orig_path) as im_in:
            input_pil = im_in.convert("RGB")
        with Image.open(gen_path) as im_gen:
            generated_pil = im_gen.convert("RGB")
    except Exception as exc:
        st.error(f"Unable to open saved history images: {exc}")
        return

    render_comparison_view(
        input_pil=input_pil,
        generated_pil=generated_pil,
        original_filename=selected["original_filename"],
        generated_path=gen_path,
        duration_sec=selected["duration_sec"],
        device_used=selected["device_used"],
        output_format=selected.get("output_format", "PNG"),
        preview_size=settings["preview_size"],
        key_prefix=f"hist_{selected['id']}",
    )

    with st.expander(f"Recent History Table ({len(records)} records)", expanded=False):
        table_rows = [
            {
                "ID": r["id"],
                "Filename": r["original_filename"],
                "Input": f"{r['input_width']}x{r['input_height']}",
                "Output": f"{r['output_width']}x{r['output_height']}",
                "Format": r["output_format"],
                "Duration (s)": round(r["duration_sec"], 2),
                "Device": r["device_used"],
                "Timestamp": r["timestamp"],
            }
            for r in records
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)
