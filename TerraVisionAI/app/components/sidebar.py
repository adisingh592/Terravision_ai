"""
sidebar.py
TerraVision AI - Sidebar Settings & Baseline Diagnostics Panel
"""

import os
import torch
import streamlit as st
from app.utils.generation import DEFAULT_APP_OUTPUT_DIR
from app.utils.database import clear_history, get_generation_count, DEFAULT_DB_PATH


def render_sidebar():
    """Renders application settings and hardware/model info in the sidebar."""
    with st.sidebar:
        st.markdown("### TerraVision AI")
        st.caption("From Schematic Maps to Satellite-Style Visuals")
        st.divider()

        st.markdown("#### Settings")

        cuda_avail = torch.cuda.is_available()
        device_options = ["Auto", "CUDA", "CPU"]
        device_choice = st.selectbox(
            "Compute Device",
            options=device_options,
            index=0,
            help="Auto selects NVIDIA CUDA GPU when available and falls back to CPU.",
        )
        if device_choice == "CUDA" and not cuda_avail:
            st.warning("CUDA GPU not detected. CPU fallback will be used.")

        output_format = st.selectbox(
            "Output Format",
            options=["PNG", "JPEG"],
            index=0,
            help="Default format for saved and downloaded satellite-style outputs.",
        )

        output_dir = st.text_input(
            "Output Directory",
            value=DEFAULT_APP_OUTPUT_DIR,
            help="Local folder where generated images are stored.",
        ).strip() or DEFAULT_APP_OUTPUT_DIR

        preview_size = st.select_slider(
            "Image Preview Size (px)",
            options=[256, 384, 512],
            value=384,
            help="Display width for comparison previews (model generates native 256×256).",
        )

        st.divider()
        st.markdown("#### History Management")
        total_records = get_generation_count(DEFAULT_DB_PATH)
        st.caption(f"Stored history entries: **{total_records}**")

        confirm_clear = st.checkbox("Confirm clear all history records", value=False)
        if st.button("Clear History", disabled=not confirm_clear, width="stretch"):
            try:
                clear_history(DEFAULT_DB_PATH)
                st.session_state.pop("last_single_result", None)
                st.session_state.pop("last_batch_results", None)
                print("[DATABASE] Generation history cleared by user", flush=True)
                st.success("Generation history cleared.")
                st.rerun()
            except Exception as exc:
                print(f"[ERROR] Failed to clear history: {exc}", flush=True)
                st.error(f"Could not clear history: {exc}")

        st.divider()
        st.markdown("#### Baseline Model Info")
        st.markdown(
            """
            - **Architecture:** Pix2Pix (U-Net 256)
            - **Selected Checkpoint:** Epoch 73 (`best_model.pth`)
            - **Best Val L1:** `0.2292`
            - **Test PSNR / SSIM:** `15.57 dB` / `0.1674`
            """
        )
        st.caption(
            "Note: Outputs are AI-generated satellite-style visuals synthesized "
            "from schematic land-use maps."
        )

    return {
        "device_choice": device_choice,
        "output_format": output_format,
        "output_dir": output_dir,
        "preview_size": preview_size,
    }
