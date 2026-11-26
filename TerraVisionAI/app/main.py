"""
main.py
TerraVision AI - Interactive Schematic-to-Satellite Web Application

Launch command:
    streamlit run app/main.py
"""

import os
import sys
import io
import zipfile
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.model_loader import get_generator
from app.utils.image_processing import validate_uploaded_image, image_to_download_bytes
from app.utils.generation import run_single_generation
from app.utils.database import get_generation_count, DEFAULT_DB_PATH
from app.components.sidebar import render_sidebar
from app.components.image_comparison import render_comparison_view
from app.components.history import render_history_view

st.set_page_config(
    page_title="TerraVision AI — Schematic-to-Satellite Renderer",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    if os.path.isfile(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_header():
    st.markdown(
        """
        <div class="tv-header">
          <h1 class="tv-title">TerraVision AI</h1>
          <p class="tv-tagline">From Schematic Maps to Satellite-Style Visuals</p>
          <p class="tv-subtitle">
            AI-powered schematic-to-satellite-style image generation using a trained Pix2Pix
            Conditional GAN (U-Net Generator).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_bar(model_info, model_error):
    c1, c2, c3, c4 = st.columns(4)
    total_hist = get_generation_count(DEFAULT_DB_PATH)

    if model_info is not None:
        with c1:
            st.markdown(
                f"""
                <div class="tv-status-card">
                  <div class="tv-status-label">Model Status</div>
                  <div class="tv-status-value"><span class="tv-badge-ok">Loaded & Ready</span></div>
                  <div class="tv-status-sub">Pix2Pix U-Net Generator (54.4M params)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            mode_badge = "CUDA GPU" if model_info["cuda_active"] else "CPU Fallback"
            st.markdown(
                f"""
                <div class="tv-status-card">
                  <div class="tv-status-label">Compute Device</div>
                  <div class="tv-status-value">{mode_badge}</div>
                  <div class="tv-status-sub">{model_info['device_label']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            val_str = f"Val L1: {model_info['val_loss_l1']:.4f}" if isinstance(model_info["val_loss_l1"], (int, float)) else ""
            st.markdown(
                f"""
                <div class="tv-status-card">
                  <div class="tv-status-label">Checkpoint</div>
                  <div class="tv-status-value">{model_info['checkpoint_name']}</div>
                  <div class="tv-status-sub">Epoch {model_info['epoch']} &middot; {val_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        with c1:
            st.markdown(
                """
                <div class="tv-status-card">
                  <div class="tv-status-label">Model Status</div>
                  <div class="tv-status-value"><span class="tv-badge-warn">Unavailable</span></div>
                  <div class="tv-status-sub">Check checkpoint path</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="tv-status-card">
                  <div class="tv-status-label">Compute Device</div>
                  <div class="tv-status-value">Pending</div>
                  <div class="tv-status-sub">Model not initialized</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="tv-status-card">
                  <div class="tv-status-label">Checkpoint</div>
                  <div class="tv-status-value">Missing / Error</div>
                  <div class="tv-status-sub">See details below</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c4:
        st.markdown(
            f"""
            <div class="tv-status-card">
              <div class="tv-status-label">Generation History</div>
              <div class="tv-status-value">{total_hist} Saved</div>
              <div class="tv-status-sub">SQLite Local Registry</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if model_error:
        st.error(f"Model initialization error: {model_error}")
    elif model_info and model_info.get("warning"):
        st.warning(model_info["warning"])

    st.write("")


def render_single_generation_tab(settings, model_ready):
    st.markdown("#### Upload Schematic Map")
    uploaded_file = st.file_uploader(
        "Drag and drop a schematic land-use or road map (PNG, JPG, JPEG, WebP)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
        key="single_uploader",
    )

    # Optional convenience: load an actual held-out test map for real model inference
    test_maps_dir = os.path.join(PROJECT_ROOT, "dataset", "test", "maps")
    sample_bytes = None
    sample_name = None
    if os.path.isdir(test_maps_dir):
        sample_files = sorted(f for f in os.listdir(test_maps_dir) if f.lower().endswith((".jpg", ".png")))
        if sample_files:
            with st.expander("Or select a held-out test map from dataset/test/maps/", expanded=False):
                chosen_sample = st.selectbox("Test Map Sample", options=sample_files, key="sample_select")
                if st.button("Load Selected Test Map", key="load_sample_btn"):
                    sample_path = os.path.join(test_maps_dir, chosen_sample)
                    with open(sample_path, "rb") as f:
                        st.session_state["loaded_sample_bytes"] = f.read()
                    st.session_state["loaded_sample_name"] = chosen_sample

    if uploaded_file is not None:
        active_bytes = uploaded_file.getvalue()
        active_name = uploaded_file.name
        # Clear loaded sample if user uploaded a file
        st.session_state.pop("loaded_sample_bytes", None)
        st.session_state.pop("loaded_sample_name", None)
    elif "loaded_sample_bytes" in st.session_state:
        active_bytes = st.session_state["loaded_sample_bytes"]
        active_name = st.session_state["loaded_sample_name"]
    else:
        active_bytes = None
        active_name = None

    if active_bytes is not None:
        try:
            preview_pil, meta = validate_uploaded_image(active_bytes, active_name)
        except ValueError as val_err:
            print(f"[ERROR] Invalid uploaded image ({active_name}): {val_err}", flush=True)
            st.error(f"Invalid image: {val_err}")
            return

        left_col, right_col = st.columns([1, 1.3], gap="large")
        with left_col:
            st.markdown("**Uploaded Map Preview**")
            st.image(preview_pil, width=min(settings["preview_size"], 384))
            st.markdown(
                f"""
                <div class="tv-meta-row">
                  <strong>File:</strong> {meta['filename']}<br/>
                  <strong>Size:</strong> {meta['size_human']} &nbsp;|&nbsp;
                  <strong>Dimensions:</strong> {meta['width']} × {meta['height']} px &nbsp;|&nbsp;
                  <strong>Format:</strong> {meta['format']} ({meta['mode']})
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            st.markdown("**Generate Satellite-Style Visual**")
            st.write(
                "Click below to translate this schematic layout into an AI-generated "
                "satellite-style image using the trained Pix2Pix Generator."
            )
            generate_clicked = st.button(
                "Generate Satellite-Style Image",
                type="primary",
                disabled=not model_ready,
                width="stretch",
                key="single_generate_btn",
            )

            if generate_clicked:
                with st.status("Running TerraVision AI Generation...", expanded=True) as status_box:
                    status_placeholder = st.empty()

                    def on_stage(msg):
                        status_placeholder.write(f"• {msg}")

                    try:
                        result = run_single_generation(
                            file_bytes=active_bytes,
                            filename=active_name,
                            device_choice=settings["device_choice"],
                            output_format=settings["output_format"],
                            output_dir=settings["output_dir"],
                            status_callback=on_stage,
                        )
                        st.session_state["last_single_result"] = result
                        status_box.update(
                            label=f"Generation complete in {result['duration_sec']:.2f}s!",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as exc:
                        status_box.update(label="Generation failed", state="error", expanded=True)
                        st.error(f"Generation failed: {exc}")
                        return

    # Render latest single result if available
    if "last_single_result" in st.session_state:
        res = st.session_state["last_single_result"]
        st.divider()
        st.markdown("#### Visual Comparison & Download")
        render_comparison_view(
            input_pil=res["input_pil"],
            generated_pil=res["generated_pil"],
            original_filename=res["original_filename"],
            generated_path=res["generated_path"],
            duration_sec=res["duration_sec"],
            device_used=res["device_used"],
            output_format=res["output_format"],
            preview_size=settings["preview_size"],
            key_prefix=f"single_{res['record_id']}",
        )


def render_batch_generation_tab(settings, model_ready):
    st.markdown("#### Upload Multiple Schematic Maps")
    st.caption(
        "Images are processed sequentially one-by-one to prevent GPU out-of-memory errors "
        "on 6 GB VRAM hardware."
    )

    uploaded_files = st.file_uploader(
        "Drag and drop multiple schematic map images (PNG, JPG, JPEG, WebP)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if uploaded_files:
        st.info(f"Selected **{len(uploaded_files)}** file(s) for sequential batch generation.")
        if st.button(
            f"Generate {len(uploaded_files)} Satellite-Style Image(s)",
            type="primary",
            disabled=not model_ready,
            key="batch_generate_btn",
        ):
            total = len(uploaded_files)
            progress_bar = st.progress(0, text=f"Starting batch generation (0/{total})...")
            status_text = st.empty()
            batch_results = []
            failures = []

            for idx, uf in enumerate(uploaded_files, start=1):
                status_text.markdown(f"**Processing Image {idx}/{total}:** `{uf.name}`")
                print(f"[INFERENCE] Batch Image {idx}/{total}: {uf.name}", flush=True)
                try:
                    res = run_single_generation(
                        file_bytes=uf.getvalue(),
                        filename=uf.name,
                        device_choice=settings["device_choice"],
                        output_format=settings["output_format"],
                        output_dir=settings["output_dir"],
                    )
                    batch_results.append(res)
                except Exception as exc:
                    print(f"[ERROR] Batch item '{uf.name}' failed: {exc}", flush=True)
                    failures.append((uf.name, str(exc)))

                progress_bar.progress(idx / total, text=f"Image {idx}/{total} processed")

            st.session_state["last_batch_results"] = batch_results
            st.session_state["last_batch_failures"] = failures
            status_text.markdown(
                f"**Batch Complete:** {len(batch_results)} succeeded, {len(failures)} failed."
            )

    if "last_batch_results" in st.session_state:
        results = st.session_state["last_batch_results"]
        failures = st.session_state.get("last_batch_failures", [])

        if failures:
            for fname, err in failures:
                st.error(f"Failed `{fname}`: {err}")

        if results:
            st.divider()
            st.markdown(f"#### Batch Results ({len(results)} Generated)")

            # ZIP archive download of all generated images
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for res in results:
                    img_bytes, fmt = image_to_download_bytes(res["generated_pil"], settings["output_format"])
                    ext = "jpg" if fmt == "JPEG" else "png"
                    stem = os.path.splitext(os.path.basename(res["original_filename"]))[0]
                    zf.writestr(f"{stem}_satellite.{ext}", img_bytes)

            st.download_button(
                label=f"Download All {len(results)} Images (ZIP)",
                data=zip_buf.getvalue(),
                file_name="terravision_batch_outputs.zip",
                mime="application/zip",
                key="batch_zip_dl",
            )

            for i, res in enumerate(results, start=1):
                with st.expander(
                    f"Image {i}/{len(results)}: {res['original_filename']} ({res['duration_sec']:.2f}s)",
                    expanded=(i == 1),
                ):
                    render_comparison_view(
                        input_pil=res["input_pil"],
                        generated_pil=res["generated_pil"],
                        original_filename=res["original_filename"],
                        generated_path=res["generated_path"],
                        duration_sec=res["duration_sec"],
                        device_used=res["device_used"],
                        output_format=res["output_format"],
                        preview_size=min(settings["preview_size"], 320),
                        key_prefix=f"batch_{res['record_id']}_{i}",
                    )


def main():
    inject_custom_css()
    render_header()

    settings = render_sidebar()

    model_info = None
    model_error = None
    try:
        model_info = get_generator(device_choice=settings["device_choice"])
    except Exception as exc:
        model_error = str(exc)

    render_status_bar(model_info, model_error)

    tab_single, tab_batch, tab_history = st.tabs(
        ["Single Map Generation", "Multiple Maps (Batch)", "Generation History"]
    )

    with tab_single:
        render_single_generation_tab(settings, model_ready=(model_info is not None))

    with tab_batch:
        render_batch_generation_tab(settings, model_ready=(model_info is not None))

    with tab_history:
        render_history_view(settings)


if __name__ == "__main__":
    main()
