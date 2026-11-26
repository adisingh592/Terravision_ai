"""
image_comparison.py
TerraVision AI - Side-by-Side, Interactive Slider & Download Component
"""

import os
import uuid
import streamlit as st
from app.utils.image_processing import image_to_download_bytes, image_to_base64_data_uri


def render_before_after_slider(input_pil, generated_pil, display_px=420):
    """
    Renders a genuine working interactive image comparison slider using HTML5/CSS/JS
    with embedded base64 images. Allows dragging across Input Map and Generated Result.
    """
    left_uri = image_to_base64_data_uri(input_pil, max_display_px=display_px)
    right_uri = image_to_base64_data_uri(generated_pil, max_display_px=display_px)
    uid = uuid.uuid4().hex[:8]

    html_code = f"""
    <div style="display:flex; justify-content:center; font-family: sans-serif;">
      <div id="wrap-{uid}" style="position:relative; width:{display_px}px; height:{display_px}px;
           border-radius:10px; overflow:hidden; border:1px solid #CFD8D1;
           box-shadow:0 2px 8px rgba(0,0,0,0.08); user-select:none; background:#fff;">
        <!-- Base layer: AI-Generated Satellite-Style Output (Right) -->
        <img src="{right_uri}" alt="Generated Satellite-Style Image"
             style="position:absolute; top:0; left:0; width:100%; height:100%; object-fit:cover; display:block;" />
        <!-- Overlay layer: Input Schematic Map (Left), clipped by slider -->
        <div id="clip-{uid}" style="position:absolute; top:0; left:0; width:50%; height:100%; overflow:hidden;">
          <img src="{left_uri}" alt="Input Schematic Map"
               style="position:absolute; top:0; left:0; width:{display_px}px; height:{display_px}px;
                      max-width:none; object-fit:cover; display:block;" />
        </div>
        <!-- Divider line -->
        <div id="line-{uid}" style="position:absolute; top:0; left:50%; width:2px; height:100%;
             background:#FFFFFF; box-shadow:0 0 4px rgba(0,0,0,0.45); transform:translateX(-1px); pointer-events:none;">
          <div style="position:absolute; top:50%; left:50%; transform:translate(-50%,-50%);
               width:30px; height:30px; border-radius:50%; background:#2E6F40; color:#fff;
               border:2px solid #fff; display:flex; align-items:center; justify-content:center;
               font-size:13px; font-weight:700; box-shadow:0 2px 6px rgba(0,0,0,0.28);">
            &#8596;
          </div>
        </div>
        <!-- Labels -->
        <span style="position:absolute; top:10px; left:10px; background:rgba(24,35,29,0.78);
              color:#fff; font-size:11px; font-weight:600; padding:3px 8px; border-radius:6px; pointer-events:none;">
          Input Map
        </span>
        <span style="position:absolute; top:10px; right:10px; background:rgba(46,111,64,0.88);
              color:#fff; font-size:11px; font-weight:600; padding:3px 8px; border-radius:6px; pointer-events:none;">
          AI Satellite-Style
        </span>
        <!-- Accessible Range Input -->
        <input id="range-{uid}" type="range" min="0" max="100" value="50" aria-label="Image comparison slider"
               style="position:absolute; top:0; left:0; width:100%; height:100%; margin:0;
                      opacity:0; cursor:ew-resize; z-index:10;" />
      </div>
    </div>
    <script>
      (function() {{
        const slider = document.getElementById("range-{uid}");
        const clip = document.getElementById("clip-{uid}");
        const line = document.getElementById("line-{uid}");
        if (!slider || !clip || !line) return;
        function update(val) {{
          clip.style.width = val + "%";
          line.style.left = val + "%";
        }}
        slider.addEventListener("input", function(e) {{ update(e.target.value); }});
        slider.addEventListener("change", function(e) {{ update(e.target.value); }});
      }})();
    </script>
    """
    st.html(html_code, unsafe_allow_javascript=True)


def render_comparison_view(
    input_pil,
    generated_pil,
    original_filename,
    generated_path=None,
    duration_sec=None,
    device_used=None,
    output_format="PNG",
    preview_size=384,
    key_prefix="comp",
):
    """
    Displays Side-by-Side view, Interactive Slider, Full-Size Preview, and Download buttons.
    """
    view_mode = st.radio(
        "Comparison Mode",
        options=["Side-by-Side", "Interactive Slider", "Full-Size Preview"],
        horizontal=True,
        key=f"{key_prefix}_view_mode",
    )

    if view_mode == "Side-by-Side":
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown("**Input Schematic Map**")
            st.image(input_pil, width=preview_size)
            st.caption(f"Dimensions: {input_pil.width} × {input_pil.height} px")
        with col2:
            st.markdown("**AI-Generated Satellite-Style Image**")
            st.image(generated_pil, width=preview_size)
            st.caption(f"Dimensions: {generated_pil.width} × {generated_pil.height} px (Native Pix2Pix output)")
    elif view_mode == "Interactive Slider":
        st.caption("Drag horizontally across the image to compare the input schematic layout and AI-generated output.")
        slider_px = max(320, min(512, preview_size))
        render_before_after_slider(input_pil, generated_pil, display_px=slider_px)
    else:
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            st.markdown("**Full-Size Input Map**")
            st.image(input_pil, width="stretch")
            st.caption(f"{input_pil.width} × {input_pil.height} px")
        with col2:
            st.markdown("**Full-Size AI-Generated Output**")
            st.image(generated_pil, width="stretch")
            st.caption(f"{generated_pil.width} × {generated_pil.height} px")

    # Metadata strip
    meta_parts = [f"Source: `{original_filename}`"]
    if duration_sec is not None:
        meta_parts.append(f"Inference Time: `{duration_sec:.2f}s`")
    if device_used:
        meta_parts.append(f"Device: `{device_used}`")
    if generated_path:
        meta_parts.append(f"Saved: `{os.path.basename(generated_path)}`")
    st.markdown(" | ".join(meta_parts))

    # Download controls (actual generated output bytes, PNG default + optional JPEG)
    stem = os.path.splitext(os.path.basename(original_filename or "map"))[0]
    dl_col1, dl_col2, dl_col3 = st.columns([1.2, 1.2, 2.0])

    png_bytes, _ = image_to_download_bytes(generated_pil, "PNG")
    jpg_bytes, _ = image_to_download_bytes(generated_pil, "JPEG")

    with dl_col1:
        st.download_button(
            label="Download PNG (Default)",
            data=png_bytes,
            file_name=f"{stem}_satellite.png",
            mime="image/png",
            key=f"{key_prefix}_dl_png",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download JPEG",
            data=jpg_bytes,
            file_name=f"{stem}_satellite.jpg",
            mime="image/jpeg",
            key=f"{key_prefix}_dl_jpg",
            width="stretch",
        )
    with dl_col3:
        if generated_path:
            st.caption(f"Stored locally at `{generated_path}` (Default format: {output_format})")
