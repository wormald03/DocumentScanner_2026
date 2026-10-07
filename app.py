import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
from src.scanner import scan_document
from src.enhance import enhance_scan, draw_corners

st.set_page_config(page_title="Document Scanner", layout="wide")
st.title("📄 Document Scanner")
st.markdown("Upload a photo of any document — receipt, letter, form — and get a clean flat scan.")

# Sidebar options
st.sidebar.header("Options")
show_edges = st.sidebar.checkbox("Show detected corners", value=True)
enhance = st.sidebar.checkbox("Enhance output (black and white)", value=True)

uploaded_file = st.file_uploader(
    "Upload a photo", type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    # Convert uploaded file to OpenCV format
    # Streamlit gives us a PIL image, OpenCV needs a numpy array
    pil_image = Image.open(uploaded_file).convert("RGB")
    image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original")
        st.image(pil_image, use_container_width=True)

    # Run the scanner
    scanned, corners = scan_document(image)

    if scanned is None:
        st.error("No document detected. Try a photo with clearer contrast between the document and background.")

    else:
        # Show corners overlay if requested
        if show_edges and corners is not None:
            annotated = draw_corners(image, corners)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            with col1:
                st.subheader("Detected corners")
                st.image(annotated_rgb, use_container_width=True)

        # Apply enhancement if requested
        if enhance:
            output = enhance_scan(scanned)
        else:
            output = cv2.cvtColor(scanned, cv2.COLOR_BGR2RGB)

        with col2:
            st.subheader("Scanned output")
            st.image(output, use_container_width=True)

        # Download button
        os.makedirs("outputs/scans", exist_ok=True)
        output_pil = Image.fromarray(output)
        from io import BytesIO
        buf = BytesIO()
        output_pil.save(buf, format="PNG")
        st.download_button(
            label="Download scan as PNG",
            data=buf.getvalue(),
            file_name="scan_output.png",
            mime="image/png"
        )

else:
    st.info("Upload a photo to get started.")