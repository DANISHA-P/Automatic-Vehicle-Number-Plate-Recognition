
import streamlit as st
import cv2
import pytesseract
import pandas as pd
import numpy as np
import re
import os

from datetime import datetime


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Vehicle Number Plate Recognition",
    page_icon="🚘",
    layout="wide"
)

st.title("🚘 Automatic Vehicle Number Plate Recognition")

st.write(
    "Upload a car or bike image to detect "
    "and recognize its registration number."
)


# ==========================================
# 2. TESSERACT CONFIGURATION
# ==========================================

TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ==========================================
# 3. INDIAN NUMBER PLATE VALIDATION
# ==========================================

def validate_plate(text):

    pattern = r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}$"

    return bool(re.fullmatch(pattern, text))


def clean_plate_text(text):

    text = text.upper()

    text = re.sub(r"[^A-Z0-9]", "", text)

    return text


# ==========================================
# 4. NUMBER PLATE DETECTION
# ==========================================

def detect_plate_candidates(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Noise reduction
    filtered = cv2.bilateralFilter(
        gray, 11, 17, 17
    )

    candidates = []

    image_area = image.shape[0] * image.shape[1]

    # Method 1: Horizontal morphological detection
    gradient = cv2.Sobel(
        filtered,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gradient = cv2.convertScaleAbs(gradient)

    gradient = cv2.GaussianBlur(
        gradient, (5, 5), 0
    )

    _, binary = cv2.threshold(
        gradient,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (17, 3)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    binary = cv2.erode(
        binary, None, iterations=1
    )

    binary = cv2.dilate(
        binary, None, iterations=2
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Method 2: Edge detection backup
    edges = cv2.Canny(
        filtered, 50, 180
    )

    edge_contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    all_contours = contours + edge_contours

    for contour in all_contours:

        x, y, w, h = cv2.boundingRect(contour)

        area = w * h

        if h == 0:
            continue

        ratio = w / float(h)

        if (
            area > max(800, image_area * 0.0005)
            and w >= 70
            and h >= 18
            and 2.0 <= ratio <= 6.5
        ):

            # Padding around plate
            pad_x = int(w * 0.08)
            pad_y = int(h * 0.20)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)

            x2 = min(
                image.shape[1],
                x + w + pad_x
            )

            y2 = min(
                image.shape[0],
                y + h + pad_y
            )

            # Candidate quality score
            score = area / (1 + abs(ratio - 4.0))

            candidates.append(
                (score, x1, y1, x2, y2)
            )

    # Sort candidates by score
    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # Remove highly overlapping duplicate boxes
    selected = []

    for candidate in candidates:

        _, x1, y1, x2, y2 = candidate

        duplicate = False

        for old in selected:

            _, ox1, oy1, ox2, oy2 = old

            ix1 = max(x1, ox1)
            iy1 = max(y1, oy1)

            ix2 = min(x2, ox2)
            iy2 = min(y2, oy2)

            intersection = max(0, ix2 - ix1) * max(
                0, iy2 - iy1
            )

            area1 = (x2 - x1) * (y2 - y1)
            area2 = (ox2 - ox1) * (oy2 - oy1)

            union = area1 + area2 - intersection

            iou = intersection / union if union else 0

            if iou > 0.60:
                duplicate = True
                break

        if not duplicate:
            selected.append(candidate)

        if len(selected) >= 10:
            break

    return selected


# ==========================================
# 5. IMAGE PREPROCESSING
# ==========================================

def preprocess_plate(crop):

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY
    )

    # Increase image size
    enlarged = cv2.resize(
        gray,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(enlarged)

    # Remove noise
    denoised = cv2.GaussianBlur(
        enhanced,
        (3, 3),
        0
    )

    # Otsu threshold
    _, otsu = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    return [
        enhanced,
        otsu,
        adaptive
    ]


# ==========================================
# 6. OCR TEXT EXTRACTION
# ==========================================

def read_plate(crop):

    processed_images = preprocess_plate(crop)

    best_text = ""
    best_confidence = 0
    best_score = -1

    for processed in processed_images:

        # Add white border
        bordered = cv2.copyMakeBorder(
            processed,
            20, 20, 20, 20,
            cv2.BORDER_CONSTANT,
            value=255
        )

        # Try different Tesseract modes
        for psm in [7, 6, 11]:

            config = (
                f"--oem 3 --psm {psm} "
                "-c tessedit_char_whitelist="
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            data = pytesseract.image_to_data(
                bordered,
                config=config,
                output_type=pytesseract.Output.DICT
            )

            words = []
            confidences = []

            for word, conf in zip(
                data["text"],
                data["conf"]
            ):

                word = clean_plate_text(word)

                try:
                    confidence = float(conf)
                except (ValueError, TypeError):
                    confidence = -1

                if word:

                    words.append(word)

                    if confidence >= 0:
                        confidences.append(confidence)

            text = "".join(words)

            if not text:
                continue

            confidence = (
                sum(confidences) / len(confidences)
                if confidences else 0
            )

            valid = validate_plate(text)

            # Give preference to valid formats
            score = confidence

            if valid:
                score += 1000

            if score > best_score:

                best_score = score
                best_text = text
                best_confidence = confidence

    return best_text, best_confidence


# ==========================================
# 7. UPLOAD VEHICLE IMAGE
# ==========================================

st.divider()

uploaded_file = st.file_uploader(
    "Upload a car or bike image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        image_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error("Unable to read the uploaded image.")

    else:

        st.subheader("Uploaded Vehicle Image")

        st.image(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        # ==================================
        # 8. RECOGNIZE NUMBER PLATE
        # ==================================

        if st.button(
            "🔍 Recognize Number Plate",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Detecting and reading number plate..."
                ):

                    candidates = detect_plate_candidates(
                        image
                    )

                    if not candidates:

                        st.warning(
                            "Number plate not detected. "
                            "Please upload a clear image."
                        )

                    else:

                        best_candidate = None
                        best_text = ""
                        best_confidence = 0
                        best_score = -1

                        # Try OCR on all candidates
                        for candidate in candidates:

                            _, x1, y1, x2, y2 = candidate

                            crop = image[
                                y1:y2,
                                x1:x2
                            ]

                            if crop.size == 0:
                                continue

                            text, confidence = read_plate(
                                crop
                            )

                            valid = validate_plate(text)

                            score = confidence

                            if valid:
                                score += 1000

                            if text and score > best_score:

                                best_score = score
                                best_candidate = candidate
                                best_text = text
                                best_confidence = confidence

                        # ==================================
                        # 9. DISPLAY DETECTION RESULT
                        # ==================================

                        if best_candidate is not None:

                            _, x1, y1, x2, y2 = best_candidate

                            crop = image[
                                y1:y2,
                                x1:x2
                            ]

                            result_image = image.copy()

                            cv2.rectangle(
                                result_image,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                3
                            )

                            col1, col2 = st.columns(2)

                            with col1:

                                st.image(
                                    cv2.cvtColor(
                                        result_image,
                                        cv2.COLOR_BGR2RGB
                                    ),
                                    caption="Detected Plate",
                                    use_container_width=True
                                )

                            with col2:

                                st.image(
                                    cv2.cvtColor(
                                        crop,
                                        cv2.COLOR_BGR2RGB
                                    ),
                                    caption="Cropped Plate",
                                    use_container_width=True
                                )

                            # ==================================
                            # 10. DISPLAY OCR RESULT
                            # ==================================

                            st.subheader(
                                "Recognition Result"
                            )

                            if best_text:

                                st.success(
                                    f"Extracted Number: {best_text}"
                                )

                                st.write(
                                    "OCR Confidence: "
                                    f"{best_confidence:.2f}%"
                                )

                                valid = validate_plate(
                                    best_text
                                )

                                if valid:

                                    st.success(
                                        "Indian number plate "
                                        "format: Valid"
                                    )

                                else:

                                    st.warning(
                                        "Number format could not "
                                        "be validated. "
                                        "Please verify manually."
                                    )

                                # ==================================
                                # 11. SAVE READING TO CSV
                                # ==================================

                                record = {

                                    "Date": datetime.now().strftime(
                                        "%Y-%m-%d"
                                    ),

                                    "Time": datetime.now().strftime(
                                        "%H:%M:%S"
                                    ),

                                    "Image": uploaded_file.name,

                                    "Number Plate": best_text,

                                    "Format Valid": valid,

                                    "OCR Confidence": round(
                                        best_confidence, 2
                                    )
                                }

                                df = pd.DataFrame(
                                    [record]
                                )

                                file_exists = os.path.exists(
                                    "plate_log.csv"
                                )

                                df.to_csv(
                                    "plate_log.csv",
                                    mode="a",
                                    header=not file_exists,
                                    index=False
                                )

                                st.success(
                                    "Reading saved successfully!"
                                )

                            else:

                                st.warning(
                                    "OCR could not read the "
                                    "number plate."
                                )

                                st.info(
                                    "Try another clear image "
                                    "with the full number plate visible."
                                )

                        else:

                            st.warning(
                                "Plate candidates were found, "
                                "but OCR could not read their text."
                            )

                            # Show best geometric candidate
                            _, x1, y1, x2, y2 = candidates[0]

                            crop = image[y1:y2, x1:x2]

                            st.image(
                                cv2.cvtColor(
                                    crop,
                                    cv2.COLOR_BGR2RGB
                                ),
                                caption="Best candidate crop"
                            )

            except pytesseract.TesseractNotFoundError:

                st.error(
                    "Tesseract OCR was not found. "
                    "Check its installation path."
                )

            except Exception as e:

                st.error(
                    f"An error occurred: {e}"
                )


# ==========================================
# 12. NUMBER PLATE READING HISTORY
# ==========================================

st.divider()

st.subheader(
    "📄 Number Plate Reading History"
)

if os.path.exists("plate_log.csv"):

    history = pd.read_csv(
        "plate_log.csv"
    )

    st.dataframe(
        history,
        use_container_width=True
    )

    with open(
        "plate_log.csv",
        "rb"
    ) as file:

        st.download_button(
            label="Download CSV Log",
            data=file,
            file_name="plate_log.csv",
            mime="text/csv"
        )

else:

    st.info(
        "No vehicle readings recorded yet."
    )


# ==========================================
# 13. APPLICATION FOOTER
# ==========================================

st.divider()

st.caption(
    "Automatic Vehicle Number Plate Recognition | "
    "Python | OpenCV | Tesseract OCR | Streamlit"
)

