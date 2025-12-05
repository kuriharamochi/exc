import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import filters, morphology, restoration, segmentation, color
from sklearn.decomposition import PCA

st.set_page_config(page_title="Image Processing App", layout="wide")

st.title("ỨNG DỤNG XỬ LÝ ẢNH – MÔ PHỎNG 8 TUẦN THỊ GIÁC MÁY TÍNH")

uploaded = st.sidebar.file_uploader("Tải ảnh", type=["png", "jpg", "jpeg"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    st.sidebar.image(img, caption="Ảnh gốc", use_column_width=True)
else:
    st.warning("Vui lòng tải ảnh để tiếp tục!")
    st.stop()


# ===========================================================
# 8 TAB CHO 8 TUẦN
# ===========================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "Week 01 – Digital Imaging",
    "Week 02 – Point Processing",
    "Week 03 – Histogram Processing",
    "Week 04 – Spatial Filtering",
    "Week 05 – Frequency Domain",
    "Week 06 – PCA & Compression",
    "Week 07 – Restoration & Morphology",
    "Week 08 – Segmentation & JPEG (DCT)"
])

# ===========================================================
# WEEK 01 — BASIC DIGITAL IMAGING
# ===========================================================
with tab1:
    st.header("Week 01 – Digital Imaging Fundamentals")

    st.subheader("1. Ảnh xám")
    st.image(img_gray, use_column_width=True)

    st.subheader("2. Lấy mẫu")
    scale = st.slider("Scale", 0.1, 1.0, 0.5)
    sampled = cv2.resize(img_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    st.image(sampled, caption="Sampled image")

    st.subheader("3. Lượng tử hóa mức xám")
    L = st.slider("Số mức xám", 2, 256, 32)
    step = 256 // L
    quant = (img_gray // step) * step
    st.image(quant, caption=f"Quantized ({L} levels)")


# ===========================================================
# WEEK 02 — POINT PROCESSING
# ===========================================================
with tab2:
    st.header("Week 02 – Point Processing")

    st.subheader("1. Negative Image")
    neg = 255 - img_gray
    st.image(neg, caption="Negative Image")

    st.subheader("2. Log Transformation")
    log_img = np.uint8(20 * np.log1p(img_gray))
    st.image(log_img, caption="Log Transform")

    st.subheader("3. Power-Law (Gamma)")
    gamma = st.slider("Gamma", 0.1, 3.0, 1.0)
    pow_img = np.array(255 * (img_gray / 255) ** gamma, dtype=np.uint8)
    st.image(pow_img, caption="Gamma Correction")


# ===========================================================
# WEEK 03 — HISTOGRAM PROCESSING
# ===========================================================
with tab3:
    st.header("Week 03 – Histogram Processing")

    st.subheader("Histogram gốc")
    fig, ax = plt.subplots()
    ax.hist(img_gray.flatten(), bins=256, color='black')
    st.pyplot(fig)

    st.subheader("Histogram Equalization")
    eq = cv2.equalizeHist(img_gray)
    st.image(eq, caption="Equalized Image")

    st.subheader("CLAHE")
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(img_gray)
    st.image(cl, caption="CLAHE Result")


# ===========================================================
# WEEK 04 — SPATIAL FILTERING
# ===========================================================
with tab4:
    st.header("Week 04 – Spatial Filtering")

    st.subheader("1. Trung bình")
    mean = cv2.blur(img_gray, (5, 5))
    st.image(mean, caption="Mean Filter")

    st.subheader("2. Median")
    med = cv2.medianBlur(img_gray, 5)
    st.image(med, caption="Median Filter")

    st.subheader("3. Gaussian")
    gau = cv2.GaussianBlur(img_gray, (5, 5), 1)
    st.image(gau, caption="Gaussian Filter")

    st.subheader("4. Laplacian")
    lap = cv2.Laplacian(img_gray, cv2.CV_64F)
    st.image(np.uint8(np.abs(lap)), caption="Laplacian")


# ===========================================================
# WEEK 05 — FREQUENCY DOMAIN
# ===========================================================
with tab5:
    st.header("Week 05 – Frequency Domain")

    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    mag = 20 * np.log(np.abs(fshift))

    st.subheader("Magnitude Spectrum")
    st.image(mag, caption="Fourier Magnitude Spectrum")

    st.subheader("Lowpass Filter")
    rows, cols = img_gray.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    r = st.slider("Radius", 5, 200, 50)
    mask[crow-r:crow+r, ccol-r:ccol+r] = 1

    f_low = fshift * mask
    low_img = np.fft.ifft2(np.fft.ifftshift(f_low))
    low_img = np.abs(low_img)
    st.image(low_img, caption="Low Pass Result")


# ===========================================================
# WEEK 06 — PCA & COMPRESSION
# ===========================================================
with tab6:
    st.header("Week 06 – PCA Compression")

    k = st.slider("Số thành phần PCA", 1, 50, 10)

    img_flat = img_gray.reshape(-1, 1)
    pca = PCA(n_components=1)
    pca_img = pca.fit_transform(img_gray)
    restored = pca.inverse_transform(pca_img)

    st.subheader("Ảnh sau PCA")
    st.image(restored, caption="PCA Restored Image")


# ===========================================================
# WEEK 07 — RESTORATION & MORPHOLOGY
# ===========================================================
with tab7:
    st.header("Week 07 – Restoration & Morphology")

    st.subheader("1. Thêm nhiễu Gaussian")
    noisy = img_gray + 20 * np.random.randn(*img_gray.shape)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    st.image(noisy, caption="Noisy Image")

    st.subheader("2. Wiener Filter (skimage)")
    wien = restoration.wiener(noisy, psf=np.ones((5, 5)) / 25)
    st.image(wien, caption="Wiener Filter")

    st.subheader("3. Morphology – Opening & Closing")
    kernel = morphology.square(5)
    opened = morphology.opening(img_gray, kernel)
    closed = morphology.closing(img_gray, kernel)

    st.image(opened, caption="Opening")
    st.image(closed, caption="Closing")


# ===========================================================
# WEEK 08 — SEGMENTATION & JPEG (DCT)
# ===========================================================
with tab8:
    st.header("Week 08 – Segmentation & JPEG DCT")

    st.subheader("1. Otsu Thresholding")
    thresh = filters.threshold_otsu(img_gray)
    bw = img_gray > thresh
    st.image(bw, caption="Otsu Result")

    st.subheader("2. K-means Segmentation")
    Z = img.reshape((-1, 3)).astype(np.float32)
    K = st.slider("Clusters", 2, 8, 3)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    ret, label, center = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    center = np.uint8(center)
    segmented = center[label.flatten()].reshape(img.shape)
    st.image(segmented, caption="K-means Segmentation")

    st.subheader("3. JPEG-like DCT Compression")
    imf = np.float32(img_gray) / 255.0
    dct = cv2.dct(imf)
    q = st.slider("Compression Level", 1, 50, 10)
    dct[np.abs(dct) < q] = 0
    restored = cv2.idct(dct)
    st.image(restored, caption="DCT Restored Image")
