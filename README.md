# 🎨 Artify — Neural Style Transfer Engine

Apply the artistic style of famous paintings to any image using deep learning.

Built with **TensorFlow / Keras (VGG19)**, **Flask**, and a hand-crafted editorial UI.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **VGG19 NST** | Content + style loss with Gram matrices & total variation regularisation |
| **6 built-in presets** | Starry Night, The Scream, The Great Wave, Kandinsky, Mosaic, Picasso |
| **Custom uploads** | Upload any painting as your style reference |
| **Adjustable params** | Style strength, content preservation, epochs, steps |
| **Async processing** | Background worker + live progress bar via polling |
| **One-click download** | Download the stylised JPEG directly |
| **Docker-ready** | Multi-stage Dockerfile + Compose |
| **Cloud deploy** | Render.com config included |

---

## 🚀 Quick Start

### 1 — Local Development

```bash
# Clone / enter project
cd neural-style-transfer

# Create virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download preset style paintings (public domain, ~6 MB total)
python download_styles.py

# Run the app
python app.py
```

Open **http://localhost:5000** in your browser.

---

### 2 — Docker (recommended for production)

```bash
# Build & start
docker compose up --build

# Or build manually
docker build -t artify-nst .
docker run -p 5000:5000 artify-nst
```

---

### 3 — Deploy to Render.com (free tier)

1. Push this repo to GitHub / GitLab.
2. On [render.com](https://render.com) → **New → Web Service** → connect your repo.
3. Render auto-detects `render.yaml` and configures the service.
4. First deploy takes ~5 min (TensorFlow install).
5. App is live at `https://artify-nst.onrender.com` (or your custom domain).

---

### 4 — Deploy to Heroku

```bash
heroku create artify-nst
heroku buildpacks:add heroku/python
git push heroku main
```

---

## 🧠 How Neural Style Transfer Works

```
Content Image  ─┐
                 ├─► VGG19 Feature Extractor ─► Loss Function ─► Optimiser ─► Stylised Image
Style Image    ─┘
```

1. **Content Loss** — Mean squared error between VGG19 feature maps of the generated image and the content image (`block5_conv2`).
2. **Style Loss** — Mean squared error between **Gram matrices** of five style layers, capturing texture statistics without spatial information.
3. **Total Variation Loss** — Penalises sharp pixel transitions to produce smooth, coherent images.
4. **Gradient descent** on the *pixel values* of the generated image (not the network weights).

### Layer Configuration

```python
CONTENT_LAYERS = ['block5_conv2']

STYLE_LAYERS = [
    'block1_conv1',   # fine textures
    'block2_conv1',   # patterns
    'block3_conv1',   # mid-level structure
    'block4_conv1',   # broader patterns
    'block5_conv1',   # high-level style
]
```

---

## ⚙️ API Reference

| Endpoint | Method | Description |
|---|---|---|
| `GET /` | GET | Serve the web UI |
| `GET /api/styles` | GET | List available preset styles |
| `POST /api/transfer` | POST | Start a style transfer job |
| `GET /api/status/<job_id>` | GET | Poll job progress |
| `GET /api/result/<job_id>` | GET | Download result JPEG |

### POST /api/transfer — Form Fields

| Field | Type | Default | Description |
|---|---|---|---|
| `content_image` | File | required | Your content image |
| `style_image` | File | — | Custom style image |
| `style_preset` | string | — | Preset name (e.g. `starry_night`) |
| `style_weight` | float | `1e-2` | Style loss weight |
| `content_weight` | float | `1e4` | Content loss weight |
| `epochs` | int | `10` | Training epochs (1–30) |
| `steps` | int | `100` | Steps per epoch (10–200) |

---

## 📁 Project Structure

```
neural-style-transfer/
├── app.py                  # Flask application & API routes
├── nst_model.py            # VGG19 Neural Style Transfer engine
├── download_styles.py      # One-time preset downloader
├── requirements.txt        # Python dependencies
├── Dockerfile              # Multi-stage Docker build
├── docker-compose.yml      # Docker Compose configuration
├── Procfile                # Heroku / Render process file
├── render.yaml             # Render.com deploy config
├── templates/
│   └── index.html          # Full-featured frontend UI
├── static/
│   └── styles/             # Preset painting images (auto-downloaded)
├── uploads/                # Temp storage for user uploads
└── outputs/                # Stylised result images
```

---

## 🖥️ Performance Notes

| Hardware | Typical Time (512px, 10 epochs × 100 steps) |
|---|---|
| Modern CPU (8-core) | ~8–15 min |
| Older CPU (4-core) | ~20–35 min |
| NVIDIA GPU (T4/V100) | ~40–90 sec |

**Tips for faster results:**
- Reduce **Epochs** to 5 and **Steps** to 50 for a quick preview (~25% quality).
- Use a GPU instance on Render/AWS/GCP for production speed.
- The first request is slower (TF model load + VGG19 weight download).

---

## 📄 License

MIT. Preset images are public domain (Wikimedia Commons).
