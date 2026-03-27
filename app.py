"""
Flask backend for Neural Style Transfer Web App
"""

import os
import uuid
import json
import threading
import time
from pathlib import Path
from io import BytesIO
import base64

from flask import (
    Flask, request, jsonify, send_from_directory,
    render_template, send_file
)
from flask_cors import CORS
from PIL import Image
from werkzeug.utils import secure_filename

# ─── App Setup ───────────────────────────────────────────────────────────────

BASE_DIR    = Path(__file__).parent
UPLOAD_DIR  = BASE_DIR / 'uploads'
OUTPUT_DIR  = BASE_DIR / 'outputs'
STATIC_DIR  = BASE_DIR / 'static'
STYLE_DIR   = BASE_DIR / 'static' / 'styles'

for d in (UPLOAD_DIR, OUTPUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024   # 20 MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

# ─── In-Memory Job Store ──────────────────────────────────────────────────────
# {job_id: {status, progress, message, result_path, error}}

jobs: dict[str, dict] = {}


def allowed_file(filename: str) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def pil_to_base64(img: Image.Image, fmt='JPEG') -> str:
    buf = BytesIO()
    img.save(buf, format=fmt, quality=90)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ─── Background NST Worker ────────────────────────────────────────────────────

def nst_worker(job_id: str, content_path: str, style_path: str,
               style_weight: float, content_weight: float,
               epochs: int, steps: int):

    jobs[job_id]['status']  = 'running'
    jobs[job_id]['progress'] = 0

    def progress_cb(epoch, total, loss):
        pct = int((epoch / total) * 100)
        jobs[job_id]['progress'] = pct
        jobs[job_id]['message']  = f'Epoch {epoch}/{total} — loss: {loss:.2f}'

    try:
        # Lazy import so the model only loads when a job starts
        from nst_model import run_style_transfer

        content_pil = Image.open(content_path).convert('RGB')
        style_pil   = Image.open(style_path).convert('RGB')

        result_pil, _ = run_style_transfer(
            content_pil, style_pil,
            epochs=epochs,
            steps_per_epoch=steps,
            style_weight=style_weight,
            content_weight=content_weight,
            progress_cb=progress_cb,
        )

        out_name = f'{job_id}_result.jpg'
        out_path = OUTPUT_DIR / out_name
        result_pil.save(out_path, 'JPEG', quality=92)

        jobs[job_id]['status']      = 'done'
        jobs[job_id]['progress']    = 100
        jobs[job_id]['result_path'] = str(out_path)
        jobs[job_id]['result_b64']  = pil_to_base64(result_pil)
        jobs[job_id]['message']     = 'Style transfer complete!'

    except Exception as exc:
        jobs[job_id]['status']  = 'error'
        jobs[job_id]['error']   = str(exc)
        jobs[job_id]['message'] = f'Error: {exc}'
        import traceback
        traceback.print_exc()


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/styles', methods=['GET'])
def list_preset_styles():
    """Return preset style images bundled with the app."""
    presets = []
    if STYLE_DIR.exists():
        for f in sorted(STYLE_DIR.iterdir()):
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}:
                presets.append({
                    'id':   f.stem,
                    'name': f.stem.replace('_', ' ').title(),
                    'url':  f'/static/styles/{f.name}',
                })
    return jsonify(presets)


@app.route('/api/transfer', methods=['POST'])
def start_transfer():
    """
    Accepts multipart/form-data with:
      content_image  – uploaded content image file
      style_image    – uploaded style image file  (OR style_preset=<name>)
      style_weight   – float  (default 1e-2)
      content_weight – float  (default 1e4)
      epochs         – int    (default 10)
      steps          – int    (default 100)
    Returns {job_id}
    """

    # ── Content image ─────────────────────────────────────────────
    if 'content_image' not in request.files:
        return jsonify({'error': 'content_image is required'}), 400

    content_file = request.files['content_image']
    if not allowed_file(content_file.filename):
        return jsonify({'error': 'Unsupported content image format'}), 400

    # ── Style image ───────────────────────────────────────────────
    style_preset = request.form.get('style_preset')
    if style_preset:
        style_path_obj = STYLE_DIR / f'{style_preset}.jpg'
        if not style_path_obj.exists():
            # try other extensions
            for ext in ('png', 'jpeg', 'webp'):
                candidate = STYLE_DIR / f'{style_preset}.{ext}'
                if candidate.exists():
                    style_path_obj = candidate
                    break
            else:
                return jsonify({'error': f'Preset "{style_preset}" not found'}), 404
        style_path = str(style_path_obj)
    elif 'style_image' in request.files and request.files['style_image'].filename:
        style_file = request.files['style_image']
        if not allowed_file(style_file.filename):
            return jsonify({'error': 'Unsupported style image format'}), 400
        style_fname = secure_filename(f'{uuid.uuid4()}_{style_file.filename}')
        style_path  = str(UPLOAD_DIR / style_fname)
        style_file.save(style_path)
    else:
        return jsonify({'error': 'style_image or style_preset is required'}), 400

    # ── Save content ──────────────────────────────────────────────
    content_fname = secure_filename(f'{uuid.uuid4()}_{content_file.filename}')
    content_path  = str(UPLOAD_DIR / content_fname)
    content_file.save(content_path)

    # ── Params ────────────────────────────────────────────────────
    style_weight   = float(request.form.get('style_weight',   1e-2))
    content_weight = float(request.form.get('content_weight', 1e4))
    epochs         = int(request.form.get('epochs',           10))
    steps          = int(request.form.get('steps',            100))

    # Clamp for safety
    epochs = max(1, min(epochs, 30))
    steps  = max(10, min(steps, 200))

    # ── Create job ────────────────────────────────────────────────
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        'status':   'queued',
        'progress': 0,
        'message':  'Queued…',
        'result_b64': None,
        'error':    None,
    }

    t = threading.Thread(
        target=nst_worker,
        args=(job_id, content_path, style_path,
              style_weight, content_weight, epochs, steps),
        daemon=True,
    )
    t.start()

    return jsonify({'job_id': job_id})


@app.route('/api/status/<job_id>', methods=['GET'])
def job_status(job_id: str):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(jobs[job_id])


@app.route('/api/result/<job_id>', methods=['GET'])
def job_result(job_id: str):
    """Stream the result JPEG directly."""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    job = jobs[job_id]
    if job['status'] != 'done':
        return jsonify({'error': 'Not ready yet'}), 202
    return send_file(job['result_path'], mimetype='image/jpeg',
                     as_attachment=True,
                     download_name=f'stylized_{job_id[:8]}.jpg')


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_DEBUG', 'false').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug)
