"""EdgePlantX - offline plant disease assistant (Flask).

Run:   python app.py                (this computer only:  http://127.0.0.1:5000)
       python app.py --host 0.0.0.0 (other devices on the same Wi-Fi can open  http://<this-computer-ip>:5000)
Works with no internet. This is a demo server, not a production server.
"""
import argparse
import io

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from pipeline import EdgePlantXPipeline

MAX_UPLOAD_MB = 8
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
_pipe = None


def pipe():
    global _pipe
    if _pipe is None:
        _pipe = EdgePlantXPipeline()
    return _pipe


def _read_image():
    f = request.files.get("image")
    if f is None or f.filename == "":
        return None, "Please choose a photo of a leaf."
    data = f.read()
    try:
        Image.open(io.BytesIO(data)).verify()
    except (UnidentifiedImageError, OSError):
        return None, "That file is not a readable image. Use a JPG or PNG photo."
    return data, None


@app.route("/")
def index():
    return render_template("index.html", result=None, error=None, max_mb=MAX_UPLOAD_MB)


@app.route("/analyze", methods=["POST"])
def analyze():
    data, err = _read_image()
    if err:
        return render_template("index.html", result=None, error=err, max_mb=MAX_UPLOAD_MB), 400
    return render_template("index.html", result=pipe().analyze(data), error=None, max_mb=MAX_UPLOAD_MB)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data, err = _read_image()
    if err:
        return jsonify({"error": err}), 400
    res = pipe().analyze(data)
    if request.args.get("images") != "1":
        res.pop("images")
    return jsonify(res)


@app.route("/health")
def health():
    return jsonify({"ok": True, "classes": len(pipe().idx_to_class)})


@app.errorhandler(413)
def too_big(_):
    return render_template("index.html", result=None, error=f"The photo is larger than {MAX_UPLOAD_MB} MB. Use a smaller photo.", max_mb=MAX_UPLOAD_MB), 413


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    pipe()                      # load the models once at start-up, and fail early with a clear message
    print(f"\nEdgePlantX is running: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False)
