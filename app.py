# app.py
#
# Flask web server: the bridge between the frontend (HTML) and the models
# (predict.py for grading + heatmap, segmentation/seg_predict.py for
# hard-exudate segmentation).
#
# Run locally with:   python app.py   then visit http://localhost:5000
# Deployed on Vercel (vercel.json) or Render (Procfile / render.yaml).
#
# Every prediction reply carries a Server-Timing header with the time spent
# in each stage (browser developer tools, Network tab, Timing), used to see
# where the time goes on the hosting server.
#
# The server keeps nothing: each upload is written to a temporary file,
# analysed, and deleted before the response is sent. The heatmap and the
# lesion overlay come back inside the JSON as data URLs. This is required on
# serverless hosts such as Vercel (read-only filesystem, and a follow-up
# request for a saved image may reach a different instance), and it means
# visitors' eye photos are never stored.

import base64
import os
import tempfile

from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename

from predict import predict, load_model, ORT_THREADS
from utils import timing

# Exudate segmentation is a best-effort add-on: if its dependencies or model
# file are missing, the app must still work with classifier + heatmap only.
# Guard the import itself, so a failure here cannot stop the app starting.
try:
    from segmentation.seg_predict import segment_exudates
except Exception as e:
    print(f"Segmentation feature unavailable ({e}): running classifier-only.")

    def segment_exudates(image_path):
        return None

# ─────────────────────────────────────────────
# APP CONFIGURATION
# ─────────────────────────────────────────────

# Static files live in public/static/: Vercel serves public/ from its CDN at
# the same /static/... URLs, and Flask serves that folder when running
# locally or on Render.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    static_folder=os.path.join(PROJECT_ROOT, "public", "static"),
    static_url_path="/static",
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tiff"}

# The browser shrinks photos before uploading (templates/index.html), so
# real uploads are small. Vercel's free plan rejects request bodies above
# 4.5 MB before they reach this app; this limit covers local and Render use.
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# Load the classifier once at startup instead of inside the first request,
# so the first visitor does not wait for it and an out-of-memory failure
# shows up in the deploy logs rather than as an error for a visitor.
load_model()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def jpeg_data_url(jpeg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    """
    Expects: multipart/form-data POST with a file field named "file".
    Returns: JSON with the grade, confidence, class scores, the heatmap and
    (if segmentation is available) the lesion overlay as data URLs.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({
            "error": f"File type not allowed. Use: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        }), 400

    suffix = os.path.splitext(secure_filename(file.filename))[1] or ".img"
    fd, temp_path = tempfile.mkstemp(suffix=suffix)   # in /tmp, writable on Vercel
    os.close(fd)

    timing.start()
    try:
        with timing.stage("total"):
            file.save(temp_path)
            result = predict(temp_path)

            # Segmentation is best-effort: segment_exudates() already returns
            # None instead of raising; this try/except is defence in depth.
            exudate_overlay_url = None
            lesion_area_pct = None
            try:
                seg = segment_exudates(temp_path)
                if seg is not None:
                    exudate_overlay_url = jpeg_data_url(seg["overlay_jpeg"])
                    lesion_area_pct = seg["lesion_area_pct"]
            except Exception as e:
                print(f"Segmentation error (ignored, classifier results still returned): {e}")

            with timing.stage("reply"):
                response = jsonify({
                    "success":             True,
                    "predicted_class":     result["predicted_class"],
                    "label":               result["label"],
                    "confidence":          result["confidence"],
                    "all_scores":          result["all_scores"],
                    "description":         result["description"],
                    "color":               result["color"],
                    "heatmap_url":         jpeg_data_url(result["heatmap_jpeg"]),
                    "original_url":        jpeg_data_url(result["original_jpeg"]),
                    "exudate_overlay_url": exudate_overlay_url,
                    "lesion_area_pct":     lesion_area_pct,
                    "referable":           result.get("referable"),
                    "quality_warnings":    result.get("quality_warnings", []),
                })

        response.headers["Server-Timing"] = timing.header(ORT_THREADS)
        return response

    except Exception as e:
        # Full detail goes to the server log; visitors get a plain message.
        app.logger.exception("Prediction failed: %s", e)
        return jsonify({"error": "Could not analyse this image. Please try a different retinal photo."}), 500

    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model": "retina-ai-detection"})


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # debug=True: auto-reload on code changes. Not used in production,
    # where gunicorn (Render) or Vercel runs the app.
    app.run(debug=True, host="0.0.0.0", port=5000)
