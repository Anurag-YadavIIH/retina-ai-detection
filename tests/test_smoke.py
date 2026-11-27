# tests/test_smoke.py
#
# End-to-end smoke tests: the web app answers a real prediction.
# Run from the project root with:
#
#     python -m pytest -q
#
# Needs the exported ONNX models in model/ (python export_onnx.py).

import base64
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("ENABLE_SEGMENTATION", "true")

import app as webapp  # noqa: E402
from utils.class_info import CLASS_NAMES  # noqa: E402

client = webapp.app.test_client()
SAMPLES = os.path.join("public", "static", "sample_images")


def post_image(name):
    with open(os.path.join(SAMPLES, name), "rb") as f:
        data = f.read()
    return client.post("/predict", data={"file": (io.BytesIO(data), name)},
                       content_type="multipart/form-data")


def is_jpeg_data_url(value):
    prefix = "data:image/jpeg;base64,"
    return (isinstance(value, str) and value.startswith(prefix)
            and base64.b64decode(value[len(prefix):])[:3] == b"\xff\xd8\xff")


def project_files():
    found = set()
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".pytest_cache"}]
        found.update(os.path.join(folder, f) for f in files)
    return found


def test_health():
    assert client.get("/health").status_code == 200


def test_static_files_are_served():
    assert client.get("/static/style.css").status_code == 200


def test_prediction_end_to_end():
    response = post_image("Severe.png")
    assert response.status_code == 200
    result = response.get_json()

    assert result["predicted_class"] in CLASS_NAMES
    assert set(result["all_scores"]) == set(CLASS_NAMES)
    assert abs(sum(result["all_scores"].values()) - 100) < 1.0
    assert 0 < result["confidence"] <= 100
    assert is_jpeg_data_url(result["heatmap_url"])

    if result["exudate_overlay_url"] is not None:
        assert is_jpeg_data_url(result["exudate_overlay_url"])
        assert 0 <= result["lesion_area_pct"] <= 100


def test_nothing_is_written_to_the_project():
    # Serverless hosts have a read-only filesystem, and uploads must not be kept.
    before = project_files()
    assert post_image("Mild.png").status_code == 200
    assert project_files() == before


def test_rejects_non_image_upload():
    response = client.post("/predict", data={"file": (io.BytesIO(b"not an image"), "notes.txt")},
                           content_type="multipart/form-data")
    assert response.status_code == 400
