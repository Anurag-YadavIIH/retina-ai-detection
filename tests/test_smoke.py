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
    response = post_image("idrid_55.jpg")
    assert response.status_code == 200
    result = response.get_json()

    assert result["predicted_class"] in CLASS_NAMES
    assert set(result["all_scores"]) == set(CLASS_NAMES)
    assert abs(sum(result["all_scores"].values()) - 100) < 1.0
    assert 0 < result["confidence"] <= 100
    assert is_jpeg_data_url(result["heatmap_url"])
    assert is_jpeg_data_url(result["original_url"])

    if result["exudate_overlay_url"] is not None:
        assert is_jpeg_data_url(result["exudate_overlay_url"])
        assert 0 <= result["lesion_area_pct"] <= 100


def test_nothing_is_written_to_the_project():
    # Serverless hosts have a read-only filesystem, and uploads must not be kept.
    before = project_files()
    assert post_image("idrid_65.jpg").status_code == 200
    assert project_files() == before


def test_rejects_non_image_upload():
    response = client.post("/predict", data={"file": (io.BytesIO(b"not an image"), "notes.txt")},
                           content_type="multipart/form-data")
    assert response.status_code == 400


def test_crop_to_fundus_removes_black_border():
    import numpy as np
    from utils.fundus import crop_to_fundus
    photo = np.zeros((300, 400, 3), np.uint8)
    photo[50:250, 100:300] = 120                      # the "eye"
    photo[10, 10] = 255                               # one noisy pixel in the border
    assert crop_to_fundus(photo).shape == (200, 200, 3)


def test_classifier_input_matches_training_size():
    import predict
    predict.load_model()
    assert predict._input_size in (224, 512)


def test_referral_advice_and_no_warnings_on_a_real_photo():
    result = post_image("idrid_55.jpg").get_json()
    ref = result["referable"]
    assert ref is not None and isinstance(ref["refer"], bool)
    assert 0 <= ref["probability"] <= 100 and ref["test_patients"] > 0
    assert result["quality_warnings"] == []


def test_quality_warnings_on_bad_photos():
    from PIL import Image, ImageEnhance, ImageFilter
    from utils.quality import warnings_for
    photo = Image.open(os.path.join(SAMPLES, "idrid_65.jpg")).convert("RGB")
    assert warnings_for(photo) == []
    assert any("colour photo" in w for w in warnings_for(photo.convert("L").convert("RGB")))
    assert any("dark" in w for w in warnings_for(ImageEnhance.Brightness(photo).enhance(0.2)))
    assert any("blurred" in w for w in warnings_for(photo.filter(ImageFilter.GaussianBlur(8))))


def test_serves_8bit_segmentation_model():
    # quantize_unet.py writes the 8-bit copy; vercel.json leaves the
    # full-precision file out of the deployment, so the copy must be used.
    from segmentation import seg_predict
    assert seg_predict.MODEL_PATH.name == "exudate_unet_int8.onnx"
    assert seg_predict.load_seg_model() is not None


def test_server_timing_header():
    # Per-stage timings for the browser's developer tools (utils/timing.py).
    response = post_image("idrid_65.jpg")
    assert response.status_code == 200
    header = response.headers.get("Server-Timing", "")
    for stage in ("total", "photo", "classifier", "heatmap", "quality", "unet", "overlay", "reply"):
        assert f"{stage};dur=" in header
    assert "env;desc=" in header


def test_grade_and_segmentation_as_separate_requests():
    # The page asks /predict without segmentation and /segment for the overlay.
    with open(os.path.join(SAMPLES, "idrid_55.jpg"), "rb") as f:
        data = f.read()
    grade = client.post("/predict", data={"file": (io.BytesIO(data), "a.jpg"), "segmentation": "separate"},
                        content_type="multipart/form-data")
    assert grade.status_code == 200
    body = grade.get_json()
    assert body["predicted_class"] in CLASS_NAMES and "exudate_overlay_url" not in body
    assert "unet;dur=" not in grade.headers["Server-Timing"]

    seg = client.post("/segment", data={"file": (io.BytesIO(data), "a.jpg")},
                      content_type="multipart/form-data")
    assert seg.status_code == 200
    body = seg.get_json()
    assert is_jpeg_data_url(body["exudate_overlay_url"]) and body["lesion_area_pct"] > 0
    assert "classifier;dur=" not in seg.headers["Server-Timing"]


def test_segment_rejects_non_images():
    response = client.post("/segment", data={"file": (io.BytesIO(b"hello"), "notes.txt")},
                           content_type="multipart/form-data")
    assert response.status_code == 400


def jpeg_upload(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_pictures_that_are_not_fundus_photos_get_no_grade():
    # A green, evenly lit picture (like the bamboo forest that once came back
    # as "Proliferative DR") and a greyscale copy of a real fundus photo.
    from PIL import Image
    green = Image.new("RGB", (600, 400), (70, 120, 40))
    grey = Image.open(os.path.join(SAMPLES, "idrid_65.jpg")).convert("L").convert("RGB")
    for picture in (green, grey):
        for route in ("/predict", "/segment"):
            response = client.post(route, data={"file": (jpeg_upload(picture), "x.jpg")},
                                   content_type="multipart/form-data")
            assert response.status_code == 422
            body = response.get_json()
            assert body["not_fundus"] is True and "predicted_class" not in body

    # The user can still ask for a grade; the warning then comes with it.
    response = client.post("/predict", data={"file": (jpeg_upload(grey), "x.jpg"), "force": "1"},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert any("colour photo" in w for w in response.get_json()["quality_warnings"])


def test_real_fundus_photos_pass_the_gate_even_when_dark_or_blurred():
    from PIL import Image, ImageEnhance, ImageFilter
    from utils.quality import fundus_problem
    photo = Image.open(os.path.join(SAMPLES, "idrid_75.jpg"))
    for picture in (photo, ImageEnhance.Brightness(photo).enhance(0.3), photo.filter(ImageFilter.GaussianBlur(8))):
        assert fundus_problem(picture) is None
