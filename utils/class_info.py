# utils/class_info.py
#
# Class names, display labels and image constants shared by training,
# evaluation and the web app. Kept free of PyTorch imports on purpose: the
# web server serves ONNX models and must be able to read these without
# loading PyTorch (see predict.py).

# -------------------------------------------------------------------
# CLASS NAMES — must match your dataset folder names exactly.
# torchvision.datasets.ImageFolder assigns integer labels by sorting
# the folder names alphabetically, so this list (and its order) MUST
# mirror that alphabetical sort of the real "dataset/" subfolders:
#   Mild, Moderate, No_DR, Proliferate_DR, Severe
# This is also the order the currently-trained model/retina_model.pth
# was trained with — do not reorder this list without retraining.
# -------------------------------------------------------------------
CLASS_NAMES = ['Mild', 'Moderate', 'No_DR', 'Proliferate_DR', 'Severe']

# Map folder name → integer index (PyTorch needs numbers, not strings)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
# Result: {'Mild': 0, 'Moderate': 1, 'No_DR': 2, 'Proliferate_DR': 3, 'Severe': 4}

# -------------------------------------------------------------------
# HUMAN-READABLE DISPLAY NAMES
# Keyed by the real folder/CLASS_NAMES values above — used by the web
# app and predict.py so the UI never shows raw folder-name strings.
# -------------------------------------------------------------------
CLASS_LABELS = {
    'No_DR':          'Healthy (No DR)',
    'Mild':           'Mild DR',
    'Moderate':       'Moderate DR',
    'Severe':         'Severe DR',
    'Proliferate_DR': 'Proliferative DR',
}

# One clinical sentence per class, shown in the results card.
CLASS_DESCRIPTIONS = {
    'No_DR':          'No signs of diabetic retinopathy — the retina appears healthy.',
    'Mild':           'Mild nonproliferative diabetic retinopathy: microaneurysms present; routine monitoring advised.',
    'Moderate':       'Moderate nonproliferative diabetic retinopathy: more extensive retinal damage; closer follow-up and possible treatment recommended.',
    'Severe':         'Severe nonproliferative diabetic retinopathy: extensive hemorrhages and vascular abnormalities; urgent ophthalmology referral required.',
    'Proliferate_DR': 'Proliferative diabetic retinopathy: abnormal new blood vessel growth; immediate treatment critical to prevent vision loss.',
}

# Severity colour for the UI badge — hex values, not CSS colour names.
CLASS_COLORS = {
    'No_DR':          '#22c55e',
    'Mild':           '#84cc16',
    'Moderate':       '#f97316',
    'Severe':         '#ef4444',
    'Proliferate_DR': '#dc2626',
}

# -------------------------------------------------------------------
# IMAGE SIZE
# ResNet18 was designed for 224x224 images.
# This is the standard — do not change it.
# -------------------------------------------------------------------
IMAGE_SIZE = 224

# -------------------------------------------------------------------
# NORMALISATION CONSTANTS
# These exact numbers are the mean and std of the ImageNet dataset.
# ResNet18 was pre-trained on ImageNet, so we must use the same
# normalisation it expects. This is a standard constant — memorise it.
# -------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
