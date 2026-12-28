"""
Canonical category and subcategory definitions (pure Python, no ML framework imports).
"""

CATEGORY_HIERARCHY = {
    "plants": (
        "Plants",
        [
            ("healthy_plant", "Healthy Plant"),
            ("diseased_plant", "Diseased Plant"),
            ("flower", "Flower"),
            ("tree", "Tree"),
            ("leaf", "Leaf"),
        ],
    ),
    "animals": (
        "Animals",
        [
            ("dog", "Dog"),
            ("cat", "Cat"),
            ("bird", "Bird"),
            ("elephant", "Elephant"),
            ("horse", "Horse"),
        ],
    ),
    "waste": (
        "Waste",
        [
            ("plastic", "Plastic"),
            ("paper", "Paper"),
            ("metal", "Metal"),
            ("glass", "Glass"),
            ("organic_waste", "Organic Waste"),
        ],
    ),
    "vehicles": (
        "Vehicles",
        [
            ("car", "Car"),
            ("bus", "Bus"),
            ("bike", "Bike"),
            ("truck", "Truck"),
            ("bicycle", "Bicycle"),
        ],
    ),
    "medical_images": (
        "Medical Images",
        [
            ("chest_x_ray", "Chest X-ray"),
            ("normal_chest_x_ray", "Normal Chest X-ray"),
            ("pneumonia_chest_x_ray", "Pneumonia Chest X-ray"),
        ],
    ),
}

CLASS_METADATA = [
    (main_key, sub_key, main_display, sub_display)
    for main_key, (main_display, sub_list) in CATEGORY_HIERARCHY.items()
    for sub_key, sub_display in sub_list
]

NUM_CLASSES = len(CLASS_METADATA)
INPUT_SIZE = (128, 128)
