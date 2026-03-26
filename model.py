from ultralytics import YOLO
from label_studio_ml.model import LabelStudioMLBase
from urllib.parse import urlparse, parse_qs, unquote
import os

# IMPORTANT: l'ordre doit correspondre *exactement* aux classes utilisées pour entraîner ton modèle YOLO
CLASS_NAMES = [
    "American double fridge",
    "Chest freezer",
    "Coffee machine - small",
    "Coffee machine -medium",
    "Commercial fridge",
    "Cooker hood",
    "Cooker/oven",
    "Dishwasher",
    "Double cooker/oven",
    "Hob Cooker",
    "Microwave",
    "Mini fridge",
    "Oven",
    "Sink",
    "Small fridge",
    "Standard fridge freezer",
    "Tumble dryer",
    "Washing machine",
]


class YOLOBackend(LabelStudioMLBase):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # ton modèle entraîné; assure-toi que best.pt est bien dans le même dossier
        self.model = YOLO("best.pt")

    def _get_image_path(self, image_url: str) -> str | None:
        """
        Convertit l'URL interne de Label Studio (/data/local-files/?d=...)
        en chemin de fichier local pour YOLO.
        """
        if image_url.startswith("/data/local-files/"):
            parsed = urlparse(image_url)
            query = parse_qs(parsed.query)
            d_param = query.get("d", [None])[0]
            if not d_param:
                return None

            # décoder %5C -> \ etc.
            path = unquote(d_param)

            # Sous Windows, ajouter le disque si manquant (adapter si tes images sont sur C:)
            if os.name == "nt" and ":" not in path[:3]:
                path = f"D:\\{path}"

            return path

        # sinon, c'est peut‑être déjà un chemin local ou une URL HTTP
        return image_url

    def predict(self, tasks, **kwargs):
        predictions = []

        for task in tasks:
            image_url = task["data"]["image"]
            image_path = self._get_image_path(image_url)

            # si on ne trouve pas le fichier local, on renvoie rien pour cette image
            if not image_path or (os.path.sep in image_path and not os.path.exists(image_path)):
                print(f"[YOLOBackend] Image introuvable pour la prédiction: {image_url} -> {image_path}")
                predictions.append({"result": []})
                continue

            # Inference YOLO
            results = self.model(image_path)
            result = results[0]
            h, w = result.orig_shape  # (height, width)

            ls_results = []
            boxes = result.boxes

            if boxes is not None:
                for box in boxes:
                    # coordonnées absolues xyxy
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])

                    # id de classe -> nom de label
                    if 0 <= cls_id < len(CLASS_NAMES):
                        label = CLASS_NAMES[cls_id]
                    else:
                        continue

                    box_w = x2 - x1
                    box_h = y2 - y1

                    # conversion en pourcentage pour Label Studio
                    x_pct = x1 / w * 100.0
                    y_pct = y1 / h * 100.0
                    w_pct = box_w / w * 100.0
                    h_pct = box_h / h * 100.0

                    ls_results.append({
                        "from_name": "label",      # name du RectangleLabels
                        "to_name": "image",        # name de l'Image
                        "type": "rectanglelabels",
                        "value": {
                            "x": x_pct,
                            "y": y_pct,
                            "width": w_pct,
                            "height": h_pct,
                            "rectanglelabels": [label],
                        },
                        "score": conf,
                    })

            predictions.append({
                "result": ls_results
            })

        return predictions