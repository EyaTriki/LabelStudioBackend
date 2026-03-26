from label_studio_ml.api import init_app
from model import YOLOBackend  # importe ta classe depuis model.py

# Création de l'application pour Label Studio / gunicorn
app = init_app(
    model_class=YOLOBackend,
)


if __name__ == "__main__":
    # Lancement direct sous Windows sans gunicorn / label-studio-ml CLI
    # Accès via http://localhost:9090
    app.run(host="0.0.0.0", port=9090, debug=True)