
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app import app

client = TestClient(app)


def create_test_image():
    """Create a small valid PNG image for API testing."""
    image = Image.new("RGB", (224, 224), color="gray")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_model_info_endpoint():
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()
    assert data["model_name"] == "EfficientNet-B0"
    assert data["number_of_classes"] == 4
    assert data["model_file_exists"] is True


def test_single_image_prediction():
    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.png", image, "image/png")}
    )

    assert response.status_code == 200

    data = response.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert "class_probabilities" in data


def test_batch_prediction():
    image1 = create_test_image()
    image2 = create_test_image()

    response = client.post(
        "/predict/batch",
        files=[
            ("files", ("test1.png", image1, "image/png")),
            ("files", ("test2.png", image2, "image/png"))
        ]
    )

    assert response.status_code == 200

    data = response.json()
    assert data["total_images"] == 2
    assert len(data["predictions"]) == 2
