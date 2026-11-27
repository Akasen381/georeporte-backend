"""Pruebas de integración FastAPI + SQLAlchemy ORM + Esquemas Pydantic."""

import io
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.auth import verificar_usuario_autenticado
from app.db.database import Base, get_db, seed_catalogs
from app.main import app


def _setup_test_app(tmp_path):
    db_file = tmp_path / "test_georeporte.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    seed_catalogs(db)
    db.close()

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    def override_auth():
        return {
            "id": "11111111-1111-1111-1111-111111111111",
            "email": "ciudadano@puebla.mx",
            "token_puro": "mock-token",
        }

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[verificar_usuario_autenticado] = override_auth
    return TestClient(app)


def test_root_health_and_hidrologia_endpoints(tmp_path):
    client = _setup_test_app(tmp_path)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "online"

    r_reg = client.get("/api/v1/hidrologia/puebla/regiones")
    assert r_reg.status_code == 200
    assert r_reg.json()["count"] == 7

    r_est = client.get("/api/v1/hidrologia/estaciones")
    assert r_est.status_code == 200
    assert r_est.json()["count"] == 9

    r_pred = client.get("/api/v1/hidrologia/estaciones/PUE-ATOYAC-01/predicciones?meses=2")
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["success"] is True
    assert len(body["predicciones"]) == 2

    r_med = client.get("/api/v1/hidrologia/mediciones?estacion_id=PUE-ATOYAC-01&limit=10")
    assert r_med.status_code == 200
    assert r_med.json()["count"] == 10

    r_met = client.get("/api/v1/hidrologia/ml/metricas")
    assert r_met.status_code == 200
    assert r_met.json()["disponible"] is True

    app.dependency_overrides.clear()


def test_reportes_crud_orm_y_contrato_movil(tmp_path, monkeypatch):
    import cloudinary.uploader

    monkeypatch.setattr(
        cloudinary.uploader,
        "upload",
        lambda *args, **kwargs: {"secure_url": "https://res.cloudinary.com/demo/image/upload/test.jpg"},
    )
    client = _setup_test_app(tmp_path)

    # Crear reporte multipart/form-data (contrato móvil)
    fake_img = io.BytesIO(b"\xff\xd8\xff\xe0fake-jpeg-bytes")
    r_create = client.post(
        "/api/v1/reportes",
        data={
            "titulo": "Descarga industrial en Río Atoyac",
            "descripcion": "Se observa espuma y olor químico cerca del Puente México.",
            "latitud": "19.0528",
            "longitud": "-98.2389",
        },
        files={"imagen": ("evidencia.jpg", fake_img, "image/jpeg")},
    )
    assert r_create.status_code == 200
    created = r_create.json()
    assert created["success"] is True
    reporte_id = created["data"]["id"]
    assert created["data"]["estado"] == "pendiente"
    assert created["data"]["evidencia"]["url_imagen"]

    # Consultar listado autenticado
    r_list = client.get("/api/v1/reportes")
    assert r_list.status_code == 200
    list_body = r_list.json()
    assert list_body["count"] == 1
    assert list_body["data"][0]["id"] == reporte_id

    # Actualizar estado con Pydantic
    r_patch = client.patch(
        f"/api/v1/reportes/{reporte_id}/estado",
        json={"estado": "en_progreso"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["data"]["estado"] == "en_progreso"

    app.dependency_overrides.clear()
