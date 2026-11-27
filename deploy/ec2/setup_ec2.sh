#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Script de aprovisionamiento y despliegue en AWS EC2 (Ubuntu 22.04/24.04)
# GeoReporte Seguro: FastAPI (puerto 8000) + Streamlit (puerto 8501) + Nginx (80)
# ==============================================================================

APP_DIR="/opt/georeporte-backend"
APP_USER="${SUDO_USER:-ubuntu}"

echo "1. Actualizando paquetes del sistema..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip nginx postgresql-client

echo "2. Verificando directorio de proyecto en ${APP_DIR}..."
if [ ! -d "${APP_DIR}" ]; then
  sudo mkdir -p "${APP_DIR}"
  sudo chown -R "${APP_USER}:${APP_USER}" "${APP_DIR}"
  echo "Copia o clona el repositorio en ${APP_DIR} antes de continuar."
fi

cd "${APP_DIR}"

echo "3. Creando entorno virtual e instalando dependencias..."
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

echo "4. Protegiendo archivo .env..."
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "⚠️ Edita ${APP_DIR}/.env con tus credenciales reales de RDS, S3, Supabase y Cloudinary."
fi
chmod 600 .env

echo "5. Ejecutando ETL inicial y entrenamiento ML..."
./venv/bin/python -m app.ml.model_trainer

echo "6. Instalando servicios systemd (FastAPI y Streamlit)..."
sudo cp deploy/ec2/georeporte-api.service /etc/systemd/system/georeporte-api.service
sudo cp deploy/ec2/georeporte-streamlit.service /etc/systemd/system/georeporte-streamlit.service
sudo systemctl daemon-reload
sudo systemctl enable georeporte-api georeporte-streamlit
sudo systemctl restart georeporte-api georeporte-streamlit

echo "7. Configurando Nginx Reverse Proxy..."
sudo cp deploy/ec2/nginx.conf /etc/nginx/sites-available/georeporte
sudo ln -sf /etc/nginx/sites-available/georeporte /etc/nginx/sites-enabled/georeporte
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl restart nginx

echo "✅ Despliegue completado. Verificando servicios:"
sudo systemctl status georeporte-api --no-pager -l | head -n 12
sudo systemctl status georeporte-streamlit --no-pager -l | head -n 12
