"""
Módulo de autenticación para FastAPI.
Valida el Bearer JWT emitido por Supabase Auth para mantener coherencia
con el cliente móvil de GeoReporte Seguro.
"""

from typing import Any, Dict, Optional
from fastapi import HTTPException, Request
from supabase import Client, create_client
from app.core.config import settings

_supabase_client: Optional[Client] = None


def get_supabase_client() -> Optional[Client]:
    global _supabase_client
    if _supabase_client is None and settings.supabase_configured:
        _supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
    return _supabase_client


def verificar_usuario_autenticado(request: Request) -> Dict[str, Any]:
    """Valida el token Bearer mediante Supabase Auth y retorna la identidad del usuario."""
    authorization = request.headers.get("authorization") or request.headers.get("Authorization")

    if not authorization:
        raise HTTPException(status_code=401, detail="Falta cabecera de autorización")

    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="El token debe iniciar con 'Bearer '")

    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Token vacío")

    client = get_supabase_client()
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Servicio de autenticación Supabase no configurado en el servidor.",
        )

    try:
        user_info = client.auth.get_user(jwt=token)
        user = user_info.user
        return {
            "id": str(user.id),
            "email": str(getattr(user, "email", "") or ""),
            "token_puro": token,
        }
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Token inválido o expirado: {exc}")
