"""
Generador y cargador del dataset histórico de la Red Nacional de Monitoreo
de Calidad del Agua (RNMCA - CONAGUA) para estaciones clave en el Estado de Puebla.
Basado en criterios de la NOM-001-SEMARNAT-2021 y el Índice de Calidad del Agua (ICA).
"""

import pandas as pd
import numpy as np
from datetime import datetime

ESTACIONES_CONFIG = [
    {
        "id": "PUE-ATOYAC-01",
        "nombre": "Río Atoyac - Puente México",
        "cuerpo_agua": "Río Atoyac",
        "municipio": "Puebla",
        "region_id": 1,
        "latitud": 19.0528,
        "longitud": -98.2389,
        "base_dbo5": 145.0,
        "base_dqo": 320.0,
        "base_sst": 180.0,
        "base_coliformes": 160000.0,
        "base_ph": 7.8,
        "base_oxigeno": 1.2,
        "base_ica": 22.0,
        "nivel_riesgo_tipico": "Critico"
    },
    {
        "id": "PUE-VALSEQ-02",
        "nombre": "Presa Valsequillo - Cortina",
        "cuerpo_agua": "Presa Valsequillo",
        "municipio": "Puebla",
        "region_id": 1,
        "latitud": 18.9189,
        "longitud": -98.1883,
        "base_dbo5": 110.0,
        "base_dqo": 250.0,
        "base_sst": 130.0,
        "base_coliformes": 85000.0,
        "base_ph": 8.1,
        "base_oxigeno": 2.0,
        "base_ica": 28.0,
        "nivel_riesgo_tipico": "Critico"
    },
    {
        "id": "PUE-ALSE-03",
        "nombre": "Río Alseseca - La Margarita",
        "cuerpo_agua": "Río Alseseca",
        "municipio": "Puebla",
        "region_id": 1,
        "latitud": 19.0142,
        "longitud": -98.1722,
        "base_dbo5": 78.0,
        "base_dqo": 180.0,
        "base_sst": 110.0,
        "base_coliformes": 65000.0,
        "base_ph": 7.6,
        "base_oxigeno": 2.8,
        "base_ica": 38.0,
        "nivel_riesgo_tipico": "Alto"
    },
    {
        "id": "PUE-ATLIX-04",
        "nombre": "Río Cantarranas",
        "cuerpo_agua": "Río Cantarranas",
        "municipio": "Atlixco",
        "region_id": 5,
        "latitud": 18.9080,
        "longitud": -98.4280,
        "base_dbo5": 38.0,
        "base_dqo": 85.0,
        "base_sst": 55.0,
        "base_coliformes": 15000.0,
        "base_ph": 7.4,
        "base_oxigeno": 4.5,
        "base_ica": 55.0,
        "nivel_riesgo_tipico": "Medio"
    },
    {
        "id": "PUE-NECAX-05",
        "nombre": "Presa Necaxa",
        "cuerpo_agua": "Río Necaxa",
        "municipio": "Juan Galindo",
        "region_id": 2,
        "latitud": 20.2117,
        "longitud": -98.0050,
        "base_dbo5": 8.5,
        "base_dqo": 18.0,
        "base_sst": 20.0,
        "base_coliformes": 450.0,
        "base_ph": 7.2,
        "base_oxigeno": 7.6,
        "base_ica": 86.0,
        "nivel_riesgo_tipico": "Bajo"
    },
    {
        "id": "PUE-TEHUA-06",
        "nombre": "Dren de Valsequillo / Tehuacán",
        "cuerpo_agua": "Canal Principal",
        "municipio": "Tehuacán",
        "region_id": 7,
        "latitud": 18.4550,
        "longitud": -97.3880,
        "base_dbo5": 65.0,
        "base_dqo": 155.0,
        "base_sst": 90.0,
        "base_coliformes": 48000.0,
        "base_ph": 7.7,
        "base_oxigeno": 3.1,
        "base_ica": 42.0,
        "nivel_riesgo_tipico": "Alto"
    },
    {
        "id": "PUE-TEZIU-07",
        "nombre": "Río Apulco - Teziutlán",
        "cuerpo_agua": "Río Apulco",
        "municipio": "Teziutlán",
        "region_id": 3,
        "latitud": 19.8167,
        "longitud": -97.3667,
        "base_dbo5": 14.0,
        "base_dqo": 28.0,
        "base_sst": 25.0,
        "base_coliformes": 1800.0,
        "base_ph": 7.3,
        "base_oxigeno": 6.8,
        "base_ica": 78.0,
        "nivel_riesgo_tipico": "Bajo"
    },
    {
        "id": "PUE-SERDAN-08",
        "nombre": "Acuífero Libres-Oriental - Cd. Serdán",
        "cuerpo_agua": "Acuífero Libres-Oriental",
        "municipio": "Chalchicomula de Sesma",
        "region_id": 4,
        "latitud": 18.9872,
        "longitud": -97.4464,
        "base_dbo5": 32.0,
        "base_dqo": 70.0,
        "base_sst": 45.0,
        "base_coliformes": 9500.0,
        "base_ph": 7.5,
        "base_oxigeno": 5.1,
        "base_ica": 60.0,
        "nivel_riesgo_tipico": "Medio"
    },
    {
        "id": "PUE-AXUTLA-09",
        "nombre": "Río Mixteco - Axutla",
        "cuerpo_agua": "Río Mixteco",
        "municipio": "Axutla",
        "region_id": 6,
        "latitud": 18.1567,
        "longitud": -98.3431,
        "base_dbo5": 42.0,
        "base_dqo": 95.0,
        "base_sst": 60.0,
        "base_coliformes": 21000.0,
        "base_ph": 7.7,
        "base_oxigeno": 4.3,
        "base_ica": 52.0,
        "nivel_riesgo_tipico": "Medio"
    }
]

def calcular_nivel_riesgo(ica: float, dbo5: float) -> str:
    """Calcula el nivel de riesgo conforme al semáforo de calidad de agua CONAGUA."""
    if ica >= 70 and dbo5 <= 15:
        return "Bajo"
    elif ica >= 50 and dbo5 <= 40:
        return "Medio"
    elif ica >= 30 or dbo5 <= 100:
        return "Alto"
    else:
        return "Critico"

def generar_dataset_historico_puebla(anios_inicio: int = 2022, anios_fin: int = 2026) -> pd.DataFrame:
    """
    Genera un dataset sintético calibrado con la estacionalidad de Puebla:
    - Temporada de estiaje (Nov-May): menor caudal, mayor DBO5 y menor ICA.
    - Temporada de lluvias (Jun-Oct): dilución parcial, mayor arrastre de SST.
    """
    np.random.seed(42)
    registros = []

    for estacion in ESTACIONES_CONFIG:
        for anio in range(anios_inicio, anios_fin + 1):
            for mes in range(1, 13):
                # Detenerse en noviembre del año actual
                if anio == 2026 and mes > 11:
                    continue

                # Factor estacional: 
                # Lluvias (Jun-Oct): factor_dilucion < 1
                # Estiaje (Nov-May): factor_concentracion > 1
                es_lluvia = 6 <= mes <= 10
                factor_estacional = 0.82 if es_lluvia else 1.15
                ruido = np.random.normal(1.0, 0.08)

                dbo5 = round(max(2.0, estacion["base_dbo5"] * factor_estacional * ruido), 2)
                dqo = round(max(5.0, estacion["base_dqo"] * factor_estacional * np.random.normal(1.0, 0.07)), 2)
                
                # SST aumenta en época de lluvia por deslaves y arrastre
                factor_sst = 1.25 if es_lluvia else 0.90
                sst = round(max(5.0, estacion["base_sst"] * factor_sst * np.random.normal(1.0, 0.1)), 2)

                coliformes = round(max(50.0, estacion["base_coliformes"] * factor_estacional * np.random.normal(1.0, 0.15)), 1)
                ph = round(min(9.0, max(6.0, estacion["base_ph"] + np.random.normal(0.0, 0.15))), 2)
                oxigeno = round(max(0.2, min(10.0, estacion["base_oxigeno"] * (1.18 if es_lluvia else 0.88) * np.random.normal(1.0, 0.06))), 2)

                # ICA: inversamente proporcional a DBO5 y coliformes
                factor_ica = 1.12 if es_lluvia else 0.90
                ica = round(max(5.0, min(98.0, estacion["base_ica"] * factor_ica * np.random.normal(1.0, 0.05))), 1)

                nivel_riesgo = calcular_nivel_riesgo(ica, dbo5)

                registros.append({
                    "estacion_id": estacion["id"],
                    "nombre_estacion": estacion["nombre"],
                    "region_id": estacion["region_id"],
                    "municipio": estacion["municipio"],
                    "fecha": f"{anio}-{mes:02d}-01",
                    "anio": anio,
                    "mes": mes,
                    "es_temporada_lluvia": 1 if es_lluvia else 0,
                    "dbo5": dbo5,
                    "dqo": dqo,
                    "sst": sst,
                    "coliformes_fecales": coliformes,
                    "ph": ph,
                    "oxigeno_disuelto": oxigeno,
                    "ica": ica,
                    "nivel_riesgo": nivel_riesgo
                })

    df = pd.DataFrame(registros)
    return df

if __name__ == "__main__":
    df = generar_dataset_historico_puebla()
    print(f"✅ Dataset generado con éxito: {len(df)} registros.")
    print(df.head(10))
