# CanastaVigía — Aplicación Streamlit

Adaptación a Streamlit del proyecto académico CanastaVigía (Caso 4: monitoreo estacional de precios y volatilidad de la canasta básica del Mercado Modelo de Piura).

## Módulos incluidos

1. **Inicio:** panorama, indicadores y hallazgos.
2. **Contexto:** problema, dataset y función de K-Means, AGNES y KNN.
3. **Explorador de datos:** búsqueda de productos, series minorista/mayorista y calidad.
4. **Metodología:** preprocesamiento, indicadores y escenarios de outliers.
5. **Laboratorio ML:** selector de escenario, algoritmo y K; PCA, silueta, codo y asignaciones.
6. **Sensibilidad y robustez:** comparación base, winsorizado y robusto; productos estables y cambiantes.
7. **Conclusiones:** resumen de métricas y decisiones de arquitectura.

## Ejecutar localmente

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

La aplicación abre localmente en `http://localhost:8501`.

## Publicar en Streamlit Community Cloud

1. Crea un repositorio nuevo en tu cuenta de GitHub, por ejemplo `CanastaVigia-Streamlit`.
2. Sube **todo el contenido** de esta carpeta (incluidos `app.py`, `requirements.txt` y `.streamlit/config.toml`).
3. Entra en https://share.streamlit.io/ e inicia sesión con GitHub.
4. Selecciona **Create app**, el repositorio que acabas de crear, la rama `main` y el archivo principal `app.py`.
5. Pulsa **Deploy**. Streamlit construirá la aplicación y generará una URL pública `*.streamlit.app`.

## Datos y trazabilidad

Por defecto, la app carga el archivo de resultados analíticos `analysis.json` publicado en:

`https://raw.githubusercontent.com/AngelChvz/canastavigia/main/src/data/analysis.json`

Por ello, el repositorio original debe seguir siendo público y el archivo debe conservar esa ruta. Para que la aplicación sea autónoma, también puedes copiar el archivo `analysis.json` del repositorio de origen a `data/analysis.json`; cuando ese archivo local existe, la app lo prioriza y no depende de la descarga remota de resultados.

El CSV fuente se encuentra en el repositorio original: `data/raw/mimercado_dataset.csv`.

## Nota metodológica importante

Esta adaptación presenta en Streamlit los resultados precomputados del pipeline original. No reentrena automáticamente K-Means, AGNES o KNN al cambiar los controles: cambia el escenario, K y el algoritmo para visualizar las asignaciones y métricas ya calculadas.

El JSON original incluye silueta, inercia, ARI/NMI, accuracy y macro-F1 de KNN. No incluye tiempos de ejecución, precisión y recall de KNN ni una verdad terreno externa. La app no inventa esos valores. Accuracy/precisión/recall no se aplican directamente a clustering no supervisado sin etiquetas de referencia.

## Referencias

- Proyecto fuente: https://github.com/AngelChvz/canastavigia
- Dataset: Gobierno Regional de Piura, Dirección Regional de Agricultura, *Precios mayorista y minorista del Mercado Modelo de Piura*, Plataforma Nacional de Datos Abiertos del Perú.
- Licencia del dataset declarada en el proyecto fuente: Open Data Commons Attribution License (ODC-BY).
