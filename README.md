# RapsodiaAprob

Aplicación académica en Streamlit que estima si una solicitud de crédito quedaría clasificada como aprobada (`Ds7_2 = 1`) o desaprobada (`Ds7_2 = 0`) mediante regresión logística. Muestra la probabilidad estimada, un umbral elegido con validación cruzada, explicaciones aproximadas y evaluación individual o por lote.

> **Importante:** no es un sistema de decisión crediticia real. La base es histórica (Boston, 1990), contiene atributos sensibles y no representa necesariamente poblaciones, mercados ni marcos legales actuales.

## Estructura

```text
.
├── app.py
├── credit_model.py
├── train_model.py
├── requirements.txt
├── data/
│   └── hmda_aer.csv
├── models/
│   ├── modelo_logistico.joblib
│   ├── umbral.json
│   ├── metricas.json
│   └── coeficientes.json
├── assets/
│   └── estilos.css
└── tests/
    └── test_credit_model.py
```

## Variables del modelo

| Interfaz | Columna/modelado | Tratamiento |
|---|---|---|
| Sexo del solicitante | `Hombre` | Mujer es la categoría de referencia |
| Ingreso anual del solicitante | `s17` | Continua, miles de dólares |
| Estado civil | `Ds23a_2`, `Ds23a_3` | Casado es la referencia; no casado y separado son indicadores |
| Gasto de vivienda sobre ingresos | `s45` | Continua, porcentaje |
| Obligaciones totales sobre ingresos | `Ratio_Deuda_Ingreso_Real` | Continua, porcentaje |

La variable objetivo es `Ds7_2`. La aplicación respeta su codificación binaria existente: 1 = aprobado y 0 = desaprobado o no clasificado como aprobado.

## Instalación

Se recomienda Python 3.10, 3.11 o 3.12.

```bash
python -m venv .venv
```

En Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

En macOS o Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Entrenamiento y ejecución

Entrena una vez y guarda el pipeline completo:

```bash
python train_model.py
```

Inicia la aplicación:

```bash
streamlit run app.py
```

Pruebas automatizadas:

```bash
pytest -q
```

## Decisiones estadísticas

1. Se reemplazan por faltantes los valores cercanos a 999.999 y se excluyen filas con sexo, estado civil u objetivo inconsistentes.
2. Las medianas y la estandarización se aprenden dentro de un `Pipeline`, exclusivamente con los datos de ajuste de cada partición. Así se evita filtración de información.
3. Se reserva 20 % de los registros como prueba estratificada. El 80 % restante genera predicciones fuera de muestra mediante `StratifiedKFold` de cinco particiones.
4. Se comparan regresiones con y sin `class_weight="balanced"`. La puntuación principal combina F1, recall, exactitud balanceada y PR-AUC; la exactitud simple no es el criterio principal por el fuerte desbalance.
5. Si los candidatos quedan prácticamente empatados en esa puntuación (diferencia máxima de 0,01), se elige el menor Brier OOF. Este criterio evita presentar como probabilidad una escala artificialmente desplazada por la ponderación de clases.
6. Para cada candidato se escoge el umbral que maximiza F1 en las predicciones OOF, con desempate por exactitud balanceada. El conjunto de prueba permanece intacto hasta la evaluación final.
7. Los odds ratios de variables numéricas representan un cambio de una desviación estándar, porque esas variables se estandarizan. Los indicadores categóricos se interpretan frente a su referencia.

## Evaluación por lote

En la pestaña **Evaluación por lote** se descarga una plantilla CSV. La aplicación valida nombres de columnas, categorías, números no negativos y porcentajes entre 0 y 300. El archivo resultante conserva las columnas originales y agrega:

- probabilidad estimada de aprobación;
- umbral utilizado;
- clasificación estimada.

## Limitaciones éticas y operativas

- El modelo aprende asociaciones históricas y no demuestra causalidad.
- La aprobación es una clase muy minoritaria; las métricas pueden ser inestables y deben leerse junto con la matriz de confusión.
- Sexo y estado civil pueden reproducir inequidades y su uso operativo puede estar prohibido o restringido. No deben convertirse en reglas de mérito ni capacidad de pago.
- No se ha realizado validación externa, auditoría legal, análisis completo de equidad, calibración por subgrupos ni monitoreo de deriva.
- Cualquier aplicación real requeriría datos actuales, atributos legalmente admisibles, gobernanza, explicabilidad apropiada, revisión humana y mecanismos de apelación.
