# 🚇 Análisis de Sentimientos - Transporte Santiago

Proyecto de Deep Learning para análisis de sentimientos sobre el transporte público de Santiago de Chile utilizando redes neuronales LSTM bidireccionales.

## 📋 Descripción del Proyecto

Este proyecto consta de 4 archivos principales que implementan un sistema completo de análisis de sentimientos:

1. **1_entrenamiento_modelo.py** - Entrenamiento del modelo de Deep Learning
2. **2_optimizacion_modelo.py** - Optimización y comparación de diferentes arquitecturas
3. **3_api_flask.py** - API REST con Flask para predicciones
4. **4_interfaz_web.html** - Interfaz web interactiva para usuarios

## 🎯 Características

- **Modelo de Deep Learning**: LSTM Bidireccional con capas Embedding y Dropout
- **3 Clases de Sentimiento**: Positivo, Neutro y Negativo
- **API REST**: Endpoint para predicciones en tiempo real
- **Interfaz Web**: UI moderna y responsiva
- **Optimización**: Comparación de múltiples arquitecturas (CNN+LSTM, CNN Puro, LSTM Profundo)

## 🛠️ Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Navegador web moderno (Chrome, Firefox, Edge)

## 📦 Instalación

### 1. Clonar o descargar el proyecto

```bash
cd "C:\Users\Graciany\Desktop\Inacap 8\Machine Learning\ev 3 y 4"
```

### 2. Crear entorno virtual (recomendado)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

## 🚀 Uso del Proyecto

### Paso 1: Entrenar el Modelo

Ejecuta el primer archivo para entrenar el modelo de Deep Learning:

```bash
python 1_entrenamiento_modelo.py
```

**Este script:**
- ✅ Carga el dataset `transporte_santiago_clean.csv`
- ✅ Prepara los datos (tokenización, secuencias, padding)
- ✅ Entrena el modelo LSTM Bidireccional
- ✅ Genera gráficos de accuracy y matriz de confusión
- ✅ Guarda el modelo y tokenizer

**Archivos generados:**
- `modelo_sentimientos.h5` - Modelo entrenado
- `tokenizer.pkl` - Tokenizer para preprocesamiento
- `config.pkl` - Configuración del modelo
- `metricas_entrenamiento.png` - Gráficos de entrenamiento
- `matriz_confusion.png` - Matriz de confusión

**Tiempo estimado:** 5-10 minutos

---

### Paso 2: Optimizar y Comparar Modelos (Opcional)

Ejecuta el segundo archivo para optimizar y comparar diferentes arquitecturas:

```bash
python 2_optimizacion_modelo.py
```

**Este script:**
- ✅ Carga el modelo original entrenado
- ✅ Entrena 3 modelos optimizados:
  - CNN + LSTM
  - CNN Puro
  - LSTM Profundo
- ✅ Compara rendimiento (accuracy, loss, tiempo, parámetros)
- ✅ Selecciona y guarda el mejor modelo

**Archivos generados:**
- `modelo_optimizado_final.h5` - Mejor modelo seleccionado
- `comparacion_modelos.png` - Gráficos comparativos
- `comparacion_modelos.csv` - Tabla de resultados

**Tiempo estimado:** 10-15 minutos

---

### Paso 3: Iniciar la API Flask

Ejecuta el tercer archivo para iniciar el servidor API:

```bash
python 3_api_flask.py
```

**La API estará disponible en:** `http://localhost:5000`

**Endpoints disponibles:**

- `GET /` - Información de la API
- `GET /health` - Estado del servidor
- `POST /predict` - Predicción de sentimiento
- `POST /predict_batch` - Predicción múltiple
- `GET /stats` - Estadísticas del modelo

**Ejemplo de petición:**

```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d "{\"texto\": \"El metro estaba limpio y llegó a tiempo\"}"
```

**⚠️ Importante:** Deja este terminal abierto con el servidor corriendo.

---

### Paso 4: Abrir la Interfaz Web

Abre el archivo HTML en tu navegador:

**Opción 1 - Doble clic:**
- Navega hasta la carpeta del proyecto
- Haz doble clic en `4_interfaz_web.html`

**Opción 2 - Desde el navegador:**
- Abre tu navegador
- Presiona `Ctrl + O` (o `Cmd + O` en Mac)
- Selecciona el archivo `4_interfaz_web.html`

**Opción 3 - Ruta directa:**
```
file:///C:/Users/Graciany/Desktop/Inacap%208/Machine%20Learning/ev%203%20y%204/4_interfaz_web.html
```

### ¡Listo! 🎉

Ahora puedes:
1. Escribir una reseña en el cuadro de texto
2. Hacer clic en "Analizar Sentimiento"
3. Ver el resultado: Positivo, Neutro o Negativo
4. Observar las probabilidades de cada clase

## 📊 Estructura de Archivos

```
ev 3 y 4/
│
├── transporte_santiago_clean.csv       # Dataset de entrada
├── requirements.txt                    # Dependencias
├── README.md                           # Este archivo
│
├── 1_entrenamiento_modelo.py          # Script de entrenamiento
├── 2_optimizacion_modelo.py           # Script de optimización
├── 3_api_flask.py                     # API Flask
├── 4_interfaz_web.html                # Interfaz web
│
├── modelo_sentimientos.h5             # Modelo entrenado (generado)
├── modelo_optimizado_final.h5         # Mejor modelo (generado)
├── tokenizer.pkl                      # Tokenizer (generado)
├── config.pkl                         # Configuración (generado)
│
├── metricas_entrenamiento.png         # Gráficos (generado)
├── matriz_confusion.png               # Gráficos (generado)
└── comparacion_modelos.png            # Gráficos (generado)
```

## 🔧 Configuración del Modelo

- **Vocabulario máximo:** 5,000 palabras
- **Longitud de secuencia:** 100 tokens
- **Dimensión de embedding:** 128
- **Arquitectura:** Bidirectional LSTM
- **Optimizador:** Adam
- **Función de pérdida:** Categorical Crossentropy

## 📈 Métricas Esperadas

El modelo alcanza típicamente:
- **Accuracy:** ~85-90% en conjunto de prueba
- **Clases balanceadas:** Positivo, Neutro, Negativo
- **Tiempo de predicción:** < 100ms por reseña

## 🐛 Solución de Problemas

### Error: "ModuleNotFoundError: No module named 'tensorflow'"
**Solución:** Instala las dependencias
```bash
pip install -r requirements.txt
```

### Error: "FileNotFoundError: transporte_santiago_clean.csv"
**Solución:** Asegúrate de que el CSV esté en la misma carpeta

### Error: "Connection refused" en la interfaz web
**Solución:** Verifica que el servidor Flask esté corriendo
```bash
python 3_api_flask.py
```

### La interfaz web no muestra resultados
**Solución:** Abre la consola del navegador (F12) y verifica:
- Que el API esté en `http://localhost:5000`
- Que no haya errores CORS
- Que el servidor Flask esté corriendo

## 🎓 Detalles Técnicos

### Preprocesamiento de Datos
1. Tokenización con Keras Tokenizer
2. Conversión a secuencias numéricas
3. Padding para longitud uniforme
4. Codificación one-hot de etiquetas

### Arquitectura del Modelo
```
Embedding Layer (5000, 128)
    ↓
Bidirectional LSTM (64 units)
    ↓
Dropout (0.3)
    ↓
Bidirectional LSTM (32 units)
    ↓
Dropout (0.3)
    ↓
Dense (64, relu)
    ↓
Dropout (0.3)
    ↓
Dense (3, softmax)
```

### Modelos Optimizados

**Modelo 1: CNN + LSTM**
- Combina capas convolucionales para extracción de características
- LSTM para dependencias temporales

**Modelo 2: CNN Puro**
- Múltiples capas convolucionales
- GlobalMaxPooling para reducción dimensional

**Modelo 3: LSTM Profundo**
- 3 capas LSTM bidireccionales
- Mayor capacidad de aprendizaje

## 📝 Ejemplos de Uso

### Ejemplo de reseña positiva:
```
"El metro estaba limpio y llegó a tiempo. El conductor fue muy amable 
y el aire acondicionado funcionaba perfecto. Recomiendo esta ruta."
```

### Ejemplo de reseña neutra:
```
"El viaje fue normal, no hubo mayores novedades. Me tocó ir de pie 
parte del trayecto."
```

### Ejemplo de reseña negativa:
```
"Pésimo servicio, el bus se saltó la parada, mucha aglomeración y el 
chofer manejaba muy brusco. Deberían mejorar el servicio."
```

## 🤝 Contribuciones

Este proyecto fue desarrollado como parte de las evaluaciones 3 y 4 de Machine Learning en INACAP.

## 📄 Licencia

Proyecto educativo - INACAP 2025

## 📧 Contacto

Para dudas o consultas sobre el proyecto, contacta al instructor del curso.

---

**¡Disfruta analizando sentimientos! 🚇✨**

