"""
Archivo 2: Optimización y Comparación del Modelo
Análisis de Sentimientos - Transporte Santiago
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, Conv1D, MaxPooling1D, GlobalMaxPooling1D
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("OPTIMIZACIÓN Y COMPARACIÓN DEL MODELO DE DEEP LEARNING")
print("=" * 70)

# ============================================
# 1. CARGAR MODELO ENTRENADO Y DATOS
# ============================================
print("\n" + "=" * 70)
print("1. CARGANDO MODELO ENTRENADO Y CONFIGURACIÓN")
print("=" * 70)

# Cargar modelo original
modelo_original = load_model('modelo_sentimientos.h5')
print("✓ Modelo original cargado: modelo_sentimientos.h5")

# Cargar tokenizer
with open('tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)
print("✓ Tokenizer cargado: tokenizer.pkl")

# Cargar configuración
with open('config.pkl', 'rb') as file:
    config = pickle.load(file)
print("✓ Configuración cargada: config.pkl")

MAX_WORDS = config['MAX_WORDS']
MAX_LEN = config['MAX_LEN']
EMBEDDING_DIM = config['EMBEDDING_DIM']
mapeo_etiquetas = config['mapeo_etiquetas']
etiquetas_nombres = config['etiquetas_nombres']

print(f"\nConfiguración:")
print(f"  - Vocabulario: {MAX_WORDS} palabras")
print(f"  - Longitud máxima: {MAX_LEN}")
print(f"  - Dimensión embedding: {EMBEDDING_DIM}")

# Cargar datos para evaluación
print("\n1.1 Cargando datos de prueba...")
df = pd.read_csv('transporte_santiago_clean.csv')
df_clean = df[df['review_text'].notna() & (df['review_text'] != '')].copy()

textos = df_clean['review_text'].astype(str).values
etiquetas_texto = df_clean['satisfaccion'].values
etiquetas = np.array([mapeo_etiquetas[etiqueta] for etiqueta in etiquetas_texto])

# Preprocesar
secuencias = tokenizer.texts_to_sequences(textos)
X = pad_sequences(secuencias, maxlen=MAX_LEN, padding='post', truncating='post')
y = to_categorical(etiquetas, num_classes=3)

# Separar train/test (mismo split que entrenamiento)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=etiquetas
)

print(f"✓ Datos cargados - Test set: {X_test.shape}")

# ============================================
# 2. OPTIMIZACIÓN DEL MODELO
# ============================================
print("\n" + "=" * 70)
print("2. OPTIMIZACIÓN DEL MODELO")
print("=" * 70)

# ----------------------------------------
# 2.1 Modelo Optimizado 1: CNN + LSTM
# ----------------------------------------
print("\n2.1 Creando Modelo Optimizado 1: CNN + LSTM")

modelo_opt1 = Sequential([
    Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    
    # Capas convolucionales para extracción de características
    Conv1D(128, 5, activation='relu'),
    MaxPooling1D(pool_size=4),
    
    # LSTM para capturar dependencias temporales
    Bidirectional(LSTM(64)),
    Dropout(0.5),
    
    # Capas densas
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

modelo_opt1.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Modelo Optimizado 1 - Arquitectura:")
modelo_opt1.summary()

# Entrenar
print("\nEntrenando Modelo Optimizado 1...")
hist1 = modelo_opt1.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)
print("✓ Entrenamiento completado")

# ----------------------------------------
# 2.2 Modelo Optimizado 2: CNN Puro
# ----------------------------------------
print("\n2.2 Creando Modelo Optimizado 2: CNN Puro")

modelo_opt2 = Sequential([
    Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    
    # Múltiples capas convolucionales
    Conv1D(128, 5, activation='relu'),
    MaxPooling1D(pool_size=2),
    
    Conv1D(64, 5, activation='relu'),
    GlobalMaxPooling1D(),
    
    # Capas densas
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

modelo_opt2.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Modelo Optimizado 2 - Arquitectura:")
modelo_opt2.summary()

# Entrenar
print("\nEntrenando Modelo Optimizado 2...")
hist2 = modelo_opt2.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)
print("✓ Entrenamiento completado")

# ----------------------------------------
# 2.3 Modelo Optimizado 3: LSTM Profundo
# ----------------------------------------
print("\n2.3 Creando Modelo Optimizado 3: LSTM Profundo")

modelo_opt3 = Sequential([
    Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    
    # Múltiples capas LSTM
    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.3),
    
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.3),
    
    Bidirectional(LSTM(32)),
    Dropout(0.3),
    
    # Capas densas
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

modelo_opt3.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Modelo Optimizado 3 - Arquitectura:")
modelo_opt3.summary()

# Entrenar
print("\nEntrenando Modelo Optimizado 3...")
hist3 = modelo_opt3.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)
print("✓ Entrenamiento completado")

# ============================================
# 3. COMPARACIÓN TÉCNICA DE MODELOS
# ============================================
print("\n" + "=" * 70)
print("3. COMPARACIÓN TÉCNICA DE MODELOS")
print("=" * 70)

modelos = {
    'Original (Bi-LSTM)': modelo_original,
    'Optimizado 1 (CNN+LSTM)': modelo_opt1,
    'Optimizado 2 (CNN Puro)': modelo_opt2,
    'Optimizado 3 (LSTM Profundo)': modelo_opt3
}

resultados = []

print("\n3.1 Evaluando modelos en conjunto de prueba...")
print("-" * 70)

for nombre, modelo in modelos.items():
    print(f"\nEvaluando: {nombre}")
    
    # Tiempo de inferencia
    start_time = time.time()
    predicciones = modelo.predict(X_test, verbose=0)
    tiempo_inferencia = time.time() - start_time
    
    # Métricas
    loss, accuracy = modelo.evaluate(X_test, y_test, verbose=0)
    
    y_pred_classes = np.argmax(predicciones, axis=1)
    y_test_classes = np.argmax(y_test, axis=1)
    
    # Número de parámetros
    num_params = modelo.count_params()
    
    resultados.append({
        'Modelo': nombre,
        'Accuracy': accuracy,
        'Loss': loss,
        'Tiempo (s)': tiempo_inferencia,
        'Parámetros': num_params,
        'Tiempo/muestra (ms)': (tiempo_inferencia / len(X_test)) * 1000
    })
    
    print(f"  ✓ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  ✓ Loss: {loss:.4f}")
    print(f"  ✓ Parámetros: {num_params:,}")
    print(f"  ✓ Tiempo inferencia: {tiempo_inferencia:.4f} segundos")
    print(f"  ✓ Tiempo por muestra: {(tiempo_inferencia / len(X_test)) * 1000:.2f} ms")

# Crear DataFrame de resultados
df_resultados = pd.DataFrame(resultados)
df_resultados = df_resultados.sort_values('Accuracy', ascending=False)

print("\n" + "=" * 70)
print("TABLA COMPARATIVA DE MODELOS")
print("=" * 70)
print(df_resultados.to_string(index=False))

# ============================================
# 3.2 VISUALIZACIÓN DE COMPARACIONES
# ============================================
print("\n3.2 Generando visualizaciones comparativas...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Gráfico 1: Accuracy
ax1 = axes[0, 0]
colores = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
bars1 = ax1.bar(df_resultados['Modelo'], df_resultados['Accuracy'], color=colores)
ax1.set_title('Comparación de Accuracy', fontsize=14, fontweight='bold')
ax1.set_ylabel('Accuracy')
ax1.set_ylim([0, 1])
ax1.grid(axis='y', alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Agregar valores sobre las barras
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2%}', ha='center', va='bottom', fontweight='bold')

# Gráfico 2: Loss
ax2 = axes[0, 1]
bars2 = ax2.bar(df_resultados['Modelo'], df_resultados['Loss'], color=colores)
ax2.set_title('Comparación de Loss', fontsize=14, fontweight='bold')
ax2.set_ylabel('Loss')
ax2.grid(axis='y', alpha=0.3)
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')

# Gráfico 3: Tiempo de Inferencia
ax3 = axes[1, 0]
bars3 = ax3.bar(df_resultados['Modelo'], df_resultados['Tiempo (s)'], color=colores)
ax3.set_title('Tiempo de Inferencia (Total)', fontsize=14, fontweight='bold')
ax3.set_ylabel('Tiempo (segundos)')
ax3.grid(axis='y', alpha=0.3)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

for bar in bars3:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}s', ha='center', va='bottom', fontweight='bold')

# Gráfico 4: Número de Parámetros
ax4 = axes[1, 1]
bars4 = ax4.bar(df_resultados['Modelo'], df_resultados['Parámetros']/1000, color=colores)
ax4.set_title('Complejidad del Modelo (Parámetros)', fontsize=14, fontweight='bold')
ax4.set_ylabel('Parámetros (miles)')
ax4.grid(axis='y', alpha=0.3)
plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')

for bar in bars4:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.0f}K', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('comparacion_modelos.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: comparacion_modelos.png")
plt.show()

# ============================================
# 3.3 ANÁLISIS DE EFICIENCIA
# ============================================
print("\n" + "=" * 70)
print("3.3 ANÁLISIS DE EFICIENCIA")
print("=" * 70)

# Calcular eficiencia (Accuracy / Parámetros)
df_resultados['Eficiencia'] = df_resultados['Accuracy'] / (df_resultados['Parámetros'] / 1000000)

print("\nEficiencia (Accuracy por millón de parámetros):")
print(df_resultados[['Modelo', 'Eficiencia']].sort_values('Eficiencia', ascending=False).to_string(index=False))

# ============================================
# 3.4 GUARDAR MEJOR MODELO
# ============================================
print("\n" + "=" * 70)
print("3.4 GUARDANDO MEJOR MODELO")
print("=" * 70)

mejor_modelo_idx = df_resultados['Accuracy'].idxmax()
mejor_modelo_nombre = df_resultados.loc[mejor_modelo_idx, 'Modelo']
mejor_accuracy = df_resultados.loc[mejor_modelo_idx, 'Accuracy']

print(f"\nMejor modelo: {mejor_modelo_nombre}")
print(f"Accuracy: {mejor_accuracy:.4f} ({mejor_accuracy*100:.2f}%)")

# Guardar el mejor modelo
if 'CNN+LSTM' in mejor_modelo_nombre:
    mejor_modelo = modelo_opt1
elif 'CNN Puro' in mejor_modelo_nombre:
    mejor_modelo = modelo_opt2
elif 'LSTM Profundo' in mejor_modelo_nombre:
    mejor_modelo = modelo_opt3
else:
    mejor_modelo = modelo_original

mejor_modelo.save('modelo_optimizado_final.h5')
print("\n✓ Mejor modelo guardado: modelo_optimizado_final.h5")

# Guardar resultados en CSV
df_resultados.to_csv('comparacion_modelos.csv', index=False)
print("✓ Resultados guardados: comparacion_modelos.csv")

# ============================================
# RESUMEN FINAL
# ============================================
print("\n" + "=" * 70)
print("✓✓✓ OPTIMIZACIÓN Y COMPARACIÓN COMPLETADA ✓✓✓")
print("=" * 70)
print("\nArchivos generados:")
print("  1. modelo_optimizado_final.h5 - Mejor modelo seleccionado")
print("  2. comparacion_modelos.png - Gráficos comparativos")
print("  3. comparacion_modelos.csv - Tabla de resultados")
print(f"\nMejor modelo: {mejor_modelo_nombre}")
print(f"Accuracy: {mejor_accuracy*100:.2f}%")
print("=" * 70)

