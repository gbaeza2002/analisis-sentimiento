"""
Archivo 1: Entrenamiento del Modelo de Deep Learning
Análisis de Sentimientos - Transporte Santiago
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. CARGAR EL DATASET LIMPIO
# ============================================
print("=" * 60)
print("1. CARGANDO DATASET LIMPIO")
print("=" * 60)

# Obtener la ruta del directorio del script
script_dir = Path(__file__).parent
csv_path = script_dir / 'transporte_santiago_clean.csv'

# Intentar cargar el CSV desde la ruta del script
if csv_path.exists():
    df = pd.read_csv(csv_path)
else:
    # Si no existe, intentar desde el directorio actual
    df = pd.read_csv('transporte_santiago_clean.csv')
print(f"Dataset cargado exitosamente: {df.shape}")
print(f"\nPrimeras filas del dataset:")
print(df.head())

# Verificar distribución de sentimientos
print(f"\nDistribución de sentimientos:")
print(df['satisfaccion'].value_counts())

# ============================================
# 2. PREPARAR LOS DATOS PARA DEEP LEARNING
# ============================================
print("\n" + "=" * 60)
print("2. PREPARACIÓN DE DATOS")
print("=" * 60)

# Filtrar registros con texto de reseña vacío
df_clean = df[df['review_text'].notna() & (df['review_text'] != '')].copy()
print(f"Registros con texto: {len(df_clean)}")

# Extraer textos y etiquetas
textos = df_clean['review_text'].astype(str).values
etiquetas_texto = df_clean['satisfaccion'].values

# Mapear etiquetas a números
mapeo_etiquetas = {'Negativo': 0, 'Neutro': 1, 'Positivo': 2}
etiquetas = np.array([mapeo_etiquetas[etiqueta] for etiqueta in etiquetas_texto])

print(f"\nMapeo de etiquetas:")
for k, v in mapeo_etiquetas.items():
    print(f"  {k}: {v}")

# Configuración de parámetros
MAX_WORDS = 5000  # Vocabulario máximo
MAX_LEN = 100     # Longitud máxima de secuencia
EMBEDDING_DIM = 128

# Tokenización
print(f"\n2.1 Tokenización (Vocabulario: {MAX_WORDS} palabras)")
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(textos)

# Convertir textos a secuencias
secuencias = tokenizer.texts_to_sequences(textos)

# Aplicar padding
print(f"2.2 Aplicando Padding (Longitud: {MAX_LEN})")
X = pad_sequences(secuencias, maxlen=MAX_LEN, padding='post', truncating='post')

# Convertir etiquetas a categórico (one-hot encoding)
y = to_categorical(etiquetas, num_classes=3)

print(f"\nForma de X (datos): {X.shape}")
print(f"Forma de y (etiquetas): {y.shape}")

# ============================================
# 3. SEPARAR TRAIN / TEST
# ============================================
print("\n" + "=" * 60)
print("3. SEPARACIÓN TRAIN / TEST")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=etiquetas
)

print(f"Conjunto de entrenamiento: {X_train.shape}")
print(f"Conjunto de prueba: {X_test.shape}")

# ============================================
# 4. CONSTRUCCIÓN DEL MODELO DEEP LEARNING
# ============================================
print("\n" + "=" * 60)
print("4. CONSTRUCCIÓN DEL MODELO")
print("=" * 60)

modelo = Sequential([
    # Capa de Embedding
    Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    
    # Capa LSTM Bidireccional
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.3),
    
    # Segunda capa LSTM
    Bidirectional(LSTM(32)),
    Dropout(0.3),
    
    # Capas densas
    Dense(64, activation='relu'),
    Dropout(0.3),
    
    # Capa de salida (3 clases: Negativo, Neutro, Positivo)
    Dense(3, activation='softmax')
])

# Compilar el modelo
modelo.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nResumen del modelo:")
modelo.summary()

# ============================================
# 5. ENTRENAMIENTO DEL MODELO
# ============================================
print("\n" + "=" * 60)
print("5. ENTRENAMIENTO DEL MODELO")
print("=" * 60)

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    str(script_dir / 'mejor_modelo.h5'),
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Entrenar
print("\nIniciando entrenamiento...")
historia = modelo.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# Graficar Accuracy
print("\n5.1 Graficando Accuracy")
plt.figure(figsize=(12, 5))

# Gráfico de Accuracy
plt.subplot(1, 2, 1)
plt.plot(historia.history['accuracy'], label='Entrenamiento', linewidth=2)
plt.plot(historia.history['val_accuracy'], label='Validación', linewidth=2)
plt.title('Accuracy del Modelo', fontsize=14, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# Gráfico de Loss
plt.subplot(1, 2, 2)
plt.plot(historia.history['loss'], label='Entrenamiento', linewidth=2)
plt.plot(historia.history['val_loss'], label='Validación', linewidth=2)
plt.title('Loss del Modelo', fontsize=14, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(script_dir / 'metricas_entrenamiento.png'), dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: metricas_entrenamiento.png")
plt.show()

# ============================================
# 6. EVALUACIÓN Y GUARDADO DEL MODELO
# ============================================
print("\n" + "=" * 60)
print("6. EVALUACIÓN Y GUARDADO")
print("=" * 60)

# Evaluar en conjunto de prueba
print("\n6.1 Evaluación en conjunto de prueba")
loss, accuracy = modelo.evaluate(X_test, y_test, verbose=0)
print(f"Loss en Test: {loss:.4f}")
print(f"Accuracy en Test: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Predicciones
y_pred = modelo.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_test_classes = np.argmax(y_test, axis=1)

# Reporte de clasificación
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("\n6.2 Reporte de Clasificación:")
etiquetas_nombres = ['Negativo', 'Neutro', 'Positivo']
print(classification_report(y_test_classes, y_pred_classes, target_names=etiquetas_nombres))

# Matriz de confusión
print("\n6.3 Matriz de Confusión")
cm = confusion_matrix(y_test_classes, y_pred_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=etiquetas_nombres, 
            yticklabels=etiquetas_nombres)
plt.title('Matriz de Confusión', fontsize=14, fontweight='bold')
plt.ylabel('Etiqueta Real')
plt.xlabel('Etiqueta Predicha')
plt.tight_layout()
plt.savefig(str(script_dir / 'matriz_confusion.png'), dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: matriz_confusion.png")
plt.show()

# Guardar el modelo completo
print("\n6.4 Guardando modelo...")
modelo.save(str(script_dir / 'modelo_sentimientos.h5'))
print("✓ Modelo guardado: modelo_sentimientos.h5")

# Guardar el tokenizer con pickle
print("\n6.5 Guardando tokenizer con pickle...")
with open(str(script_dir / 'tokenizer.pkl'), 'wb') as file:
    pickle.dump(tokenizer, file)
print("✓ Tokenizer guardado: tokenizer.pkl")

# Guardar configuración
config = {
    'MAX_WORDS': MAX_WORDS,
    'MAX_LEN': MAX_LEN,
    'EMBEDDING_DIM': EMBEDDING_DIM,
    'mapeo_etiquetas': mapeo_etiquetas,
    'etiquetas_nombres': etiquetas_nombres
}

with open(str(script_dir / 'config.pkl'), 'wb') as file:
    pickle.dump(config, file)
print("✓ Configuración guardada: config.pkl")

# ============================================
# RESUMEN FINAL
# ============================================
print("\n" + "=" * 60)
print("✓✓✓ ENTRENAMIENTO COMPLETADO EXITOSAMENTE ✓✓✓")
print("=" * 60)
print("\nArchivos generados:")
print("  1. modelo_sentimientos.h5 - Modelo entrenado")
print("  2. mejor_modelo.h5 - Mejor modelo (checkpoint)")
print("  3. tokenizer.pkl - Tokenizer para preprocesamiento")
print("  4. config.pkl - Configuración del modelo")
print("  5. metricas_entrenamiento.png - Gráficos de entrenamiento")
print("  6. matriz_confusion.png - Matriz de confusión")
print(f"\nAccuracy final: {accuracy*100:.2f}%")
print("=" * 60)

