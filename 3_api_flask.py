"""
Archivo 3: Prototipo Funcional con Flask
API REST para Predicción de Sentimientos - Transporte Santiago
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

# ============================================
# CONFIGURACIÓN DE LA APLICACIÓN
# ============================================
app = Flask(__name__)
CORS(app)  # Habilitar CORS para permitir peticiones desde el frontend

# ============================================
# CARGAR MODELO Y CONFIGURACIÓN
# ============================================
print("=" * 60)
print("INICIANDO API DE PREDICCIÓN DE SENTIMIENTOS")
print("=" * 60)

# Cargar el modelo entrenado
print("\nCargando modelo...")
try:
    # Intentar cargar el modelo optimizado, si no existe, usar el original
    if os.path.exists('modelo_optimizado_final.h5'):
        modelo = load_model('modelo_optimizado_final.h5')
        print("✓ Modelo optimizado cargado: modelo_optimizado_final.h5")
    else:
        modelo = load_model('modelo_sentimientos.h5')
        print("✓ Modelo original cargado: modelo_sentimientos.h5")
except Exception as e:
    print(f"✗ Error al cargar modelo: {e}")
    exit(1)

# Cargar tokenizer
print("Cargando tokenizer...")
try:
    with open('tokenizer.pkl', 'rb') as file:
        tokenizer = pickle.load(file)
    print("✓ Tokenizer cargado correctamente")
except Exception as e:
    print(f"✗ Error al cargar tokenizer: {e}")
    exit(1)

# Cargar configuración
print("Cargando configuración...")
try:
    with open('config.pkl', 'rb') as file:
        config = pickle.load(file)
    print("✓ Configuración cargada correctamente")
except Exception as e:
    print(f"✗ Error al cargar configuración: {e}")
    exit(1)

MAX_LEN = config['MAX_LEN']
etiquetas_nombres = config['etiquetas_nombres']

print("\n" + "=" * 60)
print("✓ API LISTA PARA RECIBIR PETICIONES")
print("=" * 60)

# ============================================
# FUNCIONES AUXILIARES
# ============================================

def preprocesar_texto(texto):
    """
    Preprocesa el texto de entrada para el modelo
    """
    # Convertir a secuencia
    secuencia = tokenizer.texts_to_sequences([texto])
    # Aplicar padding
    secuencia_padded = pad_sequences(secuencia, maxlen=MAX_LEN, padding='post', truncating='post')
    return secuencia_padded


def predecir_sentimiento(texto):
    """
    Realiza la predicción del sentimiento
    """
    # Preprocesar
    texto_procesado = preprocesar_texto(texto)
    
    # Predecir
    prediccion = modelo.predict(texto_procesado, verbose=0)
    
    # Obtener clase predicha y probabilidades
    clase_predicha = np.argmax(prediccion[0])
    probabilidades = prediccion[0]
    
    # Crear respuesta
    resultado = {
        'sentimiento': etiquetas_nombres[clase_predicha],
        'confianza': float(probabilidades[clase_predicha]),
        'probabilidades': {
            'Negativo': float(probabilidades[0]),
            'Neutro': float(probabilidades[1]),
            'Positivo': float(probabilidades[2])
        }
    }
    
    return resultado


# ============================================
# RUTAS DE LA API
# ============================================

@app.route('/')
def index():
    """
    Página principal con información de la API
    """
    return jsonify({
        'mensaje': 'API de Predicción de Sentimientos - Transporte Santiago',
        'version': '1.0',
        'endpoints': {
            '/': 'Información de la API',
            '/health': 'Estado de la API',
            '/predict': 'Predicción de sentimiento (POST)',
            '/predict_batch': 'Predicción de múltiples textos (POST)'
        },
        'uso_ejemplo': {
            'url': '/predict',
            'metodo': 'POST',
            'body': {
                'texto': 'El metro estaba limpio y llegó a tiempo'
            }
        }
    })


@app.route('/health', methods=['GET'])
def health():
    """
    Endpoint para verificar el estado de la API
    """
    return jsonify({
        'status': 'OK',
        'mensaje': 'API funcionando correctamente',
        'modelo_cargado': True,
        'tokenizer_cargado': True
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint principal para predicción de sentimiento
    
    Recibe:
        - texto (str): Texto de la reseña a analizar
    
    Retorna:
        - sentimiento (str): Negativo, Neutro o Positivo
        - confianza (float): Nivel de confianza de la predicción
        - probabilidades (dict): Probabilidades para cada clase
    """
    try:
        # Obtener datos de la petición
        data = request.get_json()
        
        # Validar que se envió el texto
        if not data or 'texto' not in data:
            return jsonify({
                'error': 'Se requiere el campo "texto" en el body de la petición'
            }), 400
        
        texto = data['texto']
        
        # Validar que el texto no esté vacío
        if not texto or texto.strip() == '':
            return jsonify({
                'error': 'El texto no puede estar vacío'
            }), 400
        
        # Realizar predicción
        resultado = predecir_sentimiento(texto)
        
        # Agregar el texto original a la respuesta
        resultado['texto_original'] = texto
        
        return jsonify(resultado), 200
    
    except Exception as e:
        return jsonify({
            'error': f'Error al procesar la predicción: {str(e)}'
        }), 500


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """
    Endpoint para predicción de múltiples textos
    
    Recibe:
        - textos (list): Lista de textos a analizar
    
    Retorna:
        - resultados (list): Lista con las predicciones de cada texto
    """
    try:
        # Obtener datos de la petición
        data = request.get_json()
        
        # Validar que se enviaron textos
        if not data or 'textos' not in data:
            return jsonify({
                'error': 'Se requiere el campo "textos" (lista) en el body de la petición'
            }), 400
        
        textos = data['textos']
        
        # Validar que sea una lista
        if not isinstance(textos, list):
            return jsonify({
                'error': 'El campo "textos" debe ser una lista'
            }), 400
        
        # Validar que no esté vacía
        if len(textos) == 0:
            return jsonify({
                'error': 'La lista de textos no puede estar vacía'
            }), 400
        
        # Realizar predicciones
        resultados = []
        for idx, texto in enumerate(textos):
            if texto and texto.strip() != '':
                resultado = predecir_sentimiento(texto)
                resultado['texto_original'] = texto
                resultado['index'] = idx
                resultados.append(resultado)
            else:
                resultados.append({
                    'index': idx,
                    'error': 'Texto vacío',
                    'texto_original': texto
                })
        
        return jsonify({
            'total': len(textos),
            'resultados': resultados
        }), 200
    
    except Exception as e:
        return jsonify({
            'error': f'Error al procesar las predicciones: {str(e)}'
        }), 500


@app.route('/stats', methods=['GET'])
def stats():
    """
    Endpoint con estadísticas del modelo
    """
    return jsonify({
        'modelo': {
            'clases': etiquetas_nombres,
            'num_clases': len(etiquetas_nombres),
            'max_length': MAX_LEN,
            'vocabulario': config.get('MAX_WORDS', 'No disponible')
        },
        'info': {
            'descripcion': 'Modelo de Deep Learning para análisis de sentimientos',
            'dominio': 'Transporte público de Santiago',
            'arquitectura': 'Bidirectional LSTM + Embedding'
        }
    })


# ============================================
# MANEJO DE ERRORES
# ============================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint no encontrado',
        'mensaje': 'Verifica la URL y el método HTTP'
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        'error': 'Método no permitido',
        'mensaje': 'Verifica que estés usando el método HTTP correcto (GET/POST)'
    }), 405


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Error interno del servidor',
        'mensaje': 'Ocurrió un error al procesar tu petición'
    }), 500


# ============================================
# EJECUTAR APLICACIÓN
# ============================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("INICIANDO SERVIDOR FLASK")
    print("=" * 60)
    print("\nEndpoints disponibles:")
    print("  • GET  /           - Información de la API")
    print("  • GET  /health     - Estado del servidor")
    print("  • POST /predict    - Predicción de sentimiento")
    print("  • POST /predict_batch - Predicción múltiple")
    print("  • GET  /stats      - Estadísticas del modelo")
    print("\nEjemplo de uso:")
    print("  curl -X POST http://localhost:5000/predict \\")
    print("       -H 'Content-Type: application/json' \\")
    print("       -d '{\"texto\": \"El metro estaba limpio y llegó a tiempo\"}'")
    print("\n" + "=" * 60)
    print("Servidor corriendo en: http://localhost:5000")
    print("=" * 60)
    
    # Ejecutar en modo debug para desarrollo
    # En producción usar un servidor WSGI como Gunicorn
    app.run(debug=True, host='0.0.0.0', port=5000)

