# Análisis de Sentimientos mediante Deep Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?logo=googlecolab&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Deep_Learning-8B5CF6)

## Descripción del proyecto

Proyecto experimental de Inteligencia Artificial orientado al análisis de sentimientos mediante técnicas de Deep Learning y Procesamiento de Lenguaje Natural (NLP).

El objetivo principal consiste en implementar, entrenar, optimizar y comparar diferentes arquitecturas neuronales capaces de clasificar reseñas cinematográficas según su sentimiento positivo o negativo.

Las arquitecturas implementadas son:

- Simple Recurrent Neural Network (SimpleRNN).
- Long Short-Term Memory (LSTM).
- Transformer con mecanismos de autoatención.

El proyecto aborda el ciclo completo de desarrollo de un modelo de Deep Learning, desde el procesamiento de datos hasta la evaluación y el análisis de errores.

## Objetivos

- Implementar arquitecturas neuronales para la clasificación de textos.
- Aplicar técnicas de limpieza y procesamiento de lenguaje natural.
- Comparar el rendimiento de modelos recurrentes y Transformers.
- Optimizar hiperparámetros mediante experimentación.
- Evaluar la capacidad de generalización de los modelos.
- Identificar limitaciones y oportunidades de mejora.

## Conjunto de datos

Se utilizó el dataset IMDB Reviews, compuesto originalmente por 50.000 reseñas cinematográficas etiquetadas según su sentimiento.

| Característica | Cantidad |
|---|---:|
| Reseñas originales | 50.000 |
| Reseñas después de la limpieza | 49.578 |
| Registros eliminados | 422 |
| Datos de entrenamiento | 34.704 |
| Datos de validación | 7.437 |
| Datos de prueba | 7.437 |

La distribución de los datos se realizó mediante una división estratificada:

- Entrenamiento: 70%.
- Validación: 15%.
- Prueba: 15%.

## Metodología

El desarrollo experimental se organizó en las siguientes etapas:

1. Carga y exploración del conjunto de datos.
2. Análisis exploratorio de datos.
3. Limpieza y normalización de textos.
4. Eliminación de registros duplicados y etiquetas contradictorias.
5. División estratificada del conjunto de datos.
6. Vectorización de textos.
7. Implementación de arquitecturas neuronales.
8. Entrenamiento y validación de modelos.
9. Optimización de hiperparámetros.
10. Evaluación sobre datos de prueba independientes.
11. Análisis de predicciones y errores.
12. Elaboración de conclusiones.

## Arquitecturas implementadas

### SimpleRNN

Red neuronal recurrente utilizada como modelo de referencia para evaluar el procesamiento de información secuencial.

### LSTM

Arquitectura recurrente diseñada para capturar dependencias de largo plazo y reducir las dificultades asociadas al desvanecimiento del gradiente.

### Transformer

Arquitectura basada en mecanismos de autoatención, capaz de identificar relaciones contextuales entre los elementos de una secuencia.

Se implementó un Transformer basado en un codificador, adaptado específicamente a una tarea de clasificación binaria.

## Comparación de modelos

### Resultados de validación

| Modelo | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| SimpleRNN | 77,18% | 81,56% | 70,48% | 75,61% |
| LSTM | 85,36% | 87,24% | 82,96% | 85,05% |
| Transformer | 87,31% | 88,41% | 85,99% | 87,18% |
| Transformer optimizado | 87,71% | 87,28% | 88,40% | 87,84% |

El Transformer optimizado obtuvo el mayor F1-Score durante la validación, por lo que fue seleccionado para la evaluación final.

## Optimización de hiperparámetros

Se realizaron cinco experimentos para analizar el impacto de diferentes configuraciones de entrenamiento.

Las variables experimentales fueron:

- Número máximo de épocas.
- Tasa de aprendizaje.
- Tamaño del lote.

### Resultados experimentales

| Experimento | Configuración evaluada | F1-Score |
|---|---|---:|
| E1 | 15 épocas | 87,22% |
| E2 | Learning rate 0.0005 | 87,39% |
| E3 | Learning rate 0.002 | 87,84% |
| E4 | Batch size 32 | 86,88% |
| E5 | Batch size 128 | 86,64% |

### Configuración seleccionada

| Hiperparámetro | Valor |
|---|---:|
| Tamaño del vocabulario | 10.000 |
| Longitud máxima de secuencia | 200 |
| Dimensión del embedding | 64 |
| Tasa de aprendizaje | 0.002 |
| Tamaño del lote | 64 |
| Épocas máximas | 10 |
| Semilla aleatoria | 42 |
| Parámetros entrenables | 690.497 |

Se utilizó Early Stopping para reducir el riesgo de sobreajuste y recuperar los mejores pesos del modelo.

## Resultados finales

El Transformer optimizado fue evaluado utilizando un conjunto de prueba independiente.

| Métrica | Resultado |
|---|---:|
| Accuracy | 88,18% |
| Precision | 88,21% |
| Recall | 88,24% |
| F1-Score | 88,23% |
| Predicciones correctas | 6.558 |
| Predicciones incorrectas | 879 |
| Total de predicciones | 7.437 |

Los resultados muestran un rendimiento consistente entre los conjuntos de validación y prueba.


## Visualización de resultados

### Comparación de arquitecturas

![Comparación de modelos](images/model_comparison.png)

### Optimización de hiperparámetros

![Experimentos](images/hyperparameter_experiments.png)

### Resultados de prueba

![Resultados finales](images/test_results.png)

### Matrices de confusión

![Matrices de confusión](images/confusion_matrices.png)

### Capacidad de generalización

![Generalización](images/generalization.png)

### Confianza de las predicciones

![Confianza](images/prediction_confidence.png)

## Resultados experimentales descargables

- [Comparación de modelos](results/model_comparison.csv)
- [Experimentos de hiperparámetros](results/hyperparameter_experiments.csv)
- [Resultados de prueba](results/test_results.csv)
- [Generalización](results/generalization.csv)

## Tecnologías utilizadas

- Python.
- TensorFlow.
- Keras.
- NumPy.
- Pandas.
- Scikit-learn.
- Matplotlib.
- Seaborn.
- Google Colab.
- Jupyter Notebook.
- Git y GitHub.

## Estructura del repositorio

    deep-learning-sentiment-analysis/
    |-- notebooks/
    |   |-- sentiment_analysis.ipynb
    |-- README.md

## Instrucciones de ejecución

1. Clonar o descargar el repositorio.
2. Abrir el archivo notebooks/sentiment_analysis.ipynb en Google Colab.
3. Obtener una copia autorizada del dataset IMDB Reviews.
4. Activar la aceleración mediante GPU, si está disponible.
5. Ejecutar las celdas del Notebook de manera secuencial.
6. Cargar el conjunto de datos cuando sea solicitado.

El dataset debe contener las columnas review y sentiment.

El Notebook conserva los resultados originales de los experimentos realizados.

## Limitaciones

- El modelo fue evaluado específicamente sobre reseñas cinematográficas.
- El truncamiento de secuencias puede provocar pérdida de información en textos extensos.
- El sarcasmo y la ambigüedad lingüística pueden generar errores de clasificación.
- Los experimentos se realizaron utilizando una única semilla aleatoria.
- Las diferencias observadas entre modelos no demuestran significancia estadística.
- No se ha evaluado la generalización del modelo en otros dominios textuales.

## Mejoras futuras

- Implementar modelos preentrenados como BERT y RoBERTa.
- Realizar experimentos utilizando múltiples semillas aleatorias.
- Evaluar secuencias de mayor longitud.
- Mejorar la calibración de probabilidades.
- Desarrollar una aplicación interactiva de análisis de sentimientos.
- Implementar una API REST para realizar predicciones.
- Evaluar el modelo utilizando diferentes dominios textuales.
- Explorar técnicas de interpretabilidad de modelos neuronales.

## Conclusiones

La experimentación permitió identificar diferencias en el rendimiento de las arquitecturas recurrentes y los modelos basados en atención.

El Transformer optimizado presentó el mejor F1-Score entre las configuraciones evaluadas durante la validación, alcanzando posteriormente un F1-Score de 88,23% sobre el conjunto de prueba.

El proyecto destaca la importancia del procesamiento de datos, la experimentación controlada, la selección de hiperparámetros y la interpretación crítica de resultados en el desarrollo de soluciones de Inteligencia Artificial.

## Autora

**Lucía Salazar**

Estudiante de Ingeniería en Informática  
Mención Desarrollo de Software  
Duoc UC - Chile

Áreas de interés:

- Inteligencia Artificial.
- Machine Learning.
- Deep Learning.
- Desarrollo de Software.
- Procesamiento de Lenguaje Natural.

## Contexto académico

Proyecto desarrollado de manera individual en el contexto de la asignatura Deep Learning (DLY0100), durante el año 2026.

El conjunto de datos original no se redistribuye en este repositorio.

