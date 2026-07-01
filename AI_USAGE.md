# AI Usage

## 2026-06-30

## LAB 5 - Embeddings y busqueda semantica

### Analisis inicial del Lab 5 y entorno FastText

- Herramienta: Codex / ChatGPT.
- Solicitud: analizar primero el Lab 5 de la clase `260623`, crear este archivo `AI_USAGE.md` en la carpeta de la clase y explicar como instalar FastText en Ubuntu 24.04.
- Ayuda recibida: revise la estructura de `Clase-260623`, inspeccione las celdas del notebook `Lab5_Embeddings_Busqueda_Semantica.ipynb` e identifique los bloques `TODO` principales: carga de FastText, vecinos, similitud coseno, analogias, vector promedio de documento, buscador semantico, comparacion contra TF-IDF/BM25 y reevaluacion con metricas del Lab 3.
- Observacion de entorno: el notebook espera `corpus_procesado.json` en la carpeta de ejecucion, pero en `Clase-260623` aun no esta presente; para ejecutar localmente se debe copiar desde una clase/lab previo o regenerarlo con el pipeline del Lab 1.
- Nota de instalacion: FastText en Ubuntu 24.04 conviene instalarlo dentro de un `venv` con `pip`, despues de instalar compilador y cabeceras de Python, porque el paquete Python compila extensiones C++.
- Decision propia del estudiante: este archivo queda como bitacora; cualquier uso futuro de IA para completar celdas `TODO`, depurar errores, redactar respuestas o interpretar resultados debe agregarse aqui con solicitud, ayuda recibida, cambios hechos y verificacion.

### Script de setup para ejecutar Lab 5

- Herramienta: Codex / ChatGPT.
- Solicitud: crear un `setup.sh` para que al correr un solo script se instale todo lo necesario para ejecutar el Lab 5.
- Ayuda recibida: tome como referencia los scripts de setup de clases previas y adapte el flujo a Lab 5, que necesita dependencias de NLP, Jupyter, FastText y el modelo preentrenado `cc.es.300.bin`.
- Cambios hechos: agregue `Clase-260623/setup.sh` con instalacion de dependencias del sistema (`build-essential`, `python3-dev`, `python3-venv`), instalacion Python (`numpy`, `scipy`, `matplotlib`, `scikit-learn`, `nltk`, `spacy`, `ipykernel`, `jupyterlab`, `nbconvert`, `pybind11`, `fasttext`), descarga de `es_core_news_sm`, copia automatica de `corpus_procesado.json` desde clases previas si falta y descarga/carga de prueba del modelo FastText en espanol.
- Detalle de compatibilidad: el script detecta Colab y ahi instala en el Python actual; fuera de Colab crea/reusa el `venv` del repositorio y registra el kernel `DataMining Clase 260623`.
- Verificacion: revise la sintaxis con `bash -n Clase-260623/setup.sh`. No ejecute el script completo porque descarga el modelo FastText en espanol, que puede ocupar varios GB.

### Ajuste para abrir JupyterLab localmente

- Herramienta: Codex / ChatGPT.
- Solicitud: al ejecutar el script no aparecia la interfaz web del notebook/Colab.
- Ayuda recibida: explique la diferencia entre Colab y ejecucion local: en Colab el script solo prepara el runtime, mientras que en Ubuntu local debe arrancarse JupyterLab para ver una interfaz web.
- Cambios hechos: modifique `setup.sh` para que, fuera de Colab, al terminar el setup ejecute JupyterLab apuntando directamente a `Lab5_Embeddings_Busqueda_Semantica.ipynb`; tambien agregue `LAUNCH_JUPYTER=0` como forma de instalar sin abrir la interfaz.
- Verificacion: revise la sintaxis del script con `bash -n Clase-260623/setup.sh`.

### Celda A.1 - Carga de FastText

- Herramienta: Codex / ChatGPT.
- Solicitud: completar la celda inicial de FastText y explicar con comentarios que hace cada parte del snippet.
- Ayuda recibida: reemplace el `raise NotImplementedError` por una funcion `vec(palabra)` que devuelve `ft.get_word_vector(palabra)` y agregue comentarios sobre instalacion, importacion, descarga del modelo, carga del binario, consulta de vectores, dimension del embedding y tamano del vocabulario.
- Cambios hechos: la celda A.1 ahora descarga/carga `cc.es.300.bin`, define `vec`, imprime `ft.get_dimension()` y `len(ft.get_words())`.
- Verificacion: valide que el notebook sigue siendo JSON valido y que la celda ya no contiene `NotImplementedError`.

## LAB 6 - Fine-Tuning BERT

### Celda inicial - Dependencias, GPU y limpieza de memoria

- Herramienta: Codex / ChatGPT.
- Solicitud: empezar el Lab 6 y mantener el mismo `AI_USAGE.md`; revisar la celda inicial con instalacion de `transformers`, `sentence-transformers`, `datasets`, `seqeval` y `accelerate`, deteccion de GPU y funcion `liberar_memoria`.
- Ayuda recibida: identifique que la celda prepara el entorno de Colab para tareas con modelos de Hugging Face, imprime si hay GPU disponible y define una utilidad para limpiar RAM/VRAM entre entrenamientos.
- Cambios hechos: no modifique directamente el notebook; proporcione una version comentada del snippet para que el estudiante la revise antes de pegarla.
- Verificacion: inspeccione `Lab6_FineTuning_BERT.ipynb` y confirme que esta celda aparece al inicio del laboratorio y que `liberar_memoria()` se reutiliza despues de borrar modelos.

### Celda de carga del corpus chiapaneco

- Herramienta: Codex / ChatGPT.
- Solicitud: continuar Lab 6 con la celda que carga `corpus_procesado.json` y `corpus_crudo.json` para usar el corpus solo en la inferencia final de cada parte.
- Ayuda recibida: explique que `corpus_procesado.json` aporta ids, titulos y tokens procesados, mientras que `corpus_crudo.json` conserva el texto original para probar modelos sobre documentos legibles.
- Cambios hechos: no modifique directamente el notebook; proporcione una version comentada del snippet para revision del estudiante.
- Verificacion: la explicacion conserva la intencion del notebook: el corpus local se carga para inferencia/evaluacion posterior, no para entrenar los modelos principales.

### SentenceTransformer sin afinar - Linea base nDCG

- Herramienta: Codex / ChatGPT.
- Solicitud: completar la celda que carga `SentenceTransformer('hiiamsid/sentence_similarity_spanish_es')`, reutiliza qrels y mide el nDCG del modelo sin afinar.
- Ayuda recibida: explique los warnings de `tqdm`, de importacion de `losses` y de solicitudes no autenticadas al Hub de Hugging Face; propuse codigo para crear embeddings del corpus, buscar por coseno y calcular nDCG@5 medio como linea base.
- Cambios hechos: no modifique directamente el notebook; proporcione una version de celda para que el estudiante la revise antes de pegarla.
- Verificacion: el codigo propuesto elimina el `raise NotImplementedError`, conserva el modelo sin fine-tuning y genera una tabla de nDCG por consulta mas el promedio.

### Implementacion completa del Lab 6

- Herramienta: Codex / ChatGPT.
- Solicitud: completar el Lab 6 para poder estudiarlo y explicar que hace cada parte.
- Ayuda recibida: revise todas las celdas `TODO` de `Lab6_FineTuning_BERT.ipynb` y complete las tres secciones del laboratorio: Sentence-BERT con qrels, clasificacion de sentimiento con `tweet_sentiment_multilingual` y NER con `conll2002`.
- Cambios hechos en Parte A: agregue `qrels`, funciones `emb_corpus`, `buscar_sbert`, `dcg_at_k`, `ndcg_at_k` y `ndcg_medio`; calcule linea base de SBERT sin afinar; cree pares positivos con `InputExample`; afine con `MultipleNegativesRankingLoss`; recalcule nDCG y agregue una busqueda nueva con el modelo afinado.
- Cambios hechos en Parte B: cargue clases y mapeos de sentimiento, submuestree train/test para ejecucion rapida, tokenice con BETO, cree `AutoModelForSequenceClassification`, `Trainer`, metricas `accuracy` y `f1_macro`, reporte por clase, matriz de confusion y pipeline de inferencia sobre frases propias y corpus chiapaneco.
- Cambios hechos en Parte C: cargue etiquetas NER de CoNLL-2002, implemente tokenizacion y alineacion de etiquetas con subpalabras usando `-100`, cree `AutoModelForTokenClassification`, `DataCollatorForTokenClassification`, entrenamiento con `Trainer`, evaluacion con `seqeval` y pipeline NER sobre tres documentos del corpus.
- Cambios de datos: copie `corpus_crudo.json` desde `Clase-260616` a `Clase-260623`, porque Lab 6 lo necesita para inferencia final.
- Verificacion: valide que `Lab6_FineTuning_BERT.ipynb` sigue siendo JSON valido, que no quedan `raise NotImplementedError` en celdas evaluables y que las celdas Python no tienen errores de sintaxis. No ejecute entrenamientos completos porque descargan modelos/datasets y pueden tardar varios minutos en GPU.

### Correccion de carga de dataset de sentimiento con datasets 5.x

- Herramienta: Codex / ChatGPT.
- Solicitud: corregir el error `RuntimeError: Dataset scripts are no longer supported` al cargar `cardiffnlp/tweet_sentiment_multilingual`.
- Ayuda recibida: diagnostique que el entorno usa `datasets 5.0.0`, version que ya no soporta datasets antiguos basados en scripts remotos `.py`; probe un dataset alternativo compatible con etiquetas de sentimiento en espanol.
- Cambios hechos: actualice la celda B.1 para intentar primero `cardiffnlp/tweet_sentiment_multilingual` y, si falla, usar `Kenpache/multilingual-financial-sentiment` filtrado a `language == 'es'`; tambien normalice etiquetas string a ids enteros y guarde `text_col` para soportar columnas `text` o `sentence`.
- Cambios relacionados: actualice la celda B.2 para tokenizar `batch[text_col]`, de modo que funcione tanto con el dataset original como con el fallback.
- Verificacion: valide sintaxis de las celdas B.1 y B.2. El fallback fue probado localmente con `datasets 5.0.0`.

### Compatibilidad de Trainer con transformers 5.x

- Herramienta: Codex / ChatGPT.
- Solicitud: corregir en B.3 el error `Trainer.__init__() got an unexpected keyword argument 'tokenizer'`.
- Ayuda recibida: diagnostique que el entorno usa `transformers 5.12.1`, donde `Trainer` ya no acepta `tokenizer=` y espera `processing_class=`; tambien explique que el reporte de pesos `UNEXPECTED/MISSING` es normal al cargar BETO preentrenado en una cabeza de clasificacion nueva.
- Cambios hechos: actualice B.3 para crear `Trainer` con `processing_class=tok` y fallback a `tokenizer=tok` si se usa una version vieja; aplique el mismo ajuste preventivo en C.3 para NER.
- Verificacion: valide sintaxis de las celdas B.3 y C.3.

### Correccion completa de Parte C - NER con CoNLL-2002

- Herramienta: Codex / ChatGPT.
- Solicitud: corregir errores en todo el apartado C de Lab 6.
- Ayuda recibida: diagnostique que `datasets 5.x` tambien bloquea `load_dataset('conll2002')` porque depende de un script remoto `.py`; localice los archivos oficiales `esp.train.gz`, `esp.testa.gz` y `esp.testb.gz` de CoNLL-2002 en la pagina de recursos NERC de UPC.
- Cambios hechos: reemplace la carga de `conll2002` por descarga directa con `urllib.request`, descompresion con `gzip` y parseo del formato CoNLL (`token POS etiqueta_NER`) a un `DatasetDict` con columnas `tokens` y `ner_tags`.
- Cambios relacionados: mantuve el esquema BIO `O`, `B/I-LOC`, `B/I-MISC`, `B/I-ORG`, `B/I-PER`; conserve la alineacion de etiquetas con subpalabras y ajuste la limpieza final para no fallar si alguna variable no existe.
- Verificacion: probe localmente que C.1 descarga 8323 oraciones de train, 1915 de validation y 1517 de test; tambien probe que C.2 tokeniza y alinea etiquetas correctamente en una muestra pequena. Valide sintaxis de las celdas C.1 a C.5.
