# Declaración de uso de IA generativa

Declaración basada en el modelo de seis campos UNED/ACRL AID Framework.

## Estudiante

- **Nombre y apellidos**: Raúl Badillo Lora
- **Repositorio (URL)**: https://github.com/az-rbl/RL_trading
- **Asignatura**: Aprendizaje por Refuerzo

## 1. Herramientas utilizadas

| Herramienta | Modalidad | Versión / modelo | Plan |
|---|---|---|---|
| GitHub Copilot CLI | Mixta: conversación con agente de código y uso de herramientas | CLI 1.0.118; modo Auto (el modelo subyacente no se expone en esta sesión) | Free |

GPT-6-Luna se usa únicamente como **referencia hipotética para estimar tarifas** en la sección 7. No se afirma que haya sido el modelo que procesó esta sesión ni que la cifra represente el costo real.

## 2. Propósito del uso

| Fase del proyecto | Propósito |
|---|---|
| Análisis exploratorio del dataset | Revisar los ejemplos y la estructura de los CSV OHLCV disponibles, así como identificar los períodos de entrenamiento y evaluación. |
| Implementación del forward pass | Crear una red neuronal DQN que produzca valores Q para las acciones mantener, comprar y cerrar. |
| Implementación del backward pass | Implementar el aprendizaje DQN con replay buffer, red objetivo y actualización de pesos mediante autograd y pérdida Huber. |
| Diseño del optimizador | Usar Adam para actualizar la red durante el entrenamiento. |
| Experimentos e hiperparámetros | Configurar entrenamiento reproducible y backtest histórico; guardar checkpoint, métricas y gráficas. |
| Redacción del reporte | Elaborar `reporte.md` con el método, el desempeño histórico y las gráficas. |
| Tests | Añadir pruebas focalizadas y ejecutar la suite del repositorio; se registraron 27 pruebas aprobadas. |
| Otro: controles y datos | Implementar carga y validación de CSV, simulación long-only y controles de comisión y exposición. |

## 3. Prompts o instrucciones proporcionadas

1. «Programa un agente de trading coloca el código en la raíz del proyecto».
2. «Necesito que sea un DQN guarda gráficas de su funcionamiento».
3. «Implementemos».
4. «Elabora un `reporte.md` donde expliques lo que se hizo y el desempeño del modelo; incluye las gráficas».

## 4. Uso del contenido generado

| Tarea | Herramienta | Output de la IA | Mi intervención |
|---|---|---|---|
| Agente DQN y backtest | GitHub Copilot CLI | Código de entrenamiento y evaluación histórica, checkpoint, métricas y gráficas. | Revisé el código y no consideré necesario modificarlo. En la interacción se ejecutaron pruebas y un backtest con los CSV incluidos. |
| Informes del proyecto | GitHub Copilot CLI | `reporte.md` con resumen, resultados, limitaciones e imágenes enlazadas; borrador de esta declaración. | Pedí que se documentaran los resultados y las gráficas. Aclaré que GPT-6-Luna solo debía servir como supuesto para el cálculo monetario y que no era el costo real. |

## 5. Revisión y edición

- [ ] Revisé todo el código generado por IA y lo modifiqué según el contexto.
- [x] Revisé el código y no fue necesario modificarlo.
- [ ] No revisé la mayor parte del código generado.
- [ ] No usé IA (N/A).

La selección refleja la respuesta proporcionada por el estudiante; no se asignó un porcentaje numérico de revisión.

## 6. Limitaciones y consideraciones éticas

- El agente se evaluó con datos históricos de un activo y un período; el resultado no garantiza rendimiento futuro.
- El backtest no modela todos los costos de operar en vivo y no está conectado a un broker ni envía órdenes.
- El código generado se revisó y se contrastó con pruebas, pero las métricas históricas no deben presentarse como una promesa de ganancias.
- El costo de IA de la sección siguiente es una estimación ilustrativa, no un cargo real ni una medición de facturación.

## 7. Costo de IA

### Métricas de la conversación

Estimación aproximada del texto visible de la conversación entre el usuario y la IA. Se excluyeron instrucciones internas y mensajes de herramientas; no es un registro de tokens facturados. El cálculo de contexto acumulado también es una aproximación.

| Métrica | Símbolo | Estimación |
|---|---:|---:|
| Tokens del usuario | T_usuario | 300 |
| Tokens de la IA | T_IA | 380 |
| Tamaño textual total | T_text | 680 |
| Carga computacional estimada | T_compute | 2.180 |
| Factor de reprocesamiento | R | 3,21 |
| Costo monetario estimado | C_estimado | $0,01 USD (rango ilustrativo: $0,00–$0,02 USD) |

### Parámetros de costo asumidos

| Parámetro | Símbolo | Valor asumido |
|---|---:|---:|
| Precio por token de input | P_input | $0,000002 USD/token ($2,00 por millón) |
| Precio por token de output | P_output | $0,000008 USD/token ($8,00 por millón) |
| Tokens de input totales | T_input | 1.800 |
| Tokens de output totales | T_output | 380 |

Para este cálculo se usó GPT-6-Luna **solo como referencia hipotética de tarifas**; los precios por millón anteriores son supuestos ilustrativos, no una tarifa verificada. Con ellos, el cálculo da aproximadamente $0,00664 USD, redondeado a $0,01 USD. **No representa lo que realmente costó la sesión.**

La conversación fue analizada mediante una estimación de tres métricas:

- Tamaño textual total: **T_text ≈ 680 tokens**.
- Carga computacional conversacional estimada: **T_compute ≈ 2.180 tokens**.
- Factor de reprocesamiento: **R ≈ 3,21**.
- Costo total de sesión: **≈ $0,01 USD**, bajo los supuestos anteriores; no es un costo real.

**Interpretación:** el contexto acumulado estimado supera el tamaño textual porque se considera que parte del historial se vuelve a procesar en respuestas posteriores. Tanto los tokens como el monto tienen incertidumbre y no deben confundirse con datos de facturación.

**Comentario del estudiante (2–3 líneas):**  
Me parece que se obtuvo un buen valor por los tokens invertidos. La cifra monetaria es solo una aproximación y no representa lo que realmente me costó.

## 8. Reflexión general

La IA ayudó a implementar y documentar un agente DQN y su evaluación histórica.  
Revisé el código y consideré que no hacía falta modificarlo.  
En la interacción se registraron 27 pruebas aprobadas y un backtest con los datos del proyecto.  
La experiencia mostró que la calidad de la ayuda depende del contexto técnico proporcionado.  
Veo que a la IA le cuesta más cuando no conoce bien el entorno donde va a trabajar.  
La próxima vez prepararía una descripción más completa de ese entorno antes de pedir la implementación.  
También tendría presente que un resultado histórico no garantiza el desempeño futuro.
