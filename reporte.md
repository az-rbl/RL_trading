# Informe del agente de trading DQN

## Resumen

Se implementó `trading_agent.py` en la raíz del proyecto. El programa carga CSV OHLCV, entrena un agente DQN propio y realiza un backtest histórico; no importa código de `examples/` ni envía órdenes a un broker.

El agente observa las últimas 10 barras —movimientos OHLC, volumen y estado de posición— y elige entre mantener la posición actual, comprar o cerrarla. El entrenamiento utiliza replay buffer, una red objetivo y exploración epsilon-greedy. Se entrenó durante 30 episodios con los datos de 2015 (`data/YNDX_150101_151231.csv`) y se evaluó cronológicamente con los datos de 2016 (`data/YNDX_160101_161231.csv`).

## Configuración y resultados

El backtest comenzó con 10.000 unidades de capital, limitó cada posición a un máximo del 10% del capital y aplicó una comisión del 0,1% por operación. La estrategia es long-only, sin apalancamiento.

| Métrica | Resultado |
| --- | ---: |
| Capital inicial | 10.000,00 |
| Capital final | 10.044,81 |
| Retorno total | +0,45% (+44,81) |
| Drawdown máximo | 2,57% |
| Operaciones cerradas | 38 |
| Operaciones ganadoras | 29 (76,32%) |

La tasa de operaciones ganadoras no refleja por sí sola el riesgo: la operación con mayor pérdida registrada tuvo un resultado neto aproximado de −194,05. El backtest no incluye un benchmark comparativo, y sus resultados no demuestran que la estrategia vaya a rendir igual en otros períodos.

## Gráficas

La primera gráfica muestra la recompensa acumulada por episodio y la pérdida media de entrenamiento. La segunda compara el precio de cierre con la curva de capital; los triángulos marcan compras y cierres.

![Recompensa y pérdida durante el entrenamiento](trading_outputs/training_curves.png)

![Precio, operaciones y evolución del capital](trading_outputs/backtest_equity.png)

## Alcance y limitaciones

Los resultados son exclusivamente históricos y dependen de estos datos, parámetros y semilla. La simulación no modela todos los costos reales —por ejemplo, deslizamiento, impuestos o latencia— y no debe interpretarse como una predicción ni como recomendación de inversión. El agente no está conectado a un broker y no realiza trading en vivo.

El checkpoint entrenado está en `trading_outputs/dqn_checkpoint.pt`; el detalle de operaciones y configuración está en `trading_outputs/metrics.json`. Las dependencias se declaran en `requirements.txt`.
