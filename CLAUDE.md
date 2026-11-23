{\rtf1\ansi\ansicpg1252\cocoartf2870
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 # Buffett Engine\
\
Lee el brief completo: @docs/Buffett_Engine_Brief.md\
Los benchmarks salen de: docs/Buffett_Metrics_Guide.xlsx\
\
## Reglas de trabajo\
- Trabaja por fases, en el orden de la secci\'f3n 10 del brief.\
- No empieces la Capa 2 (ML) hasta que la Capa 1 coincida con los 10-K reales.\
- No uses LLM ni APIs de pago. Solo EDGAR y yfinance.\
- Respeta el l\'edmite de la SEC (unas 10 solicitudes por segundo) y cachea todo.\
- El User-Agent de la SEC est\'e1 en el archivo .env (variable SEC_USER_AGENT). Nunca lo pongas en el c\'f3digo.\
- Escribe pruebas con pytest para cada m\'f3dulo.\
- Antes de escribir c\'f3digo en cada fase, dame un plan para aprobar.\
- Al terminar cada fase, haz un commit de git.\
- "Verificado" requiere evidencia: enlace a la fuente, secci\'f3n, valor de la fuente y valor del motor. Sin eso no se escribe "verificado", "validado" ni "comprobado a mano".\
- Los resultados vienen de la salida de un script guardado en el repo. No se transcriben de memoria ni a mano.\
- No se afloja ninguna tolerancia de un test sin mi aprobaci\'f3n expl\'edcita.\
- Antes y despu\'e9s de cada cambio del motor corre `python -m scripts.check_regression`: compara las verificaciones contra los 10-K y los conteos de etiquetas con la foto base (tests/test_regression_baseline.py). Toda diferencia se explica; la base solo se actualiza con `--accept "motivo"`, que queda en results/baseline/changes.md.}