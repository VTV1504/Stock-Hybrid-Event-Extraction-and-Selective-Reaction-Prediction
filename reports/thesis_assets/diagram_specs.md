# Diagram Specifications

## 1. Overall System Architecture
News -> extraction -> validation -> price windows -> features -> labels -> XGBoost -> selective output -> reaction analysis

Recommended visual layout: left-to-right pipeline with two side annotations:
- LLM is used only for information extraction.
- XGBoost is the central prediction model.

## 2. Selective Prediction Logic
Event -> signal zone qualification -> high/medium/low signal -> predict or abstain

Decision notes:
- high_signal: prediction allowed with coverage and validation warning.
- medium_signal: cautious prediction.
- low_signal: abstain.

## 3. Event Reaction Analysis
Corporate action -> event window -> abnormal return/CAR/volume shock -> reaction profile

Recommended visual layout: event type blocks feeding into event-window metrics and descriptive reaction profiles.
