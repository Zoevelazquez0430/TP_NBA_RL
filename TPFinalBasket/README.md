# TPFinalBasket

Agente de RL (PPO, Stable-Baselines3) que aprende a encestar en un
environment de básquet 2D hecho con Gymnasium. Track B: ambiente propio +
librería de RL ya implementada.

## Estructura del proyecto

```
TPFinalBasket/
├── enviroments/             # el environment Gymnasium (basketballEnv.py)
├── train.py                 # funciones genéricas: create_env, create_model, train, evaluate
├── visualize.py              # visualizador pygame genérico
│
├── trainExp2.py              # Experimento 2: posición inicial random
├── visualizeExp2.py          # visualizador de Experimento 2
│ (trainExp3.py / trainExp4.py se van a agregar aquí mismo cuando estén listos)
│
├── analysis/                 # herramientas de análisis puntual, no parte del pipeline principal
│   ├── rewardTuning.py       # grid search de rewards (define REWARD_TWO/THREE/MISS_PENALTY)
│   ├── sweepEntCoef.py       # sweep de ent_coef
│   ├── sweepNetArch.py       # sweep de arquitectura de red
│   ├── evalShotDistances.py  # histograma de distancias de tiro de un modelo entrenado
│   └── PlotLearningCurves.py # curva de aprendizaje a partir de evaluations.npz
│
├── results/                  # TODO lo que generan los entrenamientos/análisis
│   ├── models/, logs/, tensorboard/       → Experimento 1
│   ├── models_exp2/, logs_exp2/, tensorboard_exp2/  → Experimento 2
│   ├── plots/                # gráficos generados (notebook + analysis/)
│   └── sweeps/                # CSVs y gráficos de los sweeps de hiperparámetros
│
└── Experiments.ipynb          # notebook con el desarrollo y resultados de Experimento 1
```

## Convención para cada experimento nuevo

Cada experimento tiene **su propio par de scripts y su propia carpeta de
resultados**, para no pisar nunca el trabajo de los anteriores:

| Archivo / carpeta              | Exp 1 (baseline) | Exp 2 (random spawn) | Exp 3 (defensor estático) | Exp 4 (defensor dinámico) |
|---------------------------------|------------------|------------------------|------------------------------|------------------------------|
| Script de entrenamiento         | `train.py`       | `trainExp2.py`         | `trainExp3.py` *(a crear)*    | `trainExp4.py` *(a crear)*    |
| Visualizador                    | `visualize.py`   | `visualizeExp2.py`     | `visualizeExp3.py` *(a crear)*| `visualizeExp4.py` *(a crear)*|
| Modelos                         | `results/models/`| `results/models_exp2/` | `results/models_exp3/`        | `results/models_exp4/`        |
| Logs (evaluations.npz)          | `results/logs/`  | `results/logs_exp2/`   | `results/logs_exp3/`          | `results/logs_exp4/`          |
| Tensorboard                     | `results/tensorboard/`| `results/tensorboard_exp2/`| `results/tensorboard_exp3/`| `results/tensorboard_exp4/`|

**`train.py` y `visualize.py` nunca se modifican** para agregar
comportamiento nuevo: cualquier feature nueva del environment (defensor,
etc.) se agrega como parámetro opcional del constructor de
`BasketballEnv`, con default `False`/`None`, tal como se hizo con
`random_start` para Experimento 2. Así correr `train.py` siempre
reproduce Experimento 1 exactamente igual, sin importar qué se agregue
después.

## Cómo correr cada cosa

```bash
# Experimento 1 (baseline)
python train.py
python visualize.py

# Experimento 2 (random spawn)
python trainExp2.py
python visualizeExp2.py

# Análisis puntual (se corren una vez, no son parte del pipeline normal)
python analysis/rewardTuning.py
python analysis/sweepEntCoef.py
python analysis/sweepNetArch.py
python analysis/evalShotDistances.py --model results/models/ppo_basketball_final.zip
python analysis/PlotLearningCurves.py results/logs/evaluations.npz
```

## Notas

- `enviroments/` tiene ese nombre (con el typo) a propósito — así arrancó
  el proyecto y cambiarlo ahora rompería todos los imports existentes.
- Los scripts en `analysis/` agregan el directorio padre a `sys.path`
  para poder importar `train.py` y `enviroments/` desde un nivel más
  abajo; no hace falta tocar nada para que funcionen.
