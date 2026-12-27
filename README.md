# GIFT

**Graph-free traffic forecasting across cities.**

GIFT uses synchronized speed readings from one city to learn which sensors can help predict a slowdown at another location. It adapts to a new city with **two days of local observations** and recalculates sensor weights for each forecast.

## 📚 What's inside

- [**Model**](gift/model.py) · TIDE, SIDE and the forecasting head
- [**Training**](gift/engine.py) · Source pretraining, target adaptation and evaluation
- [**Experiments**](run_experiments.py) · Four transfer directions and five random seeds
- **Tests** · [Model behavior](tests/test_models.py) and [end-to-end training](tests/test_pipeline.py)

## 🧩 How GIFT works

GIFT uses the last **12 readings** at each sensor to predict the **next 6**.

- **TIDE** predicts each new reading from the previous three. It encodes the sensor's speed history together with the differences between observed and predicted speeds.
- **SIDE** matches sensors by traffic pattern, average speed and variability. Each sensor uses these matches to weight messages from across the city.

During adaptation, GIFT keeps the learned interaction projections and gates fixed while updating the encoders, local predictor and forecasting layers.

## 🚀 Getting started

Use **Python 3.10** and **PyTorch 2.1.2**. Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 🗂️ Prepare the data

Get METR-LA and PEMS-BAY from [DCRNN](https://github.com/liyaguang/DCRNN#data-preparation) and Chengdu and Shenzhen through [DiDi GAIA](https://github.com/didi/TrafficIndex#gaia-open-dataset). For a single transfer, prepare the two datasets in that pair.

| Dataset | Sensors | Interval | File |
| --- | ---: | ---: | --- |
| METR-LA | 207 | 5 min | `data/metr-la/dataset.npy` |
| PEMS-BAY | 325 | 5 min | `data/pems-bay/dataset.npy` |
| Chengdu | 524 | 10 min | `data/chengdu/dataset.npy` |
| Shenzhen | 627 | 10 min | `data/shenzhen/dataset.npy` |

[`prepare_data.py`](prepare_data.py) converts timestamped HDF5 files or NumPy speed matrices into this format. To prepare the two highway datasets, run the following commands.

```bash
python -m pip install -r requirements-data.txt
python prepare_data.py --input metr-la.h5 --interval-minutes 5 \
  --output data/metr-la/dataset.npy
python prepare_data.py --input pems-bay.h5 --interval-minutes 5 \
  --output data/pems-bay/dataset.npy
```

Each [dataset](configs/datasets.json) has shape `[time, sensors, 2]`. The two channels store speed and time of day. GIFT uses the speed channel.

## 🏋️ Train and evaluate

Run **METR-LA → PEMS-BAY** with seed 0.

```bash
python run_experiments.py --directions LA_BAY --seeds 0 --execute
```

This trains GIFT on the first 70% of METR-LA for 100 epochs, adapts it to the first two days of PEMS-BAY for 50 epochs and evaluates forecasts from day 3 onward.

Run all four directions with seeds 0–4.

```bash
python run_experiments.py --execute
```

Use `--device cpu` for CPU training. Omit `--execute` to preview the commands.

| Source → Target | Configuration | Forecast times |
| --- | --- | --- |
| METR-LA → PEMS-BAY | [`LA_BAY`](configs/la_bay.json) | 5, 15, 30 min |
| PEMS-BAY → METR-LA | [`BAY_LA`](configs/bay_la.json) | 5, 15, 30 min |
| Chengdu → Shenzhen | [`CD_SZ`](configs/cd_sz.json) | 10, 30, 60 min |
| Shenzhen → Chengdu | [`SZ_CD`](configs/sz_cd.json) | 10, 30, 60 min |

## 📊 Read the results

The example saves both checkpoints (`source.pt` and `adapted.pt`) and the evaluation results (`adapted_result.json`) in `outputs/LA_BAY/seed0/`.

In the JSON file, the `metrics` section lists MAE, MAPE (%) and RMSE in the order given by `reported_minutes`. For example, `metrics.reported_mae[2]` gives the 30-minute MAE for METR-LA → PEMS-BAY.

To export predictions from a saved model, run the evaluation script.

```bash
python evaluate.py --checkpoint outputs/LA_BAY/seed0/adapted.pt \
  --output outputs/LA_BAY/seed0/evaluation.json \
  --save-predictions outputs/LA_BAY/seed0/predictions.npy
```

## 📄 License

[MIT License](LICENSE) · [Data and third-party notices](THIRD_PARTY_NOTICES.md) · [Citation](CITATION.cff)
