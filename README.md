<h1 align="center">GIFT</h1>

<h3 align="center">Bringing Accurate and Efficient Traffic Forecasting to Data-Scarce Cities<br>via Transferable Graph-Free Interaction</h3>

<p align="center">GIFT learns how traffic sensors interact in one city and adapts to another with <strong>two days of observations</strong>.</p>

## Updates/News

🚩 **News (Oct. 2026):** GIFT has been released as an open-source framework for cross-city few-shot traffic forecasting.

## 📖 Introduction

A slowdown on one road can help predict congestion on another. When a forecasting model moves from Los Angeles to the Bay Area, both the roads and the sensors change. What can the model carry over?

**GIFT transfers a graph-free matching rule.** It learns from synchronized speed readings in Los Angeles, then uses the latest readings in the Bay Area to decide which sensors can help at each location. Those weights change with every forecast.

- **TIDE builds each sensor’s message.** It pairs recent traffic history with deviations from locally predicted speeds.
- **SIDE weights the messages for each receiving sensor.** It considers recent traffic patterns, average speed and variability when matching sensors across the city.

With two days of target observations, GIFT achieves the lowest mean error in **22 of 24 settings** across four traffic datasets.

![GIFT architecture showing how TIDE encodes local traffic, SIDE aggregates sensor messages and the forecast head predicts future speeds](figures/framework.png)

## 📊 Datasets

Choose a pair of cities and save each dataset as `dataset.npy` in its folder.

- [**DCRNN**](https://github.com/liyaguang/DCRNN#data-preparation) · METR-LA and PEMS-BAY, sampled every 5 minutes
- [**DiDi GAIA**](https://github.com/didi/TrafficIndex#gaia-open-dataset) · Chengdu and Shenzhen, sampled every 10 minutes

| Dataset | Sensors | Folder |
| --- | ---: | --- |
| METR-LA | 207 | `data/metr-la/` |
| PEMS-BAY | 325 | `data/pems-bay/` |
| Chengdu | 524 | `data/chengdu/` |
| Shenzhen | 627 | `data/shenzhen/` |

Each [dataset](configs/datasets.json) has shape `[time, sensors, 2]`. The first channel records traffic speed and the second records time of day. GIFT uses the speed channel.

## 🚀 Getting Started

### Installation

Use **Python 3.10** and run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Prepare METR-LA and PEMS-BAY

Place `metr-la.h5` and `pems-bay.h5` in the repository root. [`prepare_data.py`](prepare_data.py) converts the speed readings into the arrays used by GIFT.

```bash
python -m pip install -r requirements-data.txt
python prepare_data.py --input metr-la.h5 \
  --interval-minutes 5 \
  --output data/metr-la/dataset.npy
python prepare_data.py --input pems-bay.h5 \
  --interval-minutes 5 \
  --output data/pems-bay/dataset.npy
```

### Train in Los Angeles and adapt to the Bay Area

```bash
python run_experiments.py --directions LA_BAY \
  --seeds 0 --execute
```

This trains GIFT on the first 70% of METR-LA for 100 epochs, adapts it to the first two days of PEMS-BAY for 50 epochs and evaluates forecasts from day 3 onward.

The run saves `source.pt`, `adapted.pt` and `adapted_result.json` in `outputs/LA_BAY/seed0/`. To find the 30-minute MAE, open `adapted_result.json` and read `metrics.reported_mae[2]`.

### Run all four transfers

GIFT uses 12 readings to forecast the next 6. The table lists the forecast times reported at steps 1, 3 and 6 for each transfer.

| Transfer | Config | Horizons |
| --- | --- | --- |
| METR-LA → PEMS-BAY | [`LA_BAY`](configs/la_bay.json) | 5, 15, 30 min |
| PEMS-BAY → METR-LA | [`BAY_LA`](configs/bay_la.json) | 5, 15, 30 min |
| Chengdu → Shenzhen | [`CD_SZ`](configs/cd_sz.json) | 10, 30, 60 min |
| Shenzhen → Chengdu | [`SZ_CD`](configs/sz_cd.json) | 10, 30, 60 min |

Run all four configurations with seeds 0–4.

```bash
python run_experiments.py --execute
```

Use `--device cpu` for CPU training. Omit `--execute` to preview the commands.

### Export predictions

```bash
run=outputs/LA_BAY/seed0
python evaluate.py --checkpoint "$run/adapted.pt" \
  --output "$run/evaluation.json" \
  --save-predictions "$run/predictions.npy"
```

## 🔗 Resources

[Model](gift/model.py) · [Training](gift/engine.py) · [Evaluation](evaluate.py) · [MIT License](LICENSE) · [Data notices](THIRD_PARTY_NOTICES.md)

## 🙏 Acknowledgements

We thank the researchers and maintainers who shared their code and data with the traffic forecasting community. Their work made the following comparisons possible.

**Target-only forecasting**

Historical average (HA) · [DCRNN](https://github.com/liyaguang/DCRNN) · [Graph WaveNet (GWNet)](https://github.com/nnzhan/Graph-WaveNet) · [DLinear](https://github.com/cure-lab/LTSF-Linear) · [PatchTST](https://github.com/yuqinie98/PatchTST)

**Cross-city transfer**

[STGP](https://github.com/hjf1997/STGP) · [MTPB](https://github.com/zhyliu00/MTPB) · [iTransformer](https://github.com/thuml/iTransformer) · [ST-GFSL](https://github.com/RobinLu1209/ST-GFSL) · [STEP](https://github.com/GestaltCogTeam/STEP) · [TransGTR](https://github.com/KL4805/TransGTR) · [FlashST](https://github.com/HKUDS/FlashST) · [TPB](https://github.com/zhyliu00/TPB) · [FEPCross](https://github.com/zhyliu00/FEPCross) · [GPD](https://github.com/tsinghua-fib-lab/GPD)

We also thank the authors of [USTC](https://ijcai.org/proceedings/2025/407), [TSJT](https://doi.org/10.1609/aaai.v39i1.32102) and [DGCTF](https://www.mdpi.com/2079-9292/15/6/1176), whose methods we reimplemented from their papers.

Special thanks to the teams behind [STGCN](https://github.com/VeritasYin/STGCN_IJCAI-18) and [Graph WaveNet](https://github.com/nnzhan/Graph-WaveNet) for the two backbones used in our TSJT experiments.
