"""Boundaries, formal budgets, masks, statistics and disposable CPU training."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from gift import data, engine
from gift.metrics import metrics, valid_target_mask
import prepare_data
import run_experiments

ROOT = Path(__file__).resolve().parents[1]


class PipelineContracts(unittest.TestCase):
    def test_four_formal_update_budgets_and_test_boundary(self):
        manifest = json.loads((ROOT / 'configs/datasets.json').read_text())
        for path in ROOT.joinpath('configs').glob('*.json'):
            if path.name == 'datasets.json': continue
            cfg = json.loads(path.read_text())
            h, horizon = cfg['model']['history_length'], cfg['horizon']
            self.assertEqual((h, horizon), (12, 6))
            source, target = manifest['cities'][cfg['source']], manifest['cities'][cfg['target']]
            src, dst = cfg['source_training'], cfg['adaptation']
            source_end = int(source['expected_shape'][0] * src['fraction'])
            self.assertEqual(cfg['support_days'], [0, 2])
            self.assertEqual(cfg['test_after_day'], 2)
            support_end = cfg['test_after_day'] * target['steps_per_day']
            source_starts = data.window_starts_inside(data.Range(0, source_end), h, horizon)
            support_starts = data.window_starts_inside(data.Range(0, support_end), h, horizon)
            self.assertEqual(src['epochs'] * (len(source_starts) // src['batch_size']), cfg['source_updates'])
            self.assertEqual(dst['epochs'] * (len(support_starts) // dst['batch_size']), cfg['target_updates'])
            if target['interval_minutes'] == 5:
                self.assertEqual(len(support_starts), 559)
                self.assertEqual(cfg['source_updates'], {'LA_BAY': 149800, 'BAY_LA': 227900}[cfg['direction']])
                self.assertEqual(cfg['target_updates'], 1700)
            test = data.forecast_starts_after(support_end, target['expected_shape'][0], h, horizon)
            self.assertEqual(int(test[0]) + h, support_end)
            self.assertEqual(int(test[-1]) + h + horizon, target['expected_shape'][0])
            self.assertLessEqual(int(support_starts[-1]) + h + horizon, support_end)

    def test_queue_rejects_mismatched_horizon_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'LA_BAY' / 'seed0'
            out.mkdir(parents=True)
            (out / 'adapted.pt').touch()
            (out / 'adapted_result.json').write_text(json.dumps({'data_identity': {'horizon': 3}}))
            args = ['run_experiments.py', '--directions', 'LA_BAY', '--seeds', '0',
                    '--output-root', directory, '--execute']
            with patch('sys.argv', args), patch('run_experiments.subprocess.run') as run:
                with self.assertRaisesRegex(SystemExit, 'Forecast horizon mismatch'):
                    run_experiments.main()
                run.assert_not_called()

    def test_windows_mask_and_float32_roundtrip(self):
        rng = np.random.default_rng(21)
        speed = rng.normal(35, 10, (128, 5)).astype(np.float32)
        speed[7, 2] = 0
        city = data.CityData('synthetic', speed, 16, 10, {})
        mean, std = data.fit_speed_stats(city, data.Range(0, 32))
        ds = data.TrafficWindows(city, np.arange(0, 32 - 12 - 6 + 1), 12, 6, (mean, std))
        x, y, mask = ds[0]
        self.assertEqual(x.shape, (12, 5, 3))
        self.assertEqual(y.shape, (5, 6))
        self.assertFalse(mask[2, 7])
        restored = (y.numpy().T * std + mean).astype(np.float32)
        expected = (((speed[12:18] - mean) / std) * std + mean).astype(np.float32)
        np.testing.assert_array_equal(restored, expected)
        self.assertEqual(mean, float(speed[:32].mean()))
        self.assertEqual(std, float(speed[:32].std()))
        self.assertEqual(x[..., 0].stride(), (15, 3))

    def test_masked_metrics_and_empty_mask(self):
        raw = np.array([0., -0., np.nan, np.inf, -np.inf, 1e-6, -2.], dtype=np.float32)
        np.testing.assert_array_equal(valid_target_mask(raw), [False, False, False, False, False, True, True])
        truth = np.array([[[2., 4., 0.], [4., 0., 10.]]], dtype=np.float32)
        pred = np.array([[[3., 2., 100.], [2., 100., 13.]]], dtype=np.float32)
        result = metrics(pred, truth)
        self.assertAlmostEqual(result['mae'], 2.)
        self.assertAlmostEqual(result['mape'], 45.)
        self.assertAlmostEqual(result['rmse'], np.sqrt(4.5))
        self.assertEqual(result['horizon_valid_count'], [2, 1, 1])
        empty = metrics(pred, np.zeros_like(truth))
        self.assertIsNone(empty['mae'])
        self.assertEqual(empty['horizon_mae'], [None, None, None])

    def test_evaluation_scores_raw_targets_before_normalization(self):
        cfg = json.loads((ROOT / 'configs/cd_sz.json').read_text())
        # The first two days give mean 31 and std 7. A float32 round trip
        # turns zero into a nonzero speed with these statistics.
        speed = np.tile(np.array([24., 38.], dtype=np.float32), (54, 1))
        speed[32, 0] = 0
        speed[40, 1] = 1e-6
        speed[-1, 1] = 0
        city = data.CityData('synthetic', speed, 16, 10, {})
        mean, std = data.fit_speed_stats(city, data.Range(0, 32))
        restored = (speed[32:33] - mean) / std * std + mean
        self.assertNotEqual(restored[0, 0], 0)

        state = dict(config=cfg, seed=0, model=engine.make_model(cfg, 0, 'cpu').state_dict(),
                     dataset_stats=[mean, std], stage='adapt', formal_budget_complete=False)
        with tempfile.TemporaryDirectory() as directory, patch('gift.data.load_city', return_value=city):
            root = Path(directory)
            torch.save(state, root / 'model.pt')
            result = engine.evaluate(cfg, 0, root / 'model.pt', root, 'cpu',
                                     save_predictions=root / 'predictions.npy')
            predictions = np.load(root / 'predictions.npy')

        # Seventeen windows exercise a partial final batch and both boundaries.
        raw = np.stack([speed[t:t + 6].T for t in range(32, 49)])
        valid = np.isfinite(raw) & (raw != 0)
        self.assertEqual(result['horizon_valid_count'], [33, 34, 34, 34, 34, 33])
        truth = raw[valid].astype(np.float64)
        error = np.abs(predictions[valid] - truth)
        self.assertAlmostEqual(result['mae'], error.mean())
        self.assertAlmostEqual(result['mape'], (100 * error / np.maximum(np.abs(truth), 1e-5)).mean())
        self.assertAlmostEqual(result['rmse'], np.sqrt(np.mean(error ** 2)))

    def test_converter_and_loader_accept_float32_and_float64(self):
        speed = np.random.default_rng(3).normal(40, 8, (48, 5))
        speed[7, 2] = 0
        manifest = {'cities': {'synthetic': {
            'series_file': 'dataset.npy', 'expected_shape': [48, 5, 2],
            'speed_channel': 0, 'steps_per_day': 144, 'interval_minutes': 10,
        }}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for input_dtype in (np.float32, np.float64):
                source = root / 'speed.npy'
                destination = root / 'dataset.npy'
                np.save(source, speed.astype(input_dtype))
                destination.unlink(missing_ok=True)
                args = ['prepare_data.py', '--input', str(source), '--output', str(destination),
                        '--interval-minutes', '10']
                with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
                    prepare_data.main()
                converted = np.load(destination, allow_pickle=False)
                self.assertEqual(converted.dtype, np.float32)
                for file_dtype in (np.float32, np.float64):
                    with self.subTest(input_dtype=input_dtype, file_dtype=file_dtype):
                        np.save(destination, converted.astype(file_dtype))
                        city = data.load_city(root, manifest, 'synthetic')
                        self.assertEqual(city.speed.dtype, np.float32)
                        np.testing.assert_array_equal(city.speed, speed.astype(np.float32))

    def test_train_adapt_evaluate_small_disposable_dataset(self):
        cfg = json.loads((ROOT / 'configs/cd_sz.json').read_text())
        cfg['source_training']['epochs'] = 1
        cfg['adaptation']['epochs'] = 1
        rng = np.random.default_rng(9)
        speed = rng.normal(40, 8, (192, 5)).astype(np.float32)
        speed[8, 1] = 0
        city = data.CityData('synthetic', speed, 32, 10, {})
        src_stats = data.fit_speed_stats(city, data.Range(0, 128))
        dst_stats = data.fit_speed_stats(city, data.Range(0, 64))
        source = data.TrafficWindows(city, data.window_starts_inside(data.Range(0, 128), 12, 6), 12, 6, src_stats)
        support = data.TrafficWindows(city, data.window_starts_inside(data.Range(0, 64), 12, 6), 12, 6, dst_stats)
        test = data.TrafficWindows(city, data.forecast_starts_after(64, 192, 12, 6), 12, 6, dst_stats)
        cfg['source_updates'] = len(source) // cfg['source_training']['batch_size']
        cfg['target_updates'] = len(support) // cfg['adaptation']['batch_size']
        def synthetic(config, root, stage, source_stats=None):
            return (source if stage == 'pretrain' else support), test, {'synthetic': True}
        with tempfile.TemporaryDirectory() as directory, patch('gift.engine.datasets', side_effect=synthetic), contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source_result = engine.train(cfg, 0, 'pretrain', root, root / 'run', 'cpu')
            self.assertEqual(source_result['completed_updates'], len(source) // 16)
            adapted = engine.train(cfg, 0, 'adapt', root, root / 'run', 'cpu', root / 'run/source.pt')
            self.assertEqual(adapted['completed_updates'], len(support) // 16)
            self.assertEqual(adapted['metrics']['reported_minutes'], [10, 30, 60])
            source_state = torch.load(root / 'run/source.pt', weights_only=False)
            target_state = torch.load(root / 'run/adapted.pt', weights_only=False)
            m = engine.make_model(cfg, 0, 'cpu')
            m.freeze_communication()
            for name, parameter in m.named_parameters():
                if not parameter.requires_grad:
                    self.assertTrue(torch.equal(source_state['model'][name], target_state['model'][name]), name)
            evaluated = engine.evaluate(cfg, 0, root / 'run/adapted.pt', root, 'cpu')
            self.assertEqual(evaluated, adapted['metrics'])
            with self.assertRaises(FileExistsError):
                engine.train(cfg, 0, 'pretrain', root, root / 'run', 'cpu')


if __name__ == '__main__': unittest.main()
