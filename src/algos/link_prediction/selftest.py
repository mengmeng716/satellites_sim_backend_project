"""链路预测接口自测：SCFE 输出 → 表2-2 记录。"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
# 本目录下有一个同名的 src/ 子包（SCFE 模型），会遮蔽工程根的 src 命名空间包，
# 因此先把脚本目录从 sys.path 移除，再插入工程根。
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
while _SCRIPT_DIR in sys.path:
    sys.path.remove(_SCRIPT_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.algos.link_prediction.interface import (  # noqa: E402
    OUTPUT_FIELDS,
    adapt_scfe_output,
    analyze_link_quality,
    predict_link_state,
)

fails = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def fake_scfe_output():
    t0 = datetime(2026, 11, 16, 12, 0, 0, tzinfo=timezone.utc).isoformat()
    t1 = datetime(2026, 11, 16, 12, 0, 5, tzinfo=timezone.utc).isoformat()
    snapshot = {
        "0": [["1", {"Capacity": 82.0, "Survival": 1.0, "HeatValue": 0.18,
                      "LinkAvailability": 0.95}]],
        "1": [["2", {"Capacity": 55.0, "Survival": 0.9, "HeatValue": 0.45,
                      "LinkAvailability": 0.72}]],
    }
    return {
        "Timestamp": [t0, t1],
        "ConstellationId": "3600",
        "PredictionHorizon": 2,
        "LinksPredTopology": [
            {"Timestamp": t0, "Topology": snapshot},
            {"Timestamp": t1, "Topology": snapshot},
        ],
    }


def fake_link_states():
    """两条仿真链路：0->1 同轨 719 km，1->2 异轨 900 km（3600 星座编号）。"""
    from src.simulation.data_model import LinksQualitiesValue
    from src.simulation.topology_link_state import _laser_profile_by_type, laser_type_for_link

    def link(src, dst, distance, flow):
        laser_type = laser_type_for_link(src, dst)
        return LinksQualitiesValue(link_distance=distance, current_flow=flow, delay=distance / 299.792458,
                                   laser_type=laser_type, laser_config=_laser_profile_by_type(laser_type))

    return {("0", "1"): link("0", "1", 719.0, 12.0), ("1", "2"): link("1", "62", 900.0, 30.0)}


def check_prediction_integration():
    from unittest.mock import patch

    import numpy as np
    import torch

    from src.algos.link_prediction.baseline import MovingAverageBaseline
    from src.algos.link_prediction.prediction_interface import LinkPredictor
    from src.simulation.engine import SimulationEngine

    class ConstantModel(torch.nn.Module):
        def forward(self, history_data):
            return history_data.new_full((history_data.shape[0], 30, 1), 0.1)

    predictor = LinkPredictor.__new__(LinkPredictor)
    predictor.constellation_id = "3600"
    # 固定测试模型的输出约定，避免受实际模型权重配置影响。
    predictor.SCFE_POSTPROCESS = {"3600": False, "432": True}
    predictor.SCFE_DELTA_OUTPUT = {"3600": False, "432": True}
    predictor.device = torch.device("cpu")
    predictor.inference_batch_size = 1
    predictor.model = ConstantModel()
    predictor.baseline = MovingAverageBaseline(output_len=6, constellation_id="432")
    predictor.baseline_model_name = "MovingAverage"
    window = np.zeros((1, 30, 11), dtype=np.float32)
    window[:, :, 8] = 10.0
    window[:, :, 10] = 0.2
    timestamp = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)
    prediction = predictor.predict(timestamp, window, [("0", "1")], step_seconds=5)

    check("预测首步对应当前宏周期", prediction["Timestamp"][0] == timestamp.isoformat())
    check("流量等待评估", prediction["FlowEvaluation"]["status"] == "pending")
    check("抖动未评估", prediction["JitterEvaluation"]["status"] == "not_evaluated"
          and prediction["JitterEvaluation"]["tolerance_evaluation"]["status"] == "not_evaluated")
    check("3600 不应用 SCFE 后处理",
          np.allclose(prediction["_debug_info"]["flow_forecasts_gbps"]["scfe"], 10.0))

    engine = SimulationEngine.__new__(SimulationEngine)
    engine.current_time = 150
    engine.constellation_id = "3600"
    engine.link_predictor = predictor
    engine._active_prediction_accuracy = None
    engine._pending_prediction_accuracy = None
    engine._start_prediction_accuracy_if_applicable(prediction, {"TopologyUpdate": 0})
    for ts in prediction["Timestamp"]:
        engine._evaluate_prediction_availability_frame(
            datetime.fromisoformat(ts), {("0", "1"): 0.9}, {("0", "1"): 20.0}
        )
    summary = engine._pending_prediction_accuracy
    check("engine 评估全部六帧并使用接口基线",
          summary is not None and summary["EvaluatedFrames"] == 6
          and summary["BaselineModel"] == "MovingAverage" and summary["BaselineTotal"] == 6)

    class FlowModel(torch.nn.Module):
        def forward(self, history_data):
            output = history_data[:, -1, 10].reshape(-1, 1, 1).expand(-1, 30, 1).clone()
            output[:, 1, :] *= 0.5
            return output

    predictor.model = FlowModel()
    predictor.inference_batch_size = 128
    network_window = np.zeros((60, 30, 11), dtype=np.float32)
    network_window[:, :, 8] = 10.0
    network_window[:50, :, 10] = 1.0
    network_links = [("0", str(i + 1)) for i in range(5)]
    network_links += [(str(i), str(i + 1)) for i in range(5, 60)]
    network_prediction = predictor.predict(timestamp, network_window, network_links, step_seconds=5)
    network_steps = network_prediction["LinksPredTopology"]
    check("全网余量按完整预测输入而非截断拓扑计算",
          sum(len(links) for links in network_steps[0]["Topology"].values()) == 60
          and abs(network_steps[0]["NetworkAverageHeadroomScore"] - 100 / 6) < 1e-5
          and abs(network_steps[1]["NetworkAverageHeadroomScore"] - 175 / 3) < 1e-5)
    check("全网雷达基于全部预测链路逐步计算",
          abs(network_steps[0]["NetworkHealth"]["Availability"] - 35 / 60) < 1e-6
          and abs(network_steps[0]["NetworkHealth"]["CongestionResilience"] - 1 / 6) < 1e-6
          and abs(network_steps[1]["NetworkHealth"]["Availability"] - 47.5 / 60) < 1e-6
          and network_steps[1]["NetworkHealth"]["CongestionResilience"] == 1.0)
    check("饱和链路不参与有效抖动平均",
          network_steps[0]["NetworkHealth"]["JitterValidLinkCount"] == 10
          and network_steps[0]["NetworkHealth"]["JitterTotalLinkCount"] == 60
          and network_steps[0]["NetworkHealth"]["MeanDelayJitterMs"] == 0.0
          and network_steps[0]["NetworkHealth"]["MaxDelayJitterMs"] == 0.0)

    reference_rates = np.array([50.0] * 50 + [100.0] * 10)
    jitter = np.tile(np.array([0.01] * 50 + [0.02] * 10)[:, None], (1, 6))
    jitter[0, 0] = np.nan
    jitter[1, 0] = 0.0
    jitter[:, 2] = np.nan
    with patch.object(predictor, "_jitter_rates_gbps", return_value=reference_rates), \
            patch.object(predictor, "_jitter_series_ms", return_value=jitter):
        averaged_prediction = predictor.predict(timestamp, network_window, network_links, step_seconds=5)
    averaged_steps = averaged_prediction["LinksPredTopology"]
    check("速率及有效抖动涵盖截断前的预测链路",
          abs(averaged_steps[1]["NetworkHealth"]["MeanAchievableRateGbps"] - 3500 / 60) < 1e-6
          and averaged_steps[1]["NetworkHealth"]["NominalRateGbps"] == 100.0
          and abs(averaged_steps[1]["NetworkHealth"]["MeanDelayJitterMs"] - 0.7 / 60) < 1e-9
          and averaged_steps[1]["NetworkHealth"]["MaxDelayJitterMs"] == 0.02
          and averaged_steps[1]["NetworkHealth"]["JitterValidLinkCount"] == 60
          and averaged_steps[0]["NetworkHealth"]["JitterValidLinkCount"] == 59
          and abs(averaged_steps[0]["NetworkHealth"]["MeanDelayJitterMs"] - 0.68 / 59) < 1e-9
          and averaged_steps[2]["NetworkHealth"]["JitterValidLinkCount"] == 0
          and averaged_steps[2]["NetworkHealth"]["MeanDelayJitterMs"] is None
          and averaged_steps[2]["NetworkHealth"]["MaxDelayJitterMs"] is None)
    messages = []
    engine.backend_callback = lambda kind, payload: messages.append((kind, payload))
    engine.notify_backend("link_prediction_result", network_prediction)
    sent_steps = [step for _, payload in messages for step in payload["LinksPredTopology"]]
    check("全网余量随预测分片传输且热点链路仍限 50 条",
          len(messages) == 2 and len(sent_steps) == 6
          and len(sent_steps[0]["HotLinks"]) == 50
          and abs(sent_steps[0]["NetworkAverageHeadroomScore"] - 100 / 6) < 1e-5
          and abs(sent_steps[1]["NetworkAverageHeadroomScore"] - 175 / 3) < 1e-5
          and sent_steps[0]["NetworkHealth"] == network_steps[0]["NetworkHealth"]
          and sent_steps[1]["NetworkHealth"] == network_steps[1]["NetworkHealth"])
    messages.clear()
    engine.notify_backend("link_prediction_result", averaged_prediction)
    averaged_sent = [step for _, payload in messages for step in payload["LinksPredTopology"]]
    check("速率及抖动摘要经分片完整传输",
          averaged_sent[0]["NetworkHealth"] == averaged_steps[0]["NetworkHealth"]
          and averaged_sent[1]["NetworkHealth"] == averaged_steps[1]["NetworkHealth"])
    sent_metrics = {(item["src"], item["dst"]): item["metrics"] for item in averaged_sent[0]["HotLinks"]}
    check("单链路抖动区分有效零值和无效占位并经分片传输",
          sent_metrics[("0", "1")]["DelayJitter"] == 0.0
          and sent_metrics[("0", "1")]["DelayJitterValid"] is False
          and sent_metrics[("0", "2")]["DelayJitter"] == 0.0
          and sent_metrics[("0", "2")]["DelayJitterValid"] is True
          and sent_metrics[("0", "2")]["AchievableRateValid"] is False)
    messages.clear()
    engine.notify_backend("link_prediction_result", {
        "LinksPredTopology": [
            {"Timestamp": "first", "Topology": {"0": [["1", {}]]}},
            {"Timestamp": "empty", "Topology": {}},
        ],
    })
    missing_steps = messages[0][1]["LinksPredTopology"]
    missing_metrics = missing_steps[0]["HotLinks"][0]["metrics"]
    check("缺失预测字段不填造默认值且保留空预测步",
          missing_metrics["Capacity"] is None and missing_metrics["HeatValue"] is None
          and missing_metrics["PredFlow"] is None and missing_metrics["LinkAvailability"] is None
          and missing_metrics["Survival"] is None and missing_metrics["DelayJitterValid"] is False
          and missing_steps[1]["Timestamp"] == "empty" and missing_steps[1]["HotLinks"] == [])

    class InvalidFlowModel(FlowModel):
        def forward(self, history_data):
            output = super().forward(history_data)
            output[0, 0, 0] = float("nan")
            return output

    predictor.model = InvalidFlowModel()
    invalid_prediction = predictor.predict(timestamp, network_window, network_links, step_seconds=5)
    invalid_steps = invalid_prediction["LinksPredTopology"]
    messages.clear()
    engine.notify_backend("link_prediction_result", {
        "LinksPredTopology": [{"Topology": {"0": [invalid_steps[0]["Topology"]["0"][0]]}}],
    })
    invalid_sent = [step for _, payload in messages for step in payload["LinksPredTopology"]]
    invalid_link = next(item for item in invalid_sent[0]["HotLinks"] if item["src"] == "0" and item["dst"] == "1")
    check("非有限预测的占位值明确标记为无效",
          invalid_link["metrics"]["PredictionValid"] is False)
    check("模型出现非有限值时仅该预测步的全网评分不可用",
          invalid_steps[0]["NetworkAverageHeadroomScore"] is None
          and invalid_steps[0]["NetworkHealth"]["Availability"] is None
          and invalid_steps[0]["NetworkHealth"]["CongestionResilience"] is None
          and invalid_steps[1]["NetworkHealth"] == network_steps[1]["NetworkHealth"]
          and abs(invalid_steps[1]["NetworkAverageHeadroomScore"] - 175 / 3) < 1e-5)
    with patch.object(predictor, "_jitter_series_ms", return_value=np.full((60, 6), 0.01)):
        invalid_window_prediction = predictor.predict(timestamp, network_window, network_links, step_seconds=5)
    invalid_window_steps = invalid_window_prediction["LinksPredTopology"]
    check("仅排除预测窗口含非有限值的链路",
          [step["NetworkHealth"]["JitterValidLinkCount"] for step in invalid_window_steps]
          == [59, 59, 59, 60, 60, 60])
    predictor.model = ConstantModel()
    predictor.inference_batch_size = 1

    predictor.constellation_id = "432"
    prediction_432 = predictor.predict(timestamp, window, [("0", "1")], step_seconds=5)
    check("432 增量输出与后处理",
          np.allclose(prediction_432["_debug_info"]["flow_forecasts_gbps"]["scfe"], 22.0))

    window[:, :, 10] = 0.0
    no_load = predictor.predict(timestamp, window, [("0", "1")], step_seconds=5)
    check("无带载链路时抖动仍标记为未评估",
          no_load["JitterEvaluation"]["status"] == "not_evaluated"
          and no_load["JitterEvaluation"]["tolerance_evaluation"]["status"] == "not_evaluated")

    old_features = np.zeros((2, 11), dtype=np.float32)
    old_features[0, :4] = [1, 2, 3, 4]
    old_features[1, 5:9] = [5, 6, 7, 8]
    old_features[:, 4] = 0.5
    old_frame = {"features": old_features, "link_index": [("0", "1"), ("1", "2")]}
    aligned = engine._align_frame_to_links(old_frame, [("0", "2")], {("0", "2"): 0}, window[:, -1])
    check("新链路历史对齐使用旧帧几何、零流量",
          np.array_equal(aligned[0, :4], [1, 2, 3, 4])
          and np.array_equal(aligned[0, 5:9], [5, 6, 7, 8])
          and aligned[0, 4] == aligned[0, 9] == 0.5 and aligned[0, 10] == 0.0)


def main() -> int:
    states = fake_link_states()
    records = adapt_scfe_output(fake_scfe_output(), states, max_capacity_gbps=100.0)

    print("== 1. 记录数量与字段 ==")
    check("2 步 × 2 链路 = 4 条", len(records) == 4, f"{len(records)}")
    check("12 字段齐全", set(records[0]) == set(OUTPUT_FIELDS),
          str(set(records[0]) ^ set(OUTPUT_FIELDS)))

    print("\n== 2. 单位口径 ==")
    first = records[0]
    check("Capacity 为 Gbps（模型值直传）", first["Capacity"] == 82.0, str(first["Capacity"]))
    check("PredFlow = 额定 − 剩余", first["PredFlow"] == 18.0, str(first["PredFlow"]))
    check("LoadFluctuation = 本帧 − 仿真当前", first["LoadFluctuation"] == 6.0,
          str(first["LoadFluctuation"]))
    check("Delay 单位为秒，≥ 传播时延", first["Delay"] >= 719.0 / 299792.458, str(first["Delay"]))
    check("SignalIntensity = Tx − PathLoss，落在 [-80,-9] dBm", -80 <= first["SignalIntensity"] <= -9,
          str(first["SignalIntensity"]))
    check("AchievableRate ∈(0,100]", 0 < first["AchievableRate"] <= 100,
          str(first["AchievableRate"]))
    check("Timestamp 已转毫秒", first["Timestamp"] > 1_700_000_000_000, str(first["Timestamp"]))
    second_step = records[2]
    check("第 2 步负载波动相对第 1 步", second_step["LoadFluctuation"] == 0.0,
          str(second_step["LoadFluctuation"]))

    print("\n== 3. 不同距离得到不同物理量 ==")
    near = next(r for r in records if r["DstSatID"] == "1")
    far = next(r for r in records if r["DstSatID"] == "2")
    check("远链路传播时延更大", far["Delay"] > near["Delay"], f"{far['Delay']} > {near['Delay']}")

    print("\n== 4. 仿真拓扑缺链路时报错清晰 ==")
    try:
        adapt_scfe_output(fake_scfe_output(), {("0", "1"): states[("0", "1")]})
    except KeyError as exc:
        check("缺链路抛 KeyError 且含链路名", "1" in str(exc) and "2" in str(exc), str(exc))
    else:
        check("缺链路抛 KeyError", False, "未抛异常")

    print("\n== 5. 质量分析 ==")
    quality = analyze_link_quality(records)
    check("质量条目数与记录一致", len(quality) == len(records))
    check("质量字段齐全",
          set(quality[0]) == {"EntityId", "QualityScore", "AchievableRateScore", "DelayScore"})
    check("质量分 ∈[0,1]", all(0 <= q["QualityScore"] <= 1 for q in quality))

    print("\n== 6. 单链路解析路径仍可用 ==")
    single = predict_link_state("0", "9", 800.0, capacity_gbps=100.0, flow_gbps=40.0)
    check("单条记录 12 字段", set(single) == set(OUTPUT_FIELDS))
    check("单条确定性", single == predict_link_state("0", "9", 800.0, capacity_gbps=100.0,
                                                     flow_gbps=40.0))

    print("\n== 7. 预测与引擎评估 ==")
    check_prediction_integration()

    print("\n== 汇总 ==")
    if fails:
        print(f"失败 {len(fails)} 项: {fails}")
        return 1
    print("链路预测接口自测全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
