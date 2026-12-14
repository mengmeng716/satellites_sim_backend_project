"""Light LSTM baseline for SCFE link-flow predictions.

替换原来的递归滑动平均基线；类名、构造参数、输入输出形状和单位与原
``MovingAverageBaseline`` 完全一致，``prediction_interface.py`` 无需任何改动。

模型
    1 层 LSTM(hidden=64) → 最后隐状态 → Linear(64, 30)，参数量 21,662
    （SCFE 为 2,396,958）。与新 SCFE 用同一批线上环境数据训练
    （D:/2Project/scfe_online_retrain，engine 原样特征帧，5 s 步长，北京时间 10–22 点），
    同一训练/验证/测试划分。
    权重：models-weights/LightLSTM_baseline_3600.pth

输入输出（与原基线一致）
    输入  history_data (B, 30, 11)，第 10 列为 流量 / MAX_LINK_SPEED_GBPS
    输出  (B, output_len, output_dim)，单位同输入第 10 列（流量 / MAX_LINK_SPEED_GBPS）

单位
    训练即用线上口径（流量 / MAX_LINK_SPEED_GBPS），推理时无需任何换算。

星座选择
    构造参数 constellation_id 可选（LinkPredictor 会传入自身星座号）；不传时读 config.CONSTELLATION_ID。

回退
    当前星座没有对应权重文件（如 432）或加载失败时，自动退回原递归滑动平均，
    并打印警告。
"""

import os

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_WEIGHTS = {"3600": os.path.join(_HERE, "models-weights", "LightLSTM_baseline_3600.pth")}


def _constellation_id():
    try:
        import src.config as config
        return str(getattr(config, "CONSTELLATION_ID", getattr(config, "SELECTED_CONSTELLATION_ID", "3600")))
    except Exception:
        return "3600"


class _LightLSTM(nn.Module):
    """与训练脚本 train_scfe_online.py 中的 OnlineLightLSTM 结构、参数名完全一致。"""

    def __init__(self, input_dim=11, hidden=64, num_layers=1, output_len=30):
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_dim))
        self.register_buffer("x_std", torch.ones(input_dim))
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden, output_len)

    def forward(self, x):
        x = (x - self.x_mean) / self.x_std
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])                     # (B, 30)，线上口径（流量 / MAX_LINK_SPEED_GBPS）


class MovingAverageBaseline(nn.Module):
    """沿用原类名以保持接口不变；内部为轻量 LSTM 基线。"""

    def __init__(self, input_len=30, input_dim=11, output_len=30, hidden_dim=512, output_dim=1,
                 constellation_id=None):
        super().__init__()
        if min(input_len, input_dim, output_len, output_dim) <= 0:
            raise ValueError("Input and output lengths and dimensions must be positive")
        self.output_dim = output_dim
        self.hparams = {
            "input_len": input_len,
            "input_dim": input_dim,
            "output_len": output_len,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
        }
        self.net = _LightLSTM(input_dim=input_dim)
        self.use_lstm = False
        # 优先使用调用方（LinkPredictor）传入的星座号，未传时退回 config
        cid = str(constellation_id) if constellation_id is not None else _constellation_id()
        path = _WEIGHTS.get(cid)
        if path and os.path.exists(path) and input_len == 30 and input_dim == 11 and output_len <= 30:
            try:
                self.net.load_state_dict(torch.load(path, map_location="cpu"))
                self.use_lstm = True
                print(f"[Baseline] 轻量 LSTM 基线加载成功: {path}")
            except Exception as exc:
                print(f"[Baseline] 警告: 轻量 LSTM 权重加载失败，退回滑动平均: {exc}")
        else:
            print(f"[Baseline] 警告: 星座 {cid} 无轻量 LSTM 权重，退回滑动平均")

    def _moving_average(self, history_data):
        flow_window = history_data[:, :, -1:]
        predictions = []
        for _ in range(self.hparams["output_len"]):
            next_flow = flow_window.mean(dim=1, keepdim=True)
            predictions.append(next_flow)
            flow_window = torch.cat((flow_window[:, 1:, :], next_flow), dim=1)
        return torch.cat(predictions, dim=1)                 # (B, output_len, 1)

    def forward(self, history_data, future_info=None):
        input_len = self.hparams["input_len"]
        input_dim = self.hparams["input_dim"]
        if history_data.ndim != 3 or history_data.shape[1:] != (input_len, input_dim):
            raise ValueError(
                f"Expected history_data shape (batch, {input_len}, {input_dim}), "
                f"got {tuple(history_data.shape)}"
            )
        if not self.use_lstm:
            forecast = self._moving_average(history_data)
        else:
            # 线上口径下 1.0 = MAX_LINK_SPEED_GBPS，与滑动平均的 np.clip(…, 0, max_cap) 对齐
            out = torch.clamp(self.net(history_data)[:, : self.hparams["output_len"]], 0.0, 1.0)
            forecast = out.unsqueeze(-1)                                            # (B, output_len, 1)
        return forecast.expand(-1, -1, self.output_dim).contiguous()
