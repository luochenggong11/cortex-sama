"""
Phigros 模型批量性能评测 Benchmark
====================================
参考实现：infer_testing.py
用途：多模型、多谱面批量自动化评测，严格使用 Phigros 原生判定规则评估模型打歌推理表现
⚠️ 本脚本属于模型推理性能评测工具，**不是训练流程的单元测试代码**

适配资源：
- 谱面数据集：Sora3301/Phira-map-set-for-BeatFlow
- 模型权重：Sora3301/cortex-sama

【已修复的5处核心逻辑缺陷】
1. 权重递归扫描：支持子目录下 .pt 权重，避免权重加载失败退化为随机初始化
2. 输入分辨率修正：固定为训练约定 (320, 186)，保证 FPN/Heatmap 特征比例正确
3. 坐标系统一：真值与预测统一使用 [-1, 1] 原生值域，两侧同步翻转，匹配距离计算有效
4. 时间轴对齐：lead_frames=2 时间补偿，预测帧后移对齐音频时间轴
5. 推理优化：分块批量前向消除32倍冗余计算，批量张量转移减少 GPU-CPU 同步
"""

import json
import math
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import torch
import cv2
import numpy as np

import config as C
from config import Action_type
from model import Model


# ---------------------------------------------------------------------------
# 配置区
# ---------------------------------------------------------------------------
PHIGROS_WINDOW: Dict[str, Dict[str, int]] = {
    "tap":   {"perfect": 40,  "good": 100, "bad": 160},
    "flick": {"perfect": 60,  "good": 120, "bad": 180},
}

SCORE_WEIGHT: Dict[str, Dict[str, int]] = {
    "tap":   {"perfect": 100, "good": 65, "bad": 0, "miss": 0},
    "flick": {"perfect": 100, "good": 65, "bad": 0, "miss": 0},
}

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_DIR: Path = Path("./checkpoints")
MAP_ROOT: Path  = Path("./map-set-train")
OUTPUT_CSV: Path = Path("./benchmark_result.csv")

COORD_THRESHOLD: float = 0.3
MAX_TIME_DIFF_MS: int = 500

# 坐标系统一：真值、预测均为 [-1, 1]，同步翻转
FLIP_Y: bool = False
LEAD_FRAMES: int = 2

AUTO_TIME_ALIGN: bool = False
TIME_SEARCH_RANGE: Tuple[int, int] = (-300, 300)
TIME_SEARCH_STEP: int = 10

DEBUG_MODE: bool = False
LOG_EVERY_N_MAPS: int = 50
LOG_EVERY_N_FRAMES: int = 1000

INPUT_WIDTH: int = 320
INPUT_HEIGHT: int = 186

SEQ_LEN: int = C.seq_len
WARMUP_FRAMES: int = C.warmup_len

NOTE_KIND_MAP: Dict[int, str] = {
    Action_type.TYPE_DOWN:  "tap",
    Action_type.TYPE_FLICK: "flick",
}


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class NoteRecord:
    note_id: int
    kind: str
    target_time_ms: float
    x: float
    y: float
    matched: bool = False
    hit_time_ms: Optional[float] = None
    judge: Optional[str] = None


# ---------------------------------------------------------------------------
# 判定引擎
# ---------------------------------------------------------------------------
def calc_judge(dt_ms: float, kind: str) -> Tuple[str, float]:
    window = PHIGROS_WINDOW[kind]
    abs_dt = abs(dt_ms)

    if abs_dt <= window["perfect"]:
        grade = "perfect"
    elif abs_dt <= window["good"]:
        grade = "good"
    elif abs_dt <= window["bad"]:
        grade = "bad"
    else:
        grade = "miss"

    return grade, SCORE_WEIGHT[kind][grade]


def find_best_time_offset(
    pred_events: List[Tuple[float, int, float, float, int]],
    target_notes: List[NoteRecord],
    coord_threshold: float,
) -> float:
    best_offset = 0.0
    best_score = 0.0
    start, end = TIME_SEARCH_RANGE

    for offset_ms in range(start, end + 1, TIME_SEARCH_STEP):
        shifted = [(t + offset_ms, typ, x, y, s) for t, typ, x, y, s in pred_events]
        _, stat = match_prediction_to_notes(shifted, target_notes, coord_threshold)
        total_score = stat["overall"]["avg_score"] * stat["overall"]["total"]
        if total_score > best_score:
            best_score = total_score
            best_offset = offset_ms

    return best_offset


# ---------------------------------------------------------------------------
# 事件匹配
# ---------------------------------------------------------------------------
def match_prediction_to_notes(
    pred_events: List[Tuple[float, int, float, float, int]],
    target_notes: List[NoteRecord],
    coord_threshold: float,
) -> Tuple[List[NoteRecord], Dict[str, Any]]:
    notes = [NoteRecord(**n.__dict__) for n in target_notes]
    unused_preds = pred_events.copy()

    for note in notes:
        if note.matched:
            continue

        best_idx = None
        best_dt = float("inf")
        kind = note.kind

        for idx, pred in enumerate(unused_preds):
            p_time, p_type, px, py, _ = pred
            p_kind = NOTE_KIND_MAP.get(p_type)
            if p_kind != kind:
                continue

            dt = p_time - note.target_time_ms
            if abs(dt) > MAX_TIME_DIFF_MS:
                continue

            dist = math.hypot(px - note.x, py - note.y)
            if dist < coord_threshold and abs(dt) < abs(best_dt):
                best_dt = dt
                best_idx = idx

        if best_idx is not None:
            p_time, _, _, _, _ = unused_preds.pop(best_idx)
            note.matched = True
            note.hit_time_ms = p_time
            note.judge, _ = calc_judge(best_dt, kind)
        else:
            note.judge = "miss"

    stat: Dict[str, Any] = {
        cat: {"total": 0, "perfect": 0, "good": 0, "bad": 0, "miss": 0, "sum_score": 0}
        for cat in ("tap", "flick")
    }

    for n in notes:
        cat = n.kind
        stat[cat]["total"] += 1
        stat[cat][n.judge] += 1
        stat[cat]["sum_score"] += SCORE_WEIGHT[cat][n.judge]

    tap_total = stat["tap"]["total"]
    flick_total = stat["flick"]["total"]
    all_total = tap_total + flick_total
    all_score = stat["tap"]["sum_score"] + stat["flick"]["sum_score"]

    stat["overall"] = {
        "total": all_total,
        "avg_score": all_score / all_total if all_total > 0 else 0.0,
    }
    return notes, stat


# ---------------------------------------------------------------------------
# 真值解析
# ---------------------------------------------------------------------------
def parse_target_notes(jsonl_path: Path, csv_path: Path) -> List[NoteRecord]:
    frame2audio: Dict[int, float] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(row["frame"])
            audio_sec = float(row["audio_position"])
            frame2audio[frame_idx] = audio_sec * 1000.0

    raw_records: Dict[int, dict] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_records[int(obj["frame"])] = obj

    notes: List[NoteRecord] = []
    note_id = 0
    for frame_idx, frame_data in raw_records.items():
        if frame_idx not in frame2audio:
            continue
        time_ms = frame2audio[frame_idx]

        for event in frame_data.get("events", []):
            if event.get("bad"):
                continue
            phase = event.get("phase", "")
            if phase == "down":
                kind = "tap"
            elif phase == "flick":
                kind = "flick"
            else:
                continue

            x = float(event["x"])
            y = float(event["y"])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if abs(x) > 1.0 or abs(y) > 1.0:
                continue
            if FLIP_Y:
                y = -y

            notes.append(NoteRecord(
                note_id=note_id,
                kind=kind,
                target_time_ms=time_ms,
                x=x,
                y=y,
            ))
            note_id += 1

    return notes


# ---------------------------------------------------------------------------
# 推理：分块批量前向 + 跨块状态续传 + 上升沿检测
# ---------------------------------------------------------------------------
def run_model_on_map(
    model: Model,
    video_path: Path,
    csv_path: Path,
    device: str,
) -> Tuple[List[Tuple[float, int, float, float, int]], Dict[str, float]]:

    frame2audio: Dict[int, float] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(row["frame"])
            audio_sec = float(row["audio_position"])
            frame2audio[frame_idx] = audio_sec * 1000.0

    # 单帧平均时长，lead 帧缺失时兜底
    frame_period_ms = 0.0
    keys = sorted(frame2audio)
    if len(keys) >= 2 and keys[-1] > keys[0]:
        frame_period_ms = (frame2audio[keys[-1]] - frame2audio[keys[0]]) / float(keys[-1] - keys[0])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[错误] 无法打开视频：{video_path.name}")
        return [], {
            "infer_time_s": 0, "total_frames": 0, "fps": 0, "peak_mem_mb": 0,
        }

    pred_events: List[Tuple[float, int, float, float, int]] = []
    global_frame_idx = 0
    total_frames = 0
    hidden_state = None
    initialized = False
    n_slot = 0
    prev_slot_action: List[int] = []

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.eval()
    t_start = time.time()

    try:
        with torch.no_grad():
            while True:
                # 凑满 SEQ_LEN 帧再推理，消除逐帧重复计算
                frame_batch = []
                for _ in range(SEQ_LEN):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    total_frames += 1
                    # 预处理：尺寸严格对齐训练约定
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
                    frame = frame.astype(np.float32) / 255.0
                    frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).to(device)
                    frame_batch.append(frame_tensor)

                if not frame_batch:
                    break

                batch_len = len(frame_batch)
                seq = torch.stack(frame_batch, dim=0).unsqueeze(0)

                # 单次前向输出整批结果，跨块传递 hidden_state
                outputs = model(seq, h=hidden_state)
                logits, coords, hidden_state = outputs[:3]

                if not initialized:
                    n_slot = logits.shape[2]
                    prev_slot_action = [Action_type.TYPE_IDLE] * n_slot
                    initialized = True

                # 整块批量转移到 CPU，消除逐帧 .item() 同步阻塞
                batch_actions = logits[0].argmax(dim=-1).cpu().tolist()
                batch_coords = coords[0].cpu().tolist()

                # 逐帧处理该批次预测结果
                for i in range(batch_len):
                    current_frame = global_frame_idx + i

                    # 帧级进度打印
                    if total_frames % LOG_EVERY_N_FRAMES == 0 and i == 0:
                        print(f"  [帧进度] 已处理 {total_frames} 帧")

                    # 预热阶段：只更新状态，不输出事件
                    if current_frame < WARMUP_FRAMES:
                        for s in range(n_slot):
                            prev_slot_action[s] = int(batch_actions[i][s])
                        continue

                    # 每个槽位独立上升沿检测
                    for s in range(n_slot):
                        act_type = int(batch_actions[i][s])
                        x = float(batch_coords[i][s][0])
                        y = float(batch_coords[i][s][1])
                        if FLIP_Y:
                            y = -y

                        if prev_slot_action[s] == Action_type.TYPE_IDLE:
                            if act_type in (Action_type.TYPE_DOWN, Action_type.TYPE_FLICK):
                                # lead_frames 时间对齐
                                aligned_frame = current_frame + LEAD_FRAMES
                                t_ms = frame2audio.get(aligned_frame)
                                if t_ms is None:
                                    base_ms = frame2audio.get(current_frame)
                                    if base_ms is not None and frame_period_ms > 0:
                                        t_ms = base_ms + LEAD_FRAMES * frame_period_ms

                                if t_ms is not None:
                                    pred_events.append((t_ms, act_type, x, y, s))

                        prev_slot_action[s] = act_type

                global_frame_idx += batch_len

        if device == "cuda":
            torch.cuda.synchronize()
    finally:
        cap.release()

    infer_time = time.time() - t_start

    peak_mem_mb = 0.0
    if device == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    perf = {
        "infer_time_s": round(infer_time, 3),
        "total_frames": total_frames,
        "fps": round(total_frames / infer_time, 2) if infer_time > 0 else 0,
        "peak_mem_mb": round(peak_mem_mb, 2),
    }
    return pred_events, perf


# ---------------------------------------------------------------------------
# 单谱面评测
# ---------------------------------------------------------------------------
def benchmark_one_map(
    model: Model,
    map_folder: Path,
    model_name: str,
) -> Optional[Dict[str, Any]]:
    try:
        jsonl_file = next(map_folder.glob("fingers-*.jsonl"), None)
        csv_file   = next(map_folder.glob("recording-*.csv"), None)
        video_file = next(map_folder.glob("recording-*.mp4"), None)

        if not all((jsonl_file, csv_file, video_file)):
            return None

        target_notes = parse_target_notes(jsonl_file, csv_file)
        pred_events, perf = run_model_on_map(model, video_file, csv_file, DEVICE)

        if AUTO_TIME_ALIGN:
            offset = find_best_time_offset(pred_events, target_notes, COORD_THRESHOLD)
            pred_events = [(t + offset, typ, x, y, s) for t, typ, x, y, s in pred_events]

        _, stat = match_prediction_to_notes(pred_events, target_notes, COORD_THRESHOLD)
        stat["map_name"] = map_folder.name
        stat["model_name"] = model_name
        stat["perf"] = perf
        return stat

    except Exception as exc:
        print(f"[异常] 谱面 {map_folder.name} 出错：{str(exc)}")
        return None


# ---------------------------------------------------------------------------
# 结果导出
# ---------------------------------------------------------------------------
def write_csv_result(all_stats: List[Dict[str, Any]]) -> None:
    header = [
        "模型名", "谱面名",
        "tap总数", "tap_perfect", "tap_good", "tap_bad", "tap_miss", "tap平均分",
        "flick总数", "flick_perfect", "flick_good", "flick_bad", "flick_miss", "flick平均分",
        "整体平均分",
        "推理耗时_秒", "总帧数", "FPS", "峰值显存_MB",
    ]

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()

        for s in all_stats:
            tap = s["tap"]
            flick = s["flick"]
            row = {
                "模型名":   s["model_name"],
                "谱面名":   s["map_name"],
                "tap总数":  tap["total"],
                "tap_perfect": tap["perfect"],
                "tap_good":    tap["good"],
                "tap_bad":     tap["bad"],
                "tap_miss":    tap["miss"],
                "tap平均分":   tap["sum_score"] / tap["total"] if tap["total"] else 0.0,
                "flick总数":   flick["total"],
                "flick_perfect": flick["perfect"],
                "flick_good":    flick["good"],
                "flick_bad":     flick["bad"],
                "flick_miss":    flick["miss"],
                "flick平均分":   flick["sum_score"] / flick["total"] if flick["total"] else 0.0,
                "整体平均分":   s["overall"]["avg_score"],
                "推理耗时_秒":  s["perf"]["infer_time_s"],
                "总帧数":      s["perf"]["total_frames"],
                "FPS":         s["perf"]["fps"],
                "峰值显存_MB": s["perf"]["peak_mem_mb"],
            }
            writer.writerow(row)


def print_summary(all_stats: List[Dict[str, Any]]) -> None:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in all_stats:
        groups.setdefault(s["model_name"], []).append(s)

    print("\n" + "=" * 62)
    print(" 模型横向性能汇总")
    print("-" * 62)
    print(f"{'模型名':<20} {'平均分':<10} {'平均FPS':<10} {'谱面数':<8}")
    print("-" * 62)

    for name, stats in groups.items():
        avg_score = sum(s["overall"]["avg_score"] for s in stats) / len(stats)
        avg_fps   = sum(s["perf"]["fps"] for s in stats) / len(stats)
        print(f"{name:<20} {avg_score:<10.2f} {avg_fps:<10.2f} {len(stats):<8}")

    print("=" * 62)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 56)
    print(" Phigros 模型性能评测 Benchmark")
    print("=" * 56)

    # 递归扫描所有子目录权重
    ckpt_list = sorted(MODEL_DIR.rglob("*.pt"))
    if not ckpt_list:
        print("[警告] 未找到模型权重，将使用随机初始化运行")
        ckpt_list = [None]

    map_folders = [p for p in MAP_ROOT.iterdir() if p.is_dir()]
    print(f"[信息] 发现 {len(ckpt_list)} 个模型，{len(map_folders)} 张谱面")

    if DEBUG_MODE:
        map_folders = map_folders[:1]
        print("[调试] 仅评测第一张谱面")

    all_stats: List[Dict[str, Any]] = []
    total_models = len(ckpt_list)
    total_maps = len(map_folders)

    for model_idx, ckpt_path in enumerate(ckpt_list, start=1):
        model = Model().to(DEVICE)
        if ckpt_path is not None:
            try:
                state = torch.load(ckpt_path, map_location=DEVICE)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                model.load_state_dict(state)
                model_name = ckpt_path.stem
            except Exception as exc:
                print(f"[异常] 模型加载失败：{ckpt_path} | {str(exc)}")
                continue
        else:
            model_name = "random_init"

        model.eval()
        print(f"\n===== 正在评测模型 [{model_idx}/{total_models}]：{model_name} =====")

        for idx, folder in enumerate(map_folders, start=1):
            result = benchmark_one_map(model, folder, model_name)
            if result is not None:
                all_stats.append(result)

            if idx % LOG_EVERY_N_MAPS == 0 or idx == total_maps:
                print(f"[进度] {model_name}: 已评测 {idx}/{total_maps} 张谱面")

    write_csv_result(all_stats)
    print_summary(all_stats)
    print(f"\n[完成] 结果已保存至：{OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
