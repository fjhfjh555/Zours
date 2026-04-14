"""
Feature extraction utilities for converting raw packet data
to tFusion-compatible JSON format (seq_feature, nonseq_feature, interact_feature).
"""
import numpy as np
from typing import List, Tuple, Dict, Optional

# Constants aligned with tFusion
LENGTH_MAX = 1500       # Max packet payload length for encoding
TIME_MAX = 1000         # Max time delta for encoding
VOCAB_SIZE = 3 * LENGTH_MAX  # 4500


def encode_info_code(length: int, direction: int) -> int:
    """Encode packet length and direction into a single token.

    Args:
        length: packet length in bytes
        direction: 0=src->dst, 1=dst->src, 2=other
    Returns:
        info_code in range [0, 4499]
    """
    length_clipped = min(max(length, 0), LENGTH_MAX - 1)
    direction_clipped = min(max(direction, 0), 2)
    return length_clipped * 3 + direction_clipped


def decode_info_code(info_code: int) -> Tuple[int, int]:
    """Decode info_code back to (length, direction)."""
    info_code = max(0, min(info_code, VOCAB_SIZE - 1))
    direction = info_code % 3
    length = info_code // 3
    return length, direction


def encode_time_pos(ipt_ms: float) -> int:
    """Encode inter-packet time (ms) to time_pos token.

    Args:
        ipt_ms: inter-packet time in milliseconds
    Returns:
        time_pos in range [0, 999]
    """
    return min(max(int(ipt_ms), 0), TIME_MAX - 1)


def extract_seq_feature(packets: List[Dict]) -> List[List[int]]:
    """Extract sequential packet features.

    Each packet dict should have: 'length' (int), 'direction' (0/1/2),
    'timestamp' (float).

    Returns:
        List of [info_code, time_pos] pairs, variable length.
    """
    seq = []
    for i, pkt in enumerate(packets):
        info = encode_info_code(pkt['length'], pkt['direction'])
        if i == 0:
            time_pos = 0
        else:
            ipt_ms = (pkt['timestamp'] - packets[i - 1]['timestamp']) * 1000
            time_pos = encode_time_pos(ipt_ms)
        seq.append([info, time_pos])
    return seq


def extract_nonseq_feature(packets: List[Dict]) -> List[float]:
    """Extract 6-dimensional flow-level statistical features.

    Features: [avg_pkt_len, std_pkt_len, avg_ipt, flow_duration,
               first10_total_bytes, direction_changes]
    """
    if not packets:
        return [0.0] * 6

    lengths = [p['length'] for p in packets]
    timestamps = [p['timestamp'] for p in packets]
    directions = [p['direction'] for p in packets]

    avg_len = float(np.mean(lengths))
    std_len = float(np.std(lengths))

    if len(timestamps) > 1:
        ipts = np.diff(timestamps)
        avg_ipt = float(np.mean(ipts))
        duration = timestamps[-1] - timestamps[0]
    else:
        avg_ipt = 0.0
        duration = 0.0

    first10_bytes = sum(lengths[:10])

    dir_changes = 0
    for i in range(1, len(directions)):
        if directions[i] != directions[i - 1]:
            dir_changes += 1

    return [avg_len, std_len, avg_ipt, duration, float(first10_bytes), float(dir_changes)]


def extract_interact_feature(packets: List[Dict]) -> List[float]:
    """Extract 12-dimensional host interaction features.

    Features:
        [src_pkt_count, dst_pkt_count, src_avg_len, dst_avg_len,
         bidir_pkt_ratio, bidir_byte_ratio,
         src_total_bytes, dst_total_bytes, src_avg_ipt, dst_avg_ipt,
         flow_duration, unique_ports]
    """
    if not packets:
        return [0.0] * 12

    src_pkts = [p for p in packets if p['direction'] == 0]
    dst_pkts = [p for p in packets if p['direction'] == 1]

    src_count = len(src_pkts)
    dst_count = len(dst_pkts)

    src_lengths = [p['length'] for p in src_pkts]
    dst_lengths = [p['length'] for p in dst_pkts]

    src_avg_len = float(np.mean(src_lengths)) if src_lengths else 0.0
    dst_avg_len = float(np.mean(dst_lengths)) if dst_lengths else 0.0

    src_bytes = sum(src_lengths)
    dst_bytes = sum(dst_lengths)

    bidir_pkt_ratio = src_count / max(dst_count, 1)
    bidir_byte_ratio = src_bytes / max(dst_bytes, 1)

    src_timestamps = [p['timestamp'] for p in src_pkts]
    dst_timestamps = [p['timestamp'] for p in dst_pkts]

    src_avg_ipt = float(np.mean(np.diff(src_timestamps))) if len(src_timestamps) > 1 else 0.0
    dst_avg_ipt = float(np.mean(np.diff(dst_timestamps))) if len(dst_timestamps) > 1 else 0.0

    timestamps = [p['timestamp'] for p in packets]
    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0

    return [
        float(src_count), float(dst_count), src_avg_len, dst_avg_len,
        bidir_pkt_ratio, bidir_byte_ratio,
        float(src_bytes), float(dst_bytes), src_avg_ipt, dst_avg_ipt,
        duration, 0.0  # unique_ports placeholder
    ]


def recalculate_features(seq_feature: List[List[int]]) -> Tuple[List[float], List[float]]:
    """Recalculate nonseq_feature and interact_feature from modified seq_feature.

    After evasion attacks modify seq_feature, the derived features must be
    recalculated to remain consistent.

    IMPORTANT: Only computes statistics over valid (non-padding) packets.
    Padding packets have info_code=0 (length=0, direction=0) and are excluded.

    Args:
        seq_feature: Modified [[info_code, time_pos], ...] (may be padded)
    Returns:
        (nonseq_feature [6], interact_feature [12])
    """
    if not seq_feature:
        return [0.0] * 6, [0.0] * 12

    # Decode and filter out padding (info_code=0 means length=0, direction=0)
    lengths = []
    directions = []
    time_deltas = []

    for i, (info_code, time_pos) in enumerate(seq_feature):
        length, direction = decode_info_code(info_code)
        # Skip padding packets (length=0, direction=0)
        if length == 0 and direction == 0:
            continue
        lengths.append(length)
        directions.append(direction)
        time_deltas.append(float(time_pos))

    if not lengths:
        return [0.0] * 6, [0.0] * 12

    # nonseq_feature: [avg_len, std_len, avg_ipt, duration, first10_bytes, dir_changes]
    avg_len = float(np.mean(lengths))
    std_len = float(np.std(lengths))
    avg_ipt = float(np.mean(time_deltas[1:])) if len(time_deltas) > 1 else 0.0
    duration = float(sum(time_deltas))
    first10_bytes = float(sum(lengths[:10]))
    dir_changes = sum(1 for i in range(1, len(directions)) if directions[i] != directions[i - 1])

    nonseq = [avg_len, std_len, avg_ipt, duration, first10_bytes, float(dir_changes)]

    # interact_feature: bidirectional stats
    src_mask = [d == 0 for d in directions]
    dst_mask = [d == 1 for d in directions]

    src_lengths = [l for l, m in zip(lengths, src_mask) if m]
    dst_lengths = [l for l, m in zip(lengths, dst_mask) if m]
    src_ipts = [time_deltas[i] for i in range(1, len(time_deltas)) if src_mask[i]]
    dst_ipts = [time_deltas[i] for i in range(1, len(time_deltas)) if dst_mask[i]]

    src_count = float(len(src_lengths))
    dst_count = float(len(dst_lengths))
    src_avg_len = float(np.mean(src_lengths)) if src_lengths else 0.0
    dst_avg_len = float(np.mean(dst_lengths)) if dst_lengths else 0.0
    src_bytes = float(sum(src_lengths))
    dst_bytes = float(sum(dst_lengths))
    bidir_pkt_ratio = src_count / max(dst_count, 1)
    bidir_byte_ratio = src_bytes / max(dst_bytes, 1)
    src_avg_ipt = float(np.mean(src_ipts)) if src_ipts else 0.0
    dst_avg_ipt = float(np.mean(dst_ipts)) if dst_ipts else 0.0

    interact = [
        src_count, dst_count, src_avg_len, dst_avg_len,
        bidir_pkt_ratio, bidir_byte_ratio,
        src_bytes, dst_bytes, src_avg_ipt, dst_avg_ipt,
        duration, 0.0
    ]

    return nonseq, interact


def pad_seq_feature(seq: List[List[int]], max_len: int = 100) -> Tuple[List[List[int]], int]:
    """Pad/truncate seq_feature to fixed length.

    Returns:
        (padded_seq, original_length)
    """
    orig_len = len(seq)
    if orig_len >= max_len:
        return seq[:max_len], max_len
    padding = [[0, 0]] * (max_len - orig_len)
    return seq + padding, orig_len
