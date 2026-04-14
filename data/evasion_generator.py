"""
Evasion attack generators aligned with Wedjat's 5 attack types.

All attacks operate on tFusion JSON format (seq_feature: [[info_code, time_pos], ...]).
After attack, recalculate nonseq_feature and interact_feature.

Wedjat's 5 evasion attacks:
1. Random Delaying    - Randomly delay packets
2. Random Padding     - Add random data to packets
3. FRONT              - Inject packets during flow establishment phase
4. WTFPAD             - Inject packets during sparse intervals
5. DFD                - Inject fake messages during data bursts
"""
import random
import copy
import numpy as np
from typing import List, Tuple, Optional, Dict
from data.feature_extractor import (
    decode_info_code, encode_info_code, encode_time_pos,
    recalculate_features, pad_seq_feature, TIME_MAX, LENGTH_MAX
)

# Attack type enumeration
ATTACK_TYPES = [
    'random_delaying',
    'random_padding',
    'front_injection',
    'wtfpad_injection',
    'dfd_injection'
]


def random_delaying(seq_feature: List[List[int]],
                    intensity: float = 0.3) -> List[List[int]]:
    """Random Delaying: randomly delay packets by modifying inter-packet times.

    Args:
        seq_feature: [[info_code, time_pos], ...]
        intensity: perturbation strength in [0, 1]
    Returns:
        Modified seq_feature
    """
    attacked = copy.deepcopy(seq_feature)
    for i in range(1, len(attacked)):
        if random.random() < intensity:
            # Add random delay to time_pos
            orig_time = attacked[i][1]
            max_delay = int(TIME_MAX * intensity)
            delay = random.randint(0, max(1, max_delay))
            attacked[i][1] = min(orig_time + delay, TIME_MAX - 1)
    return attacked


def random_padding(seq_feature: List[List[int]],
                   intensity: float = 0.3) -> List[List[int]]:
    """Random Padding: modify packet lengths by adding random padding data.

    Args:
        seq_feature: [[info_code, time_pos], ...]
        intensity: perturbation strength in [0, 1]
    Returns:
        Modified seq_feature
    """
    attacked = copy.deepcopy(seq_feature)
    for i in range(len(attacked)):
        if random.random() < intensity:
            length, direction = decode_info_code(attacked[i][0])
            # Add random padding bytes
            max_pad = int(LENGTH_MAX * intensity * 0.5)
            padding = random.randint(1, max(1, max_pad))
            new_length = min(length + padding, LENGTH_MAX - 1)
            attacked[i][0] = encode_info_code(new_length, direction)
    return attacked


def front_injection(seq_feature: List[List[int]],
                    intensity: float = 0.3) -> List[List[int]]:
    """FRONT: inject packets during flow establishment phase.

    Injects dummy packets at the beginning of the flow (first ~10% of packets).

    Args:
        seq_feature: [[info_code, time_pos], ...]
        intensity: ratio of packets to inject relative to flow length
    Returns:
        Modified seq_feature (may be longer, will be truncated to max_len later)
    """
    attacked = copy.deepcopy(seq_feature)
    if not attacked:
        return attacked

    n_inject = max(1, int(len(attacked) * intensity))

    # Generate dummy packets mimicking establishment phase (small control packets)
    inject_packets = []
    for _ in range(n_inject):
        # Small packet, bidirectional (SYN/ACK-like)
        direction = random.choice([0, 1])
        length = random.randint(40, 80)  # Typical TCP header size
        info_code = encode_info_code(length, direction)
        time_pos = random.randint(0, 50)  # Short delays during handshake
        inject_packets.append([info_code, time_pos])

    # Insert at the front (after first packet to preserve flow start)
    insert_pos = min(1, len(attacked))
    for j, pkt in enumerate(inject_packets):
        attacked.insert(insert_pos + j, pkt)

    return attacked


def wtfpad_injection(seq_feature: List[List[int]],
                     intensity: float = 0.3) -> List[List[int]]:
    """WTFPAD: inject packets during sparse intervals (large inter-packet gaps).

    Finds positions with large time gaps and inserts dummy packets there.

    Args:
        seq_feature: [[info_code, time_pos], ...]
        intensity: ratio of sparse intervals to fill
    Returns:
        Modified seq_feature
    """
    attacked = copy.deepcopy(seq_feature)
    if len(attacked) < 2:
        return attacked

    # Find sparse intervals (large time_pos = large inter-packet delay)
    time_gaps = [(i, attacked[i][1]) for i in range(1, len(attacked))]
    time_gaps.sort(key=lambda x: x[1], reverse=True)

    # Select top sparse intervals to fill
    n_inject = max(1, int(len(time_gaps) * intensity))
    inject_positions = sorted(time_gaps[:n_inject], key=lambda x: x[0], reverse=True)

    for pos, gap in inject_positions:
        # Generate dummy packet to fill the gap
        direction = random.choice([0, 1])
        length = random.randint(40, 300)
        info_code = encode_info_code(length, direction)
        time_pos = random.randint(0, max(1, gap // 2))
        attacked.insert(pos, [info_code, time_pos])

    return attacked


def dfd_injection(seq_feature: List[List[int]],
                  intensity: float = 0.3) -> List[List[int]]:
    """DFD (Dummy Flow Distortion): inject fake messages during data bursts.

    Finds positions with small inter-packet delays (bursts) and injects dummy packets.

    Args:
        seq_feature: [[info_code, time_pos], ...]
        intensity: ratio of bursts to inject into
    Returns:
        Modified seq_feature
    """
    attacked = copy.deepcopy(seq_feature)
    if len(attacked) < 2:
        return attacked

    # Find burst intervals (small time_pos = burst)
    time_gaps = [(i, attacked[i][1]) for i in range(1, len(attacked)) if attacked[i][1] > 0]

    if not time_gaps:
        return attacked

    # Sort by gap ascending to find bursts
    time_gaps.sort(key=lambda x: x[1])
    median_gap = np.median([g for _, g in time_gaps])

    # Burst = gaps below median
    burst_positions = [(pos, gap) for pos, gap in time_gaps if gap <= median_gap]
    n_inject = max(1, int(len(burst_positions) * intensity))
    inject_positions = sorted(burst_positions[:n_inject], key=lambda x: x[0], reverse=True)

    for pos, gap in inject_positions:
        # Generate dummy packet mimicking burst traffic
        direction = random.choice([0, 1])
        length = random.randint(100, 800)  # Medium-sized data packets
        info_code = encode_info_code(length, direction)
        time_pos = random.randint(0, max(1, int(gap)))
        attacked.insert(pos, [info_code, time_pos])

    return attacked


# Attack function registry
ATTACK_FN = {
    'random_delaying': random_delaying,
    'random_padding': random_padding,
    'front_injection': front_injection,
    'wtfpad_injection': wtfpad_injection,
    'dfd_injection': dfd_injection,
}


def apply_attack(seq_feature: List[List[int]],
                 attack_type: str,
                 intensity: float = 0.3) -> List[List[int]]:
    """Apply a single evasion attack to seq_feature.

    Args:
        seq_feature: [[info_code, time_pos], ...]
        attack_type: one of ATTACK_TYPES
        intensity: attack strength [0, 1]
    Returns:
        Modified seq_feature
    """
    assert attack_type in ATTACK_FN, f"Unknown attack: {attack_type}"
    return ATTACK_FN[attack_type](seq_feature, intensity)


def apply_random_attack(seq_feature: List[List[int]],
                        intensity: float = 0.3) -> Tuple[List[List[int]], str]:
    """Apply a randomly chosen evasion attack.

    Returns:
        (modified_seq_feature, attack_type_name)
    """
    attack_type = random.choice(ATTACK_TYPES)
    attacked = apply_attack(seq_feature, attack_type, intensity)
    return attacked, attack_type


def apply_all_attacks(seq_feature: List[List[int]],
                      intensity: float = 0.3) -> Dict[str, List[List[int]]]:
    """Apply all 5 evasion attacks to the same seq_feature.

    Returns:
        Dict mapping attack_type -> modified_seq_feature
    """
    results = {}
    for attack_type in ATTACK_TYPES:
        results[attack_type] = apply_attack(seq_feature, attack_type, intensity)
    return results


def apply_attack_full(sample: Dict, attack_type: str,
                      intensity: float = 0.3,
                      max_len: int = 100) -> Dict:
    """Apply evasion attack to a full sample dict and recalculate derived features.

    Args:
        sample: dict with 'seq_feature', 'nonseq_feature', 'interact_feature', 'len'
        attack_type: one of ATTACK_TYPES
        intensity: attack strength
        max_len: maximum sequence length
    Returns:
        Modified sample dict with all features recalculated
    """
    attacked = copy.deepcopy(sample)
    attacked['seq_feature'] = apply_attack(sample['seq_feature'], attack_type, intensity)

    # Truncate or pad to max_len
    attacked['seq_feature'], attacked['len'] = pad_seq_feature(
        attacked['seq_feature'], max_len
    )

    # Recalculate derived features
    nonseq, interact = recalculate_features(attacked['seq_feature'])
    attacked['nonseq_feature'] = nonseq
    attacked['interact_feature'] = interact

    return attacked
