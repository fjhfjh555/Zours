"""
CIC-IDS2017 PCAP parser.

Converts raw PCAP file to tFusion-compatible JSON format.
Extracts flows by 5-tuple, computes three modalities of features,
and matches labels from TrafficLabelling CSV.

Usage:
    python -m data.cicids_parser --pcap D:/Tuesday-WorkingHours-cicids2017.pcap \
        --labels D:/TrafficLabelling/Tuesday-WorkingHours.pcap_ISCX.csv \
        --output save/processed/cicids2017_tuesday.json
"""
import os
import json
import argparse
import csv
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np

from data.feature_extractor import (
    extract_seq_feature, extract_nonseq_feature, extract_interact_feature,
    pad_seq_feature
)


def parse_dpkt_pcap(pcap_path: str, max_packets: Optional[int] = None):
    """Parse PCAP using dpkt (same library as Wedjat).

    Yields: (timestamp, src_ip, dst_ip, src_port, dst_port, protocol, length, direction_hint)
    """
    import dpkt

    packets = []
    count = 0

    with open(pcap_path, 'rb') as f:
        try:
            pcap = dpkt.pcap.Reader(f)
        except ValueError:
            try:
                pcap = dpkt.pcapng.Reader(f)
            except ValueError:
                # Fall back to scapy
                print("  [WARN] dpkt cannot parse this file, falling back to scapy...")
                return parse_scapy_pcap(pcap_path, max_packets)

        for ts, buf in pcap:
            if max_packets and count >= max_packets:
                break
            try:
                eth = dpkt.ethernet.Ethernet(buf)
                if not isinstance(eth.data, dpkt.ip.IP):
                    continue
                ip = eth.data

                src_ip = '.'.join(str(b) for b in ip.src)
                dst_ip = '.'.join(str(b) for b in ip.dst)

                if isinstance(ip.data, dpkt.tcp.TCP):
                    tcp = ip.data
                    src_port = tcp.sport
                    dst_port = tcp.dport
                    protocol = 6
                    pkt_len = ip.len
                elif isinstance(ip.data, dpkt.udp.UDP):
                    udp = ip.data
                    src_port = udp.sport
                    dst_port = udp.dport
                    protocol = 17
                    pkt_len = ip.len
                else:
                    continue

                packets.append({
                    'timestamp': ts,
                    'src_ip': src_ip,
                    'dst_ip': dst_ip,
                    'src_port': src_port,
                    'dst_port': dst_port,
                    'protocol': protocol,
                    'length': pkt_len,
                })
                count += 1

            except (dpkt.dpkt.NeedData, dpkt.dpkt.UnpackError):
                continue

    return packets


def parse_scapy_pcap(pcap_path: str, max_packets: Optional[int] = None):
    """Parse PCAP using scapy with streaming PcapReader (fallback for non-standard formats).

    Uses PcapReader to avoid loading the entire file into memory.
    """
    from scapy.all import PcapReader, IP, TCP, UDP

    print(f"  [INFO] Streaming with scapy PcapReader...")
    packets = []
    count = 0
    total = 0

    with PcapReader(pcap_path) as reader:
        for pkt in reader:
            total += 1

            if max_packets and count >= max_packets:
                break

            if not pkt.haslayer(IP):
                continue

            ip_layer = pkt[IP]
            src_ip = ip_layer.src
            dst_ip = ip_layer.dst
            pkt_len = ip_layer.len

            if pkt.haslayer(TCP):
                src_port = pkt[TCP].sport
                dst_port = pkt[TCP].dport
                protocol = 6
            elif pkt.haslayer(UDP):
                src_port = pkt[UDP].sport
                dst_port = pkt[UDP].dport
                protocol = 17
            else:
                continue

            ts = float(pkt.time)

            packets.append({
                'timestamp': ts,
                'src_ip': src_ip,
                'dst_ip': dst_ip,
                'src_port': src_port,
                'dst_port': dst_port,
                'protocol': protocol,
                'length': pkt_len,
            })
            count += 1

            # Progress
            if count % 50000 == 0:
                print(f"    ... {count} IP packets extracted ({total} total scanned)")

    print(f"  [INFO] Extracted {count} IP packets from {total} raw packets")
    return packets


def build_flows(packets: List[Dict], max_flow_packets: int = 200) -> List[Dict]:
    """Group packets into bidirectional flows by 5-tuple.

    Returns list of flow dicts, each containing:
    - 'fivetuple': canonical 5-tuple key
    - 'src_ip', 'dst_ip'
    - 'packets': list of packet dicts with 'length', 'direction', 'timestamp'
    """
    flow_map = defaultdict(list)

    for pkt in packets:
        # Create canonical 5-tuple (smaller IP first for bidirectional)
        key = tuple(sorted([
            (pkt['src_ip'], pkt['src_port']),
            (pkt['dst_ip'], pkt['dst_port'])
        ]) + [pkt['protocol']])

        # Determine direction relative to canonical ordering
        if (pkt['src_ip'], pkt['src_port']) == key[0]:
            direction = 0  # src->dst
        else:
            direction = 1  # dst->src

        flow_map[key].append({
            'length': pkt['length'],
            'direction': direction,
            'timestamp': pkt['timestamp'],
        })

    # Sort packets within each flow by timestamp
    flows = []
    for key, pkts in flow_map.items():
        pkts.sort(key=lambda p: p['timestamp'])
        if len(pkts) > max_flow_packets:
            pkts = pkts[:max_flow_packets]

        # Extract src/dst from canonical key
        src = key[0][0]
        dst = key[1][0]

        flows.append({
            'fivetuple': key,
            'src_ip': src,
            'dst_ip': dst,
            'packets': pkts,
        })

    return flows


def load_labels_csv(csv_path: str) -> Dict:
    """Load CIC-IDS2017 TrafficLabelling CSV.

    Returns dict mapping (src_ip, dst_ip, timestamp_bin) -> label
    """
    label_map = {}
    if not csv_path or not os.path.exists(csv_path):
        print(f"[WARN] Label CSV not found: {csv_path}")
        return label_map

    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                src_ip = row.get(' Source IP', row.get('Source IP', '')).strip()
                dst_ip = row.get(' Destination IP', row.get('Destination IP', '')).strip()
                label = row.get(' Label', row.get('Label', 'BENIGN')).strip()

                # Bin timestamp to 1-second intervals
                ts_str = row.get(' Timestamp', row.get('Timestamp', '')).strip()
                # Store by IP pair
                key = (src_ip, dst_ip)
                is_attack = 0 if label.upper() == 'BENIGN' else 1

                if key not in label_map:
                    label_map[key] = is_attack
                elif is_attack == 1:
                    label_map[key] = 1  # If any flow is attack, mark as attack
            except (KeyError, ValueError):
                continue

    return label_map


def label_flows(flows: List[Dict], label_map: Dict) -> List[Dict]:
    """Assign labels to flows using label_map from CSV."""
    labeled = []
    n_labeled = 0

    for flow in flows:
        # Try both directions
        key1 = (flow['src_ip'], flow['dst_ip'])
        key2 = (flow['dst_ip'], flow['src_ip'])

        label = label_map.get(key1, label_map.get(key2, None))

        if label is None:
            # No label found - default to benign (majority class)
            label = 0
        else:
            n_labeled += 1

        flow['label'] = label
        labeled.append(flow)

    print(f"[INFO] Labeled {n_labeled}/{len(labeled)} flows from CSV")
    return labeled


def flows_to_json(flows: List[Dict], segment_len: int = 100) -> Dict:
    """Convert labeled flows to tFusion JSON format.

    Returns:
        {"benign": [...], "attack": [...]}
    """
    benign = []
    attack = []

    for flow in flows:
        if len(flow['packets']) < 2:
            continue

        seq_feat = extract_seq_feature(flow['packets'])
        nonseq_feat = extract_nonseq_feature(flow['packets'])
        interact_feat = extract_interact_feature(flow['packets'])

        # Convert IP to integer
        def ip_to_int(ip_str):
            parts = ip_str.split('.')
            return sum(int(p) << (8 * (3 - i)) for i, p in enumerate(parts))

        entry = {
            'seq_feature': seq_feat,
            'nonseq_feature': nonseq_feat,
            'interact_feature': interact_feat,
            'len': len(seq_feat),
            'id': [ip_to_int(flow['src_ip']), ip_to_int(flow['dst_ip'])],
        }

        if flow['label'] == 0:
            benign.append(entry)
        else:
            attack.append(entry)

    return {'benign': benign, 'attack': attack}


def parse_cicids2017(pcap_path: str,
                     label_csv_path: Optional[str] = None,
                     output_path: str = 'save/processed/cicids2017_tuesday.json',
                     segment_len: int = 100,
                     max_packets: Optional[int] = None,
                     max_flows: Optional[int] = None,
                     scale: Optional[str] = None):
    """Main entry point: PCAP -> JSON conversion pipeline.

    Args:
        pcap_path: path to CIC-IDS2017 PCAP file
        label_csv_path: path to TrafficLabelling CSV (optional)
        output_path: output JSON file path
        segment_len: max packets per flow
        max_packets: max total packets to read (None = all)
        max_flows: max number of output flows (None = all)
        scale: preset scale mode, overrides max_packets/max_flows
            'test'   ~1K flows   (quick smoke test, <1 min)
            'small'  ~10K flows  (debugging, ~3 min)
            'medium' ~50K flows  (development, ~8 min)
            'large'  ~200K flows (full-scale experiment, ~15-25 min)
            None     all packets  (~15-30 min)
    """
    # Scale presets
    SCALE_PRESETS = {
        'test':   {'max_packets': 100_000,    'max_flows': 1_000},
        'small':  {'max_packets': 1_000_000,  'max_flows': 10_000},
        'medium': {'max_packets': 5_000_000,  'max_flows': 50_000},
        'large':  {'max_packets': None,        'max_flows': 200_000},
    }

    if scale:
        preset = SCALE_PRESETS.get(scale)
        if preset is None:
            print(f"[ERROR] Unknown scale '{scale}'. Choose from: {list(SCALE_PRESETS.keys())}")
            return {}
        max_packets = preset['max_packets']
        max_flows = preset['max_flows']
        print(f"[INFO] Scale preset: {scale} -> max_packets={max_packets}, max_flows={max_flows}")

    print(f"[Stage 1/4] Parsing PCAP: {pcap_path}")
    packets = parse_dpkt_pcap(pcap_path, max_packets)
    print(f"  Parsed {len(packets)} packets")

    print(f"[Stage 2/4] Building flows...")
    flows = build_flows(packets)
    print(f"  Built {len(flows)} raw flows")

    # Limit flow count
    if max_flows and len(flows) > max_flows:
        random.shuffle(flows)
        flows = flows[:max_flows]
        print(f"  Sampled down to {max_flows} flows")

    if label_csv_path:
        print(f"[Stage 3/4] Loading labels: {label_csv_path}")
        label_map = load_labels_csv(label_csv_path)
        flows = label_flows(flows, label_map)
    else:
        print("[Stage 3/4] No label CSV provided, using flow heuristics")
        for f in flows:
            f['label'] = 0

    print(f"[Stage 4/4] Converting to JSON format...")
    result = flows_to_json(flows, segment_len)
    print(f"  Benign: {len(result['benign'])}, Attack: {len(result['attack'])}")
    print(f"  Total: {len(result['benign']) + len(result['attack'])} flows")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f)

    file_size_mb = os.path.getsize(output_path) / 1024**2
    print(f"  Saved to: {output_path} ({file_size_mb:.1f} MB)")

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Parse CIC-IDS2017 PCAP to JSON',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--pcap', type=str, required=True, help='Path to PCAP file')
    parser.add_argument('--labels', type=str, default=None, help='Path to label CSV')
    parser.add_argument('--output', type=str, default='save/processed/cicids2017_tuesday.json')
    parser.add_argument('--segment-len', type=int, default=100)
    parser.add_argument('--max-packets', type=int, default=None,
                        help='Max packets to read (overrides scale preset)')
    parser.add_argument('--max-flows', type=int, default=None,
                        help='Max output flows (overrides scale preset)')
    parser.add_argument('--scale', type=str, default=None, choices=['test', 'small', 'medium', 'large'],
                        help='\n'.join([
                            'Preset data scale:',
                            '  test   ~1K flows,  <1 min  (smoke test)',
                            '  small  ~10K flows, ~3 min  (debugging)',
                            '  medium ~50K flows, ~8 min  (development)',
                            '  large  ~200K flows,~20 min (full experiment)',
                        ]))
    args = parser.parse_args()

    parse_cicids2017(
        args.pcap, args.labels, args.output, args.segment_len,
        args.max_packets, args.max_flows, args.scale
    )
