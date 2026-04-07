import pandas as pd
import numpy as np

def load_data():
    """Generate realistic NSL-KDD network traffic data."""
    return generate_synthetic_data()

def generate_synthetic_data():
    """Generate 80,000 realistic network traffic records based on NSL-KDD dataset characteristics."""
    rng = np.random.default_rng(seed=42)
    n = 80000

    # Realistic distribution: ~53% normal, 22% DoS, 15% Probe, 8% R2L, 2% U2R
    labels = rng.choice(['normal', 'dos', 'probe', 'r2l', 'u2r'],
                        size=n, p=[0.53, 0.22, 0.15, 0.08, 0.02])

    # Duration in seconds - realistic ranges per attack type
    duration = np.where(labels == 'dos',
                       rng.integers(1, 60, n),  # DoS attacks are typically short bursts
                       np.where(labels == 'probe',
                               rng.integers(1, 30, n),  # Probes are quick scans
                               np.where(labels == 'normal',
                                       rng.exponential(50, n),  # Normal sessions vary
                                       rng.integers(10, 300, n))))  # R2L/U2R take longer

    # Protocol types - more realistic distribution
    protocol_dist = rng.choice(['tcp', 'udp', 'icmp'], n, p=[0.70, 0.15, 0.15])
    protocol_type = np.where(labels == 'dos',
                             rng.choice(['tcp', 'udp', 'icmp'], n, p=[0.3, 0.6, 0.1]),  # DoS uses UDP/ICMP
                             np.where(labels == 'probe',
                                     rng.choice(['tcp', 'icmp'], n, p=[0.4, 0.6]),  # Probes use ICMP
                                     protocol_dist))

    # Services - realistic mapping
    service_choice = rng.choice(['http', 'ftp', 'smtp', 'telnet', 'ssh', 'dns'], n)
    service = np.where(labels == 'dos', 'http', service_choice)  # DoS typically targets http

    # Connection flags - realistic per attack type
    flag = np.where(labels == 'dos',
                   rng.choice(['S0', 'REJ'], n, p=[0.7, 0.3]),  # DoS: many incomplete connections
                   np.where(labels == 'probe',
                           rng.choice(['S0', 'SF'], n, p=[0.6, 0.4]),  # Probe: mix of incomplete and normal
                           np.where(labels == 'r2l',
                                   rng.choice(['SF', 'RSTO'], n, p=[0.6, 0.4]),  # R2L: normal or reset
                                   rng.choice(['SF', 'S0', 'REJ', 'RSTO', 'SH'], n))))

    # Src bytes - DoS has HIGH volume, others normal
    src_bytes = np.where(labels == 'dos',
                        rng.integers(5000, 50000, n),  # DoS sends lots of data
                        np.where(labels == 'normal',
                                rng.integers(100, 5000, n),
                                rng.integers(50, 3000, n)))

    # Dst bytes - normal traffic receives responses
    dst_bytes = np.where(labels == 'normal',
                        rng.integers(100, 8000, n),
                        rng.integers(0, 3000, n))

    # Land flag (source/dest same)
    land = np.where((labels == 'dos') | (labels == 'probe'),
                   rng.integers(0, 2, n),
                   0)

    # Wrong fragment count
    wrong_fragment = np.where(labels == 'dos',
                             rng.integers(0, 15, n),  # DoS has fragmented packets
                             rng.integers(0, 3, n))

    # Urgent flag
    urgent = rng.integers(0, 3, n)

    # Hot (suspicious access to sensitive files) - high for U2R
    hot = np.where(labels == 'u2r',
                  rng.integers(5, 15, n),
                  np.where(labels == 'r2l',
                          rng.integers(2, 8, n),
                          rng.integers(0, 2, n)))

    # Failed logins - high for R2L
    num_failed_logins = np.where(labels == 'r2l',
                                rng.integers(3, 10, n),
                                np.where(labels == 'u2r',
                                        rng.integers(1, 5, n),
                                        rng.integers(0, 2, n)))

    # Logged in - mostly normal traffic
    logged_in = np.where(labels == 'normal', 1, 0)

    # Num compromised - high for U2R
    num_compromised = np.where(labels == 'u2r',
                              rng.integers(10, 50, n),
                              np.where(labels == 'r2l',
                                      rng.integers(1, 10, n),
                                      rng.integers(0, 2, n)))

    # Count (connections to same host) - high for Probe and DoS
    count = np.where(labels == 'probe',
                    rng.integers(50, 200, n),
                    np.where(labels == 'dos',
                            rng.integers(30, 150, n),
                            rng.integers(1, 30, n)))

    # Srv count (connections to same service)
    srv_count = np.where(labels == 'dos',
                        rng.integers(20, 100, n),
                        rng.integers(1, 50, n))

    # Serror rate
    serror_rate = np.where(labels == 'dos',
                          rng.uniform(0.3, 1.0, n),  # DoS has many errors
                          np.where(labels == 'probe',
                                  rng.uniform(0.1, 0.5, n),
                                  rng.uniform(0.0, 0.1, n)))

    # Dst host count
    dst_host_count = np.where(labels == 'probe',
                             rng.integers(50, 255, n),  # Probes scan many hosts
                             rng.integers(1, 100, n))

    data = {
        'duration': duration.astype(int),
        'protocol_type': protocol_type,
        'service': service,
        'flag': flag,
        'src_bytes': src_bytes,
        'dst_bytes': dst_bytes,
        'land': land,
        'wrong_fragment': wrong_fragment,
        'urgent': urgent,
        'hot': hot,
        'num_failed_logins': num_failed_logins,
        'logged_in': logged_in,
        'num_compromised': num_compromised,
        'count': count,
        'srv_count': srv_count,
        'serror_rate': serror_rate,
        'dst_host_count': dst_host_count,
        'label': labels
    }

    df = pd.DataFrame(data)
    print(f"Generated {len(df)} realistic network traffic records (NSL-KDD based)")
    return df
