import numpy as np
from scipy.signal import correlate

def compute_snr(true_signal, pred_signal):
    """
    Computes SNR between true and predicted signal.
    """
    noise = true_signal - pred_signal
    signal_power = np.sum(true_signal ** 2)
    noise_power = np.sum(noise ** 2)
    
    if noise_power == 0:
        return float('inf')
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def align_signals(true_signal, pred_signal, max_shift_samples=100):
    """
    Aligns predicted signal to true signal using cross-correlation.
    max_shift_samples: Maximum allowed shift in samples.
    """
    # Cross-correlation
    correlation = correlate(true_signal, pred_signal, mode='full')
    lags = np.arange(-len(true_signal) + 1, len(true_signal))
    
    # Find peak within allowed range
    center_idx = len(correlation) // 2
    valid_range = slice(center_idx - max_shift_samples, center_idx + max_shift_samples + 1)
    
    valid_corr = correlation[valid_range]
    valid_lags = lags[valid_range]
    
    best_lag = valid_lags[np.argmax(valid_corr)]
    
    # Shift predicted signal
    if best_lag > 0:
        aligned_pred = np.pad(pred_signal, (best_lag, 0), mode='edge')[:len(pred_signal)]
    else:
        aligned_pred = np.pad(pred_signal, (0, -best_lag), mode='edge')[-len(pred_signal):]
        
    return aligned_pred

def evaluate_record(true_signals, pred_signals, sampling_rate=500):
    """
    Evaluates a single record (12 leads).
    true_signals: (12, L)
    pred_signals: (12, L)
    """
    snrs = []
    max_shift = int(0.2 * sampling_rate) # 0.2s shift
    
    for i in range(12):
        t = true_signals[i]
        p = pred_signals[i]
        
        # Remove DC offset
        t = t - np.mean(t)
        p = p - np.mean(p)
        
        # Align
        p_aligned = align_signals(t, p, max_shift)
        
        # Compute SNR
        snr = compute_snr(t, p_aligned)
        snrs.append(snr)
        
    return np.mean(snrs)
